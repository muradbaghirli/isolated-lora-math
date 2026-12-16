"""Train one configuration for one epoch, merge, and evaluate (GSM8K by default).

Example:
    python -m lora_layers.train --config depth_b2 --lr 3e-4 --seed 0 --out results/runs
    python -m lora_layers.train --config depth_b2 --lr 3e-4 --dataset addition \
        --out results_addition/runs

Training uses fp32 weights with bf16 autocast. For evaluation the adapter is merged into the
fp32 base weights and the model is run in fp32: the checkpoint is stored in bf16, so casting
the merged weights back to bf16 would round part of a small LoRA update away.

Writes into <out>/<run_id>/: config.json, train_log.jsonl, predictions.jsonl, the LoRA
adapter (or, with --save-model, the fully fine-tuned model), and metrics.json last (its
presence marks the run as complete).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import re
import socket
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from lora_layers.configs import (
    DATASETS,
    LORA_ALPHA,
    MODEL_ID,
    NUM_LAYERS,
    RunConfig,
    get_config,
    lora_param_count,
    run_id,
)
from lora_layers.data import (
    Example,
    collate_prompts,
    collate_train,
    format_fewshot_prompt,
    format_prompt,
    keep_longest,
    load_splits,
    tokenize_example,
)
from lora_layers.scoring import score

EFFECTIVE_BATCH = 32
# Largest accepted change of the fp32 validation loss caused by merging the adapter. Merging
# is exact up to fp32 rounding (differences around 1e-5), so anything larger is a bug.
MERGE_TOL = 0.005
# Metrics of a run whose loss became non-finite: a valid result of a learning-rate sweep.
DIVERGED = {
    "diverged": True,
    "val_loss": None,
    "test_loss": None,
    "strict_acc": None,
    "lenient_acc": None,
}


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch.

    Args:
        seed: Seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str = "auto") -> torch.device:
    """Return the requested device, or cuda, mps or cpu in that order of preference.

    Args:
        name: "auto", "cuda", "mps" or "cpu".

    Returns:
        The device to run on.
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg: RunConfig, device: torch.device) -> torch.nn.Module:
    """Load the base model in fp32 and attach adapters or unfreeze it.

    Args:
        cfg: Run configuration.
        device: Target device.

    Returns:
        The model ready to train.
    """
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    if cfg.kind == "lora":
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=cfg.rank,
            lora_alpha=LORA_ALPHA,
            lora_dropout=0.0,
            bias="none",
            target_modules=list(cfg.target_modules),
            layers_to_transform=list(cfg.layers) if cfg.layers is not None else None,
            layers_pattern="layers" if cfg.layers is not None else None,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
    return model.to(device)


_LORA_PARAM_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_[AB]\.")


def check_adapter_placement(model: torch.nn.Module, cfg: RunConfig) -> None:
    """Verify that exactly the intended (layer, matrix) pairs carry trainable LoRA weights.

    Args:
        model: PEFT model.
        cfg: Run configuration.

    Raises:
        RuntimeError: If a trainable parameter is not a LoRA weight, or the adapted
            (layer, matrix) pairs differ from the configuration.
    """
    found: set[tuple[int, str]] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        m = _LORA_PARAM_RE.search(name)
        if m is None:
            raise RuntimeError(f"unexpected trainable parameter: {name}")
        found.add((int(m.group(1)), m.group(2)))
    layers = range(NUM_LAYERS) if cfg.layers is None else cfg.layers
    expected = {(layer, t) for layer in layers for t in cfg.target_modules}
    if found != expected:
        raise RuntimeError(
            f"adapter placement mismatch: missing {sorted(expected - found)[:5]}, "
            f"unexpected {sorted(found - expected)[:5]}"
        )


def count_trainable(model: torch.nn.Module) -> int:
    """Count parameters with requires_grad.

    Args:
        model: Model.

    Returns:
        Number of trainable parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def autocast_ctx(device: torch.device, enabled: bool = True) -> torch.autocast:
    """Return a bf16 autocast context for the device.

    bf16 autocast is used on CUDA (and CPU). It is switched off on Apple MPS, where bf16
    gives wrong losses (off by 0.2-0.4 on this model), so local Mac runs use plain fp32.

    Args:
        device: Device the model runs on.
        enabled: False for plain fp32.

    Returns:
        Autocast context manager.
    """
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=enabled and device.type != "mps",
    )


def target_loss_sum(
    model: torch.nn.Module, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, int]:
    """Sum of next-token cross-entropy over the solution tokens of a batch.

    The LM head (vocab 151,936) is applied only at positions whose next token is a target,
    which is mathematically the same as masking full logits but needs far less memory.

    Args:
        model: Causal LM, optionally wrapped by PEFT.
        batch: input_ids, attention_mask, labels, each (batch, seq_len); labels are -100
            where masked.

    Returns:
        (sum of losses as a scalar tensor, number of target tokens).
    """
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = lm.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state  # (batch, seq_len, hidden)
    shift_labels = batch["labels"][:, 1:]  # (batch, seq_len-1)
    mask = shift_labels != -100  # (batch, seq_len-1)
    targets = shift_labels[mask]  # (n_targets,)
    logits = lm.lm_head(hidden[:, :-1][mask]).float()  # (n_targets, vocab)
    loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
    return loss, int(targets.numel())


@torch.no_grad()
def eval_loss(
    model: torch.nn.Module,
    data: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    batch_size: int,
    use_autocast: bool,
) -> float:
    """Token-weighted mean loss over solution tokens.

    Args:
        model: Model.
        data: Tokenized (input_ids, labels).
        pad_id: Padding token id.
        device: Device.
        batch_size: Evaluation batch size.
        use_autocast: Run under bf16 autocast, as in training; otherwise plain fp32.

    Returns:
        Mean cross-entropy per solution token.
    """
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    for s in range(0, len(order), batch_size):
        batch = collate_train([data[i] for i in order[s : s + batch_size]], pad_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast_ctx(device, use_autocast):
            loss_sum, n = target_loss_sum(model, batch)
        total += loss_sum.item()
        count += n
    model.train(was_training)
    return total / max(count, 1)


def train(
    model: torch.nn.Module,
    train_data: list[tuple[list[int], list[int]]],
    val_data: list[tuple[list[int], list[int]]],
    args: argparse.Namespace,
    pad_id: int,
    device: torch.device,
    log_path: Path,
) -> dict[str, float | int | None]:
    """One epoch of AdamW with linear warmup then a constant learning rate.

    Args:
        model: Model with trainable parameters.
        train_data: Tokenized training examples.
        val_data: Tokenized validation examples (for the curve).
        args: Parsed CLI arguments.
        pad_id: Padding token id.
        device: Device.
        log_path: Where to append per-step JSON lines.

    Returns:
        Summary with number of steps, final smoothed train loss, training time (without
        the mid-training validation passes), peak GPU memory during training and the
        validation loss after the last step under bf16 autocast (adapters not merged).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    warmup = args.warmup_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))

    rng = random.Random(args.seed)
    order = list(range(len(train_data)))
    rng.shuffle(order)
    batches = [order[i : i + EFFECTIVE_BATCH] for i in range(0, len(order), EFFECTIVE_BATCH)]
    n_steps = len(batches)
    micro = args.micro_batch_size

    model.train()
    t0 = time.time()
    val_time = 0.0
    ema = None
    last_val: float | None = None
    with log_path.open("w") as log:
        for step, idx in enumerate(batches):
            examples = [train_data[i] for i in idx]
            n_tokens = sum(sum(1 for x in lab[1:] if x != -100) for _, lab in examples)
            step_loss = 0.0
            for m in range(0, len(examples), micro):
                batch = collate_train(examples[m : m + micro], pad_id)
                batch = {k: v.to(device) for k, v in batch.items()}
                with autocast_ctx(device):
                    loss_sum, _ = target_loss_sum(model, batch)
                loss = loss_sum / n_tokens  # token-weighted over the whole effective batch
                loss.backward()
                step_loss += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
            lr_now = sched.get_last_lr()[0]
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

            if not math.isfinite(step_loss):
                log.write(json.dumps({"step": step + 1, "loss": None, "diverged": True}) + "\n")
                raise FloatingPointError(f"loss is {step_loss} at step {step + 1}")
            ema = step_loss if ema is None else 0.9 * ema + 0.1 * step_loss
            rec: dict[str, float | int | None] = {
                "step": step + 1,
                "loss": step_loss,
                "lr": lr_now,
                "grad_norm": grad_norm,
                "tokens": n_tokens,
                "elapsed_s": time.time() - t0,
            }
            if args.eval_every and ((step + 1) % args.eval_every == 0 or step + 1 == n_steps):
                tv = time.time()
                rec["val_loss_autocast"] = eval_loss(
                    model, val_data, pad_id, device, args.eval_batch_size, use_autocast=True
                )
                val_time += time.time() - tv
                last_val = float(rec["val_loss_autocast"])
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if (step + 1) % 20 == 0 or step + 1 == n_steps:
                print(f"step {step + 1}/{n_steps} loss {step_loss:.4f} lr {lr_now:.2e}", flush=True)
    return {
        "steps": n_steps,
        "train_loss_ema": ema,
        "train_time_s": time.time() - t0 - val_time,
        "peak_mem_train_gb": (
            torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
        ),
        "val_loss_bf16_autocast": last_val,
    }


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
) -> list[str]:
    """Greedy decoding, batched by prompt length.

    Args:
        model: Merged fp32 model.
        tok: Tokenizer.
        prompts: Prompt strings.
        device: Device.
        batch_size: Generation batch size.
        max_new_tokens: Maximum new tokens.

    Returns:
        Decoded continuations in the order of prompts.
    """
    model.eval()
    model.config.use_cache = True
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    outs: list[str] = [""] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        batch = collate_prompts([enc[i] for i in idx], tok.pad_token_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        gen = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            stop_strings=["\nQuestion:"],
            tokenizer=tok,
        )  # (batch, prompt_len + new_tokens)
        new = gen[:, batch["input_ids"].shape[1] :]  # (batch, new_tokens)
        for j, i in enumerate(idx):
            outs[i] = tok.decode(new[j], skip_special_tokens=True)
        print(f"generated {min(s + batch_size, len(order))}/{len(order)}", flush=True)
    return outs


def evaluate(
    model: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    splits: dict[str, list[Example]],
    tokenized: dict[str, list[tuple[list[int], list[int]]]],
    args: argparse.Namespace,
    device: torch.device,
    fewshot: bool,
    pred_path: Path,
) -> dict[str, float]:
    """Held-out losses and test accuracy of a merged fp32 model.

    Args:
        model: Merged fp32 model (or the base model for the few-shot baseline).
        tok: Tokenizer.
        splits: Raw splits.
        tokenized: Tokenized val and test.
        args: CLI arguments.
        device: Device.
        fewshot: Use the 8-shot prompt for generation.
        pred_path: Where to write per-problem predictions.

    Returns:
        Metrics dict.
    """
    t0 = time.time()
    val_loss = eval_loss(
        model, tokenized["val"], tok.pad_token_id, device, args.eval_batch_size, False
    )
    test_loss = eval_loss(
        model, tokenized["test"], tok.pad_token_id, device, args.eval_batch_size, False
    )
    test = splits["test"]
    if fewshot:
        prompts = [format_fewshot_prompt(ex.question, splits["shots"]) for ex in test]
        gen_bs = max(1, args.gen_batch_size // 2)
    else:
        prompts = [format_prompt(ex.question) for ex in test]
        gen_bs = args.gen_batch_size
    outs = generate(model, tok, prompts, device, gen_bs, args.max_new_tokens)
    n_strict = n_lenient = 0
    with pred_path.open("w") as f:
        for ex, out in zip(test, outs, strict=True):
            sc = score(out, ex.gold)
            n_strict += int(sc["strict_correct"])
            n_lenient += int(sc["lenient_correct"])
            f.write(json.dumps({"idx": ex.idx, "gold": ex.gold, **sc}) + "\n")
    n = len(test)
    return {
        "val_loss": val_loss,
        "test_loss": test_loss,
        "strict_acc": n_strict / n,
        "lenient_acc": n_lenient / n,
        "n_test": n,
        "eval_time_s": time.time() - t0,
    }


def write_json_atomic(path: Path, obj: dict) -> None:
    """Write JSON so that the file either does not exist or is complete.

    Args:
        path: Target file.
        obj: JSON-serializable content.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments, None for sys.argv.

    Returns:
        Parsed namespace.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--blocks", type=str, default=None, help="e.g. 2,3 for alloc_best_r6")
    p.add_argument("--out", type=Path, default=Path("results/runs"))
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--gen-batch-size", type=int, default=64)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument(
        "--max-train-examples", type=int, default=None, help="smoke tests only: keep the N longest"
    )
    p.add_argument(
        "--max-eval-examples", type=int, default=None, help="smoke tests only: keep the N longest"
    )
    p.add_argument("--no-save-adapter", action="store_true")
    p.add_argument(
        "--save-model",
        action="store_true",
        help="full fine-tuning only: save the trained model (about 2 GB) for later evaluation",
    )
    p.add_argument("--dataset", choices=DATASETS, default="gsm8k")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run one configuration end to end.

    Args:
        argv: Arguments, None for sys.argv.
    """
    args = parse_args(argv)
    blocks = tuple(int(b) for b in args.blocks.split(",")) if args.blocks else None
    cfg = get_config(args.config, blocks)
    if cfg.kind != "fewshot" and args.lr is None:
        raise SystemExit("--lr is required for training runs")
    lr = args.lr if cfg.kind != "fewshot" else None
    rid = run_id(cfg.name, lr, args.seed, blocks)
    run_dir = args.out / rid
    if (run_dir / "metrics.json").exists():
        print(f"{rid} already done, skipping")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"run {rid} on {device} ({socket.gethostname()})", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    splits = load_splits(args.dataset)
    tokenized = {k: [tokenize_example(e, tok) for e in splits[k]] for k in ("train", "val", "test")}
    limits = {
        "train": args.max_train_examples,
        "val": args.max_eval_examples,
        "test": args.max_eval_examples,
    }
    for k, n in limits.items():
        if n:  # smoke tests: keep the n longest examples, a worst case for memory
            keep = keep_longest(tokenized[k], n)
            splits[k] = [splits[k][i] for i in keep]
            tokenized[k] = [tokenized[k][i] for i in keep]

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "run_id": rid,
                "lr": lr,
                "seed": args.seed,
                "config": cfg.to_dict(),
                "args": {k: str(v) for k, v in vars(args).items()},
            },
            indent=2,
        )
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_summary: dict[str, float | int | None] = {}
    trainable = 0
    val_before_merge: float | None = None
    base: dict[str, object] = {
        "run_id": rid,
        "dataset": args.dataset,
        "config": cfg.name,
        "experiment": cfg.experiment,
        "kind": cfg.kind,
        "lr_group": cfg.lr_group,
        "lr": lr,
        "seed": args.seed,
        "rank": cfg.rank,
        "blocks": cfg.extra.get("blocks"),
        "trainable_params": trainable,
    }
    if cfg.kind == "fewshot":
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float32, attn_implementation="sdpa"
        ).to(device)
    else:
        model = build_model(cfg, device)
        trainable = count_trainable(model)
        if cfg.kind == "lora":
            expected = lora_param_count(cfg.target_modules, cfg.rank, cfg.layers)
            if trainable != expected:
                raise RuntimeError(f"trainable {trainable} != expected {expected}")
            check_adapter_placement(model, cfg)
        print(f"trainable params: {trainable:,}", flush=True)
        base["trainable_params"] = trainable
        try:
            train_summary = train(
                model,
                tokenized["train"],
                tokenized["val"],
                args,
                tok.pad_token_id,
                device,
                run_dir / "train_log.jsonl",
            )
        except FloatingPointError as e:
            # A diverged learning rate is a valid sweep outcome, not a crash.
            print(f"DIVERGED: {e}", flush=True)
            write_json_atomic(run_dir / "metrics.json", {**base, **DIVERGED})
            return
        if cfg.kind == "lora":
            if not args.no_save_adapter:
                model.save_pretrained(run_dir / "adapter")
            val_before_merge = eval_loss(
                model, tokenized["val"], tok.pad_token_id, device, args.eval_batch_size, False
            )
            model = model.merge_and_unload()
        elif args.save_model:
            model.save_pretrained(run_dir / "model")

    eval_metrics = evaluate(
        model,
        tok,
        splits,
        tokenized,
        args,
        device,
        cfg.kind == "fewshot",
        run_dir / "predictions.jsonl",
    )
    if cfg.kind != "fewshot" and not math.isfinite(eval_metrics["val_loss"]):
        # The loss stayed finite during training but the final weights are unusable.
        print("DIVERGED: validation loss of the trained model is not finite", flush=True)
        (run_dir / "predictions.jsonl").unlink(missing_ok=True)
        write_json_atomic(run_dir / "metrics.json", {**base, **DIVERGED})
        return
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    merge_diff = None
    if val_before_merge is not None:
        merge_diff = abs(eval_metrics["val_loss"] - val_before_merge)
        if not merge_diff <= MERGE_TOL:
            raise RuntimeError(
                f"merging changed the fp32 validation loss from {val_before_merge:.5f} to "
                f"{eval_metrics['val_loss']:.5f} (tolerance {MERGE_TOL})"
            )
    metrics = {
        **base,
        "diverged": False,
        **train_summary,
        **eval_metrics,
        "val_loss_before_merge": val_before_merge,
        "merge_check_diff": merge_diff,
        "peak_mem_gb": peak,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "smoke": bool(args.max_train_examples or args.max_eval_examples),
    }
    write_json_atomic(run_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
