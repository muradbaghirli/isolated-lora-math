"""Evaluate finished runs again from their saved weights: per-problem losses and forgetting.

Example:
    python -m lora_layers.posteval --results results

For the base model, for every LoRA run with a saved adapter, and for the rerun of full
fine-tuning saved with `train --save-model`, this computes, in fp32 with the adapter merged
(exactly as the run was evaluated):

    * the loss of every validation and test problem, so that loss differences between
      configurations get paired bootstrap confidence intervals, and
    * the loss on general text (WikiText-2 test), chunk by chunk. Its increase over the base
      model measures how much of the general language ability a run forgot.

Each target writes <results>/posteval/<name>.npz (per-example loss sums and token counts)
and <name>.json last (aggregates; its presence marks the target as done, so the script can
be run again and continues). The recomputed validation and test losses must reproduce the
run's own metrics, otherwise the script stops: that would mean the saved weights are not the
model that was evaluated.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_layers.configs import DATASETS, MODEL_ID
from lora_layers.data import (
    MAX_LEN,
    collate_train,
    keep_longest,
    load_splits,
    load_text_chunks,
    tokenize_example,
)
from lora_layers.train import pick_device, write_json_atomic

# Largest accepted difference between a recomputed loss and the one in the run's metrics.
# Both are fp32 evaluations of the same merged weights, so they agree to about 1e-5.
CHECK_TOL = 0.002
BASE = "base"  # name of the target without any training


@dataclass(frozen=True)
class Target:
    """One model to evaluate.

    Attributes:
        name: Output file stem: the run id, or "base".
        kind: "base", "lora" or "full".
        path: Adapter directory (lora) or model directory (full); None for the base model.
        metrics: The run's metrics.json, used as the reference for the check; None if absent.
        run_args: The run's command-line arguments from config.json; None if absent.
    """

    name: str
    kind: str
    path: Path | None
    metrics: dict | None
    run_args: dict | None


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def find_targets(results: Path) -> list[Target]:
    """List the models that can be evaluated from what is saved under a results directory.

    Args:
        results: Results directory of one dataset.

    Returns:
        The base model, every finished LoRA run with an adapter, and every finished run
        under posteval/runs with a saved model, sorted by name after the base model.
    """
    targets = []
    base_dirs = sorted((results / "runs").glob("base_8shot__*"))
    base_dir = base_dirs[0] if base_dirs else None
    targets.append(
        Target(
            BASE,
            "base",
            None,
            _read_json(base_dir / "metrics.json") if base_dir else None,
            (_read_json(base_dir / "config.json") or {}).get("args") if base_dir else None,
        )
    )
    found = []
    for runs_dir, sub, kind in (
        (results / "runs", "adapter", "lora"),
        (results / "posteval" / "runs", "model", "full"),
    ):
        for run_dir in sorted(runs_dir.glob("*")):
            metrics = _read_json(run_dir / "metrics.json")
            if metrics is None or metrics.get("diverged") or not (run_dir / sub).is_dir():
                continue
            run_args = (_read_json(run_dir / "config.json") or {}).get("args")
            found.append(Target(run_dir.name, kind, run_dir / sub, metrics, run_args))
    names = [t.name for t in found]
    if len(set(names)) != len(names):
        raise RuntimeError(f"two saved models share a run id: {sorted(names)}")
    return targets + sorted(found, key=lambda t: t.name)


def load_model(target: Target, device: torch.device) -> torch.nn.Module:
    """Load a target as a plain fp32 model, with a LoRA adapter merged into the base weights.

    Args:
        target: What to load.
        device: Device.

    Returns:
        The model in eval mode.
    """
    source = str(target.path) if target.kind == "full" else MODEL_ID
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float32, attn_implementation="sdpa"
    )
    if target.kind == "lora":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(target.path)).merge_and_unload()
    model.config.use_cache = False
    return model.to(device).eval()


def per_example_loss(
    model: torch.nn.Module, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of next-token cross-entropy over the scored tokens of each example of a batch.

    Same computation as lora_layers.train.target_loss_sum, kept per example.

    Args:
        model: Causal LM (not wrapped by PEFT).
        batch: input_ids, attention_mask, labels, each (batch, seq_len); labels are -100
            where masked.

    Returns:
        (loss sums, token counts), each (batch,), on the CPU.
    """
    hidden = model.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state  # (batch, seq_len, hidden)
    shift_labels = batch["labels"][:, 1:]  # (batch, seq_len-1)
    mask = shift_labels != -100  # (batch, seq_len-1)
    logits = model.lm_head(hidden[:, :-1][mask]).float()  # (n_targets, vocab)
    nll = torch.nn.functional.cross_entropy(
        logits, shift_labels[mask], reduction="none"
    )  # (n_targets,)
    rows = mask.nonzero()[:, 0]  # (n_targets,) example index of every scored token
    sums = torch.zeros(mask.shape[0], dtype=torch.float64, device=nll.device)  # (batch,)
    sums.index_add_(0, rows, nll.double())
    return sums.cpu(), mask.sum(dim=1).cpu()


@torch.no_grad()
def example_losses(
    model: torch.nn.Module,
    data: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Loss sum and token count of every example, in the order of `data`.

    Args:
        model: Model.
        data: Tokenized (input_ids, labels).
        pad_id: Padding token id.
        device: Device.
        batch_size: Batch size.

    Returns:
        (loss sums as float64 (n,), token counts as int64 (n,)).
    """
    sums = np.zeros(len(data), dtype=np.float64)  # (n,)
    counts = np.zeros(len(data), dtype=np.int64)  # (n,)
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    for s in range(0, len(order), batch_size):
        ids = order[s : s + batch_size]
        batch = collate_train([data[i] for i in ids], pad_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        loss_sum, n_tok = per_example_loss(model, batch)
        sums[ids] = loss_sum.numpy()
        counts[ids] = n_tok.numpy()
    return sums, counts


def _mean(sums: np.ndarray, counts: np.ndarray) -> float:
    """Token-weighted mean loss."""
    return float(sums.sum() / max(int(counts.sum()), 1))


def check_target(target: Target, args: argparse.Namespace, val: float, test: float) -> dict:
    """Compare recomputed losses with the run's own metrics and its evaluation settings.

    Args:
        target: The evaluated target.
        args: CLI arguments.
        val: Recomputed validation loss.
        test: Recomputed test loss.

    Returns:
        Dict with the reference losses and the absolute differences (None without reference).

    Raises:
        RuntimeError: If the run used another dataset or evaluation subset, or a loss
            differs from the run's metrics by more than CHECK_TOL.
    """
    out: dict[str, float | None] = {
        "ref_val_loss": None,
        "ref_test_loss": None,
        "val_check_diff": None,
        "test_check_diff": None,
    }
    if target.run_args is not None:
        ran_on = target.run_args.get("dataset", "gsm8k")
        limit = target.run_args.get("max_eval_examples", "None")
        if ran_on != args.dataset or limit != str(args.max_eval_examples):
            raise RuntimeError(
                f"{target.name} was run on dataset {ran_on} with max_eval_examples {limit}, "
                f"but posteval was started with {args.dataset} and {args.max_eval_examples}"
            )
    if target.metrics is None:
        return out
    for key, value in (("val", val), ("test", test)):
        ref = target.metrics.get(f"{key}_loss")
        if ref is None:
            continue
        diff = abs(value - float(ref))
        out[f"ref_{key}_loss"], out[f"{key}_check_diff"] = float(ref), diff
        if not diff <= CHECK_TOL:
            raise RuntimeError(
                f"{target.name}: recomputed {key} loss {value:.5f} differs from the run's "
                f"{float(ref):.5f} (tolerance {CHECK_TOL}); the saved weights are not the "
                "model that was evaluated"
            )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments, None for sys.argv.

    Returns:
        Parsed namespace.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--dataset", choices=DATASETS, default="gsm8k")
    p.add_argument("--shard", default="0/1", help="i/n: evaluate every n-th target, offset i")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--text-batch-size", type=int, default=4)
    p.add_argument("--text-chunk-len", type=int, default=MAX_LEN)
    p.add_argument("--max-text-chunks", type=int, default=None, help="smoke tests only")
    p.add_argument(
        "--max-eval-examples",
        type=int,
        default=None,
        help="smoke tests only: must equal the value the runs were made with",
    )
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Evaluate every target of this shard that is not done yet.

    Args:
        argv: Arguments, None for sys.argv.
    """
    args = parse_args(argv)
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    out_dir = args.results / "posteval"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [t for i, t in enumerate(find_targets(args.results)) if i % n_shards == shard]
    todo = [t for t in targets if not (out_dir / f"{t.name}.json").exists()]
    tag = f"[posteval {shard}/{n_shards}]"
    print(f"{tag} {len(todo)} targets to evaluate, {len(targets) - len(todo)} done", flush=True)
    if not todo:
        return

    device = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    splits = load_splits(args.dataset)
    data = {}
    for k in ("val", "test"):
        tokenized = [tokenize_example(e, tok) for e in splits[k]]
        data[k] = [tokenized[i] for i in keep_longest(tokenized, args.max_eval_examples)]
    data["text"] = load_text_chunks(tok, args.text_chunk_len, args.max_text_chunks)
    if not data["text"]:
        raise RuntimeError("the general text is shorter than one chunk")

    for target in todo:
        t0 = time.time()
        model = load_model(target, device)
        arrays = {}
        for k in ("val", "test", "text"):
            bs = args.text_batch_size if k == "text" else args.eval_batch_size
            arrays[f"{k}_loss_sum"], arrays[f"{k}_tokens"] = example_losses(
                model, data[k], tok.pad_token_id, device, bs
            )
        del model
        means = {k: _mean(arrays[f"{k}_loss_sum"], arrays[f"{k}_tokens"]) for k in data}
        check = check_target(target, args, means["val"], means["test"])
        tmp = out_dir / f"{target.name}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, out_dir / f"{target.name}.npz")
        m = target.metrics or {}
        write_json_atomic(
            out_dir / f"{target.name}.json",
            {
                "name": target.name,
                "kind": target.kind,
                "dataset": args.dataset,
                "config": m.get("config") if target.kind != "base" else BASE,
                "lr": m.get("lr") if target.kind != "base" else None,
                "seed": m.get("seed") if target.kind != "base" else None,
                "val_loss": means["val"],
                "test_loss": means["test"],
                "text_loss": means["text"],
                "n_val": len(data["val"]),
                "n_test": len(data["test"]),
                "n_text_chunks": len(data["text"]),
                "text_chunk_len": args.text_chunk_len,
                **check,
                "smoke": bool(args.max_eval_examples or args.max_text_chunks),
            },
        )
        diff = check["val_check_diff"]
        print(
            f"{tag} done {target.name}: val {means['val']:.4f}, test {means['test']:.4f}, "
            f"text {means['text']:.4f}, check "
            f"{'n/a' if diff is None else format(diff, '.1e')}, {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
