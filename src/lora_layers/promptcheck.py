"""Score the base model and the fine-tuned models under identical prompts.

Example:
    python -m lora_layers.promptcheck --results results
    python -m lora_layers.promptcheck --results results_addition --dataset addition
    python -m lora_layers.promptcheck --results results --summarize

The study compares the base model with an 8-shot prompt against fine-tuned models that get
the question only, so that comparison changes the model and the prompt together. Here every
model answers the test set under every prompt, which separates the two. It answers: is a
fine-tuned model better or worse than the base model when both see the same prompt, and how
much does the choice of exemplars alone move the base model?

Models: the base model, the all-layer LoRA run (seed 0, tuned learning rate, adapter merged)
and, if its saved model is still there, the rerun of full fine-tuning.

Prompts:
    zero_shot  the question only (what the fine-tuned models were trained with)
    train8     the study's 8 exemplars from the training set (the base_8shot run)
    train8_b   another random draw of 8 training problems
    train8_c   a third draw
    train4     the first 4 of the study's exemplars
    cot8       the 8 hand-written chain-of-thought exemplars of Wei et al. (2022), a prompt in
               wide use for GSM8K; their answers end with "The answer is N."
    cot4       the first 4 of them
The two cot prompts are word problems and exist for GSM8K only; the addition task has the
other five.

Prompts are compared by the stated answer (lora_layers.scoring.extract_answer): the number
after "####" or after "The answer is". The study's two scores do not fit every prompt: the
strict one needs "####", and the last number of the output is wrong whenever a model writes
on after its answer, as the base model does without exemplars. Both are kept in the table.
An addition answer is one line, so there only the first line of an output is read: without
exemplars the base model writes "8 + 55 = 63" and then "Is the above answer correct? (1). no".

Each (model, prompt) pair writes <results>/promptcheck/<model>__<prompt>.jsonl (predictions)
and .json last (accuracies; its presence marks the pair as done). Two pairs repeat runs of the
study (base with train8, and each fine-tuned model with zero_shot); they must reproduce the
accuracy of those runs, otherwise the script stops. --summarize writes
<results>/summary/prompt_check.{csv,md} with bootstrap confidence intervals.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from lora_layers.analyze import _idx, bootstrap_ci, write_table
from lora_layers.configs import DATASETS, MODEL_ID
from lora_layers.data import (
    N_SHOTS,
    SPLIT_SEED,
    Example,
    format_fewshot_prompt,
    keep_longest,
    load_splits,
    tokenize_example,
)
from lora_layers.posteval import Target, find_targets, load_model
from lora_layers.scoring import answer_correct, score
from lora_layers.train import generate, pick_device, write_json_atomic

PROMPTS = ("zero_shot", "train8", "train8_b", "train8_c", "train4", "cot8", "cot4")
# The hand-written exemplars are word problems, so the addition task goes without them.
PROMPTS_OF = {"gsm8k": PROMPTS, "addition": PROMPTS[:5]}
MODELS = ("base", "lora_all_r8", "full_ft")
# The (model, prompt) pairs that repeat a run of the study.
STUDY_PROMPT = {"base": "train8", "lora_all_r8": "zero_shot", "full_ft": "zero_shot"}
# Accepted share of test problems scored differently from the study run that a pair repeats.
REPRO_TOL = 0.01

# The eight exemplars of the chain-of-thought prompt for math word problems of Wei et al.,
# "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022):
# (question, reasoning, answer).
COT_EXEMPLARS = (
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers "
        "plant today?",
        "There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6. The answer is 6.",
        "6",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in "
        "the parking lot?",
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.",
        "5",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they "
        "have left in total?",
        "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had "
        "32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.",
        "39",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How "
        "many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he "
        "gave Denny 20 - 12 = 8. The answer is 8.",
        "8",
    ),
    (
        "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How "
        "many toys does he have now?",
        "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is "
        "4 more toys. 5 + 4 = 9. The answer is 9.",
        "9",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each "
        "day, from monday to thursday. How many computers are now in the server room?",
        "There were originally 9 computers. For each of 4 days, 5 more computers were added. "
        "So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29.",
        "29",
    ),
    (
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 "
        "more. How many golf balls did he have at the end of wednesday?",
        "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. "
        "After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33.",
        "33",
    ),
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she "
        "has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8.",
        "8",
    ),
)


def exemplar_sets(
    splits: dict[str, list[Example]], dataset: str = "gsm8k"
) -> dict[str, list[Example]]:
    """Exemplars of every prompt of a dataset.

    Args:
        splits: Output of load_splits.
        dataset: "gsm8k" or "addition".

    Returns:
        Prompt name -> exemplars (none for zero_shot), in the order of PROMPTS_OF[dataset].
    """
    shots = list(splits["shots"])
    sets = {"zero_shot": [], "train8": shots, "train4": shots[:4]}
    taken = {e.idx for e in shots}
    for k, name in enumerate(("train8_b", "train8_c"), start=2):
        pool = [e for e in splits["train"] if e.idx not in taken]
        sets[name] = random.Random(SPLIT_SEED + k).sample(pool, N_SHOTS)
        taken |= {e.idx for e in sets[name]}
    cot = [Example(-1 - i, q, a, gold) for i, (q, a, gold) in enumerate(COT_EXEMPLARS)]
    sets["cot8"], sets["cot4"] = cot, cot[:4]
    return {name: sets[name] for name in PROMPTS_OF[dataset]}


def answer_text(output: str, dataset: str) -> str:
    """The part of a generation in which its answer is looked for.

    Args:
        output: Truncated generation.
        dataset: "gsm8k" or "addition".

    Returns:
        The whole output for GSM8K, whose solutions take several lines; the first line that
        is not empty for the addition task, whose answer is one line.
    """
    if dataset != "addition":
        return output
    lines = [line for line in output.splitlines() if line.strip()]
    return lines[0] if lines else ""


def pick_models(results: Path) -> list[tuple[str, Target]]:
    """The models of the check that are saved under a results directory.

    Args:
        results: Results directory of the GSM8K study.

    Returns:
        (label, target) pairs: the base model, the all-layer LoRA run of seed 0 at the tuned
        learning rate, and the full fine-tuning rerun if its saved model exists.

    Raises:
        RuntimeError: If the study is not finished far enough to have the LoRA run.
    """
    choice_path = results / "lr_choice.json"
    if not choice_path.exists():
        raise RuntimeError(f"{choice_path} missing: the prompt check needs the finished study")
    choice = json.loads(choice_path.read_text())
    targets = find_targets(results)
    out = [("base", targets[0])]
    for label, kind, lr in (
        ("lora_all_r8", "lora", choice["lora"]),
        ("full_ft", "full", choice["full"]),
    ):
        found = [
            t
            for t in targets
            if t.kind == kind
            and t.metrics["config"] == label
            and t.metrics["seed"] == 0
            and np.isclose(t.metrics["lr"], lr)
        ]
        if len(found) > 1:
            raise RuntimeError(f"several saved {label} runs: {[t.name for t in found]}")
        if found:
            out.append((label, found[0]))
        elif kind == "lora":
            raise RuntimeError(f"no finished {label} run of seed 0 at lr {lr:g} with an adapter")
    return out


def study_reference(
    label: str, target: Target, prompt: str, args: argparse.Namespace
) -> dict[str, float | str | None]:
    """Accuracies of the study run that a (model, prompt) pair repeats, if it repeats one.

    Args:
        label: Model label.
        target: The model.
        prompt: Prompt name.
        args: CLI arguments.

    Returns:
        Dict with study_run, study_strict_acc and study_lenient_acc (None if no run is repeated).

    Raises:
        RuntimeError: If the study run was made with other evaluation settings.
    """
    none = {"study_run": None, "study_strict_acc": None, "study_lenient_acc": None}
    if STUDY_PROMPT[label] != prompt or target.metrics is None:
        return none
    theirs = {"dataset": "gsm8k"} | (target.run_args or {})  # older runs: GSM8K, key absent
    mine = {
        "dataset": args.dataset,
        "max_eval_examples": str(args.max_eval_examples),
        "max_new_tokens": str(args.max_new_tokens),
        "gen_batch_size": str(args.gen_batch_size),
    }
    differ = {k: (theirs.get(k, v), v) for k, v in mine.items() if theirs.get(k, v) != v}
    if differ:
        raise RuntimeError(
            f"{target.metrics['run_id']} was evaluated with other settings than this check "
            f"(setting: (run, check)): {differ}"
        )
    return {
        "study_run": target.metrics["run_id"],
        "study_strict_acc": float(target.metrics["strict_acc"]),
        "study_lenient_acc": float(target.metrics["lenient_acc"]),
    }


def check_finished(out_dir: Path, args: argparse.Namespace) -> None:
    """Refuse to continue a check whose finished pairs were made with other settings.

    Args:
        out_dir: The promptcheck directory.
        args: CLI arguments.

    Raises:
        RuntimeError: If a finished pair used another test subset or generation length.
    """
    mine = (args.dataset, bool(args.max_eval_examples), args.max_new_tokens)
    for path in sorted(out_dir.glob("*.json")):
        meta = json.loads(path.read_text())
        theirs = (meta.get("dataset", "gsm8k"), meta["smoke"], meta["max_new_tokens"])
        if theirs != mine:
            raise RuntimeError(
                f"{path} was made with other settings (dataset, subset of the test set, new "
                f"tokens): {theirs}, now {mine}; delete {out_dir} and run the check again"
            )


def summarize(results: Path) -> pd.DataFrame:
    """One row per (prompt, model): accuracy by stated answer, CI, difference to the base model.

    Accuracies are computed here from the saved outputs, so a finished check can be
    summarized again without generating anything.

    Args:
        results: Results directory.

    Returns:
        The table, prompts in the order of PROMPTS, models in the order of MODELS.

    Raises:
        RuntimeError: If nothing was evaluated, or the pairs used different test subsets.
    """
    out_dir = results / "promptcheck"
    metas = {}
    for path in sorted(out_dir.glob("*.json")):
        meta = json.loads(path.read_text())
        metas[(meta["model"], meta["prompt"])] = meta
    if not metas:
        raise RuntimeError(f"no finished prompt check under {out_dir}")
    sizes = {(m.get("dataset", "gsm8k"), m["n_test"], m["max_new_tokens"]) for m in metas.values()}
    if len(sizes) != 1:
        raise RuntimeError(
            f"{out_dir} mixes evaluation settings (dataset, test size, new tokens): "
            f"{sorted(sizes)}; delete it and run the check again"
        )
    dataset = next(iter(sizes))[0]
    correct = {}
    for key in metas:
        rows = [
            json.loads(line)
            for line in (out_dir / f"{key[0]}__{key[1]}.jsonl").read_text().splitlines()
        ]
        correct[key] = {
            k: np.array([r[f"{k}_correct"] for r in rows], dtype=float)  # (n_test,)
            for k in ("strict", "lenient")
        }
        correct[key]["answer"] = np.array(
            [answer_correct(answer_text(r["output"], dataset), r["gold"]) for r in rows],
            dtype=float,
        )  # (n_test,)
        correct[key]["idx"] = np.array([r["idx"] for r in rows])  # (n_test,) problem ids
    table = []
    for prompt in PROMPTS:
        for model in MODELS:
            key = (model, prompt)
            if key not in metas:
                continue
            meta, vec = metas[key], correct[key]["answer"]
            idx = _idx(None, vec)  # (n_boot, n_test)
            lo, hi = bootstrap_ci(vec, idx)
            row = {
                "prompt": prompt,
                "n_shots": meta["n_shots"],
                "model": model,
                "n_test": meta["n_test"],
                "answer_acc": float(vec.mean()),
                "answer_ci_lo": lo,
                "answer_ci_hi": hi,
                "diff_vs_base": np.nan,
                "diff_ci_lo": np.nan,
                "diff_ci_hi": np.nan,
                "diff_sig": "",
                "strict_acc": float(correct[key]["strict"].mean()),
                "last_number_acc": float(correct[key]["lenient"].mean()),
                "study_strict_acc": meta["study_strict_acc"],
            }
            if model != "base" and ("base", prompt) in correct:
                base = correct[("base", prompt)]
                if not np.array_equal(base["idx"], correct[key]["idx"]):
                    raise RuntimeError(f"{model} and base answered other problems for {prompt}")
                diff = vec - base["answer"]  # (n_test,) paired by problem
                dlo, dhi = bootstrap_ci(diff, idx)
                row.update(
                    diff_vs_base=float(diff.mean()),
                    diff_ci_lo=dlo,
                    diff_ci_hi=dhi,
                    diff_sig=str(dlo > 0 or dhi < 0),
                )
            table.append(row)
    return pd.DataFrame(table)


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
    p.add_argument("--shard", default="0/1", help="i/n: evaluate every n-th pair, offset i")
    p.add_argument("--summarize", action="store_true", help="write the table from finished pairs")
    p.add_argument("--gen-batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument(
        "--max-eval-examples",
        type=int,
        default=None,
        help="smoke tests only: must equal the value the runs were made with",
    )
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Evaluate every (model, prompt) pair of this shard that is not done yet, or summarize.

    Args:
        argv: Arguments, None for sys.argv.

    Raises:
        RuntimeError: If a pair that repeats a study run does not reproduce its accuracy.
    """
    args = parse_args(argv)
    out_dir = args.results / "promptcheck"
    if args.summarize:
        table = summarize(args.results)
        (args.results / "summary").mkdir(parents=True, exist_ok=True)
        write_table(table, args.results / "summary" / "prompt_check")
        cols = ["prompt", "model", "answer_acc", "diff_vs_base", "diff_sig", "strict_acc"]
        print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"[promptcheck] wrote {args.results / 'summary' / 'prompt_check.md'}", flush=True)
        return

    shard, n_shards = (int(x) for x in args.shard.split("/"))
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_names = PROMPTS_OF[args.dataset]
    pairs = [(m, t, prompt) for m, t in pick_models(args.results) for prompt in prompt_names]
    # Settings are checked for every pair before anything is written, so that a check started
    # with settings other than the study's leaves no results behind.
    refs = {(label, prompt): study_reference(label, t, prompt, args) for label, t, prompt in pairs}
    check_finished(out_dir, args)
    mine = [p for i, p in enumerate(pairs) if i % n_shards == shard]
    todo = [p for p in mine if not (out_dir / f"{p[0]}__{p[2]}.json").exists()]
    tag = f"[promptcheck {shard}/{n_shards}]"
    print(f"{tag} {len(todo)} pairs to evaluate, {len(mine) - len(todo)} done", flush=True)
    if not todo:
        return

    device = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    splits = load_splits(args.dataset)
    test = splits["test"]
    if args.max_eval_examples:  # the same subset as lora_layers.train keeps
        tokenized = [tokenize_example(e, tok) for e in test]
        test = [test[i] for i in keep_longest(tokenized, args.max_eval_examples)]
    shots = exemplar_sets(splits, args.dataset)

    loaded: tuple[str, torch.nn.Module] | None = None
    for label, target, prompt in todo:
        t0 = time.time()
        ref = refs[(label, prompt)]
        if loaded is None or loaded[0] != label:
            loaded = None  # frees the previous model before the next one is loaded
            loaded = (label, load_model(target, device))
        prompts = [format_fewshot_prompt(ex.question, shots[prompt]) for ex in test]
        # As in lora_layers.train: half the batch size for the long few-shot prompts.
        batch_size = max(1, args.gen_batch_size // 2) if shots[prompt] else args.gen_batch_size
        with contextlib.redirect_stdout(io.StringIO()):  # drops the per-batch progress lines
            outs = generate(loaded[1], tok, prompts, device, batch_size, args.max_new_tokens)
        rows = [
            {"idx": ex.idx, "gold": ex.gold, **score(out, ex.gold)}
            for ex, out in zip(test, outs, strict=True)
        ]
        n = len(rows)
        strict = sum(r["strict_correct"] for r in rows) / n
        lenient = sum(r["lenient_correct"] for r in rows) / n
        answer = (
            sum(answer_correct(answer_text(r["output"], args.dataset), r["gold"]) for r in rows) / n
        )
        if ref["study_run"] is not None:
            off = max(
                abs(strict - ref["study_strict_acc"]), abs(lenient - ref["study_lenient_acc"])
            )
            if off * n > max(2, REPRO_TOL * n):
                raise RuntimeError(
                    f"{label} with {prompt} scores strict {strict:.4f}, lenient {lenient:.4f} "
                    f"but the study run {ref['study_run']} scored "
                    f"{ref['study_strict_acc']:.4f}, {ref['study_lenient_acc']:.4f}: "
                    "the check does not repeat the study's evaluation"
                )
        stem = out_dir / f"{label}__{prompt}"
        tmp = stem.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        os.replace(tmp, stem.with_suffix(".jsonl"))
        write_json_atomic(
            stem.with_suffix(".json"),
            {
                "model": label,
                "run": target.name,
                "dataset": args.dataset,
                "prompt": prompt,
                "n_shots": len(shots[prompt]),
                "n_test": n,
                "answer_acc": answer,
                "strict_acc": strict,
                "lenient_acc": lenient,
                "no_number": sum(r["lenient_pred"] is None for r in rows),
                **ref,
                "max_new_tokens": args.max_new_tokens,
                "gen_batch_size": batch_size,
                "time_s": time.time() - t0,
                "smoke": bool(args.max_eval_examples),
            },
        )
        print(
            f"{tag} done {label} with {prompt}: answer {answer:.4f}, strict {strict:.4f}"
            + (f" (study run: {ref['study_strict_acc']:.4f} strict)" if ref["study_run"] else "")
            + f", {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
