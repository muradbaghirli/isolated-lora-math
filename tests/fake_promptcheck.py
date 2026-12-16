"""Stand-in for the evaluation processes of lora_layers.promptcheck used by test_pipeline.

Same command line and output files as the real script, no model: every model of the check
(base, all-layer LoRA, the full fine-tuning rerun) gets fake predictions for every prompt.
The fine-tuned models are right more often than the base model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

PROMPTS = ("zero_shot", "train8", "train8_b", "train8_c", "train4", "cot8", "cot4")
N_TEST = 60
P_CORRECT = {"base": 0.3, "lora_all_r8": 0.6, "full_ft": 0.5}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--shard", default="0/1")
    args, _ = p.parse_known_args()
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    out_dir = args.results / "promptcheck"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = PROMPTS[:5] if args.dataset == "addition" else PROMPTS  # no cot for addition
    pairs = [(m, prompt) for m in P_CORRECT for prompt in prompts]
    for i, (model, prompt) in enumerate(pairs):
        if i % n_shards != shard:
            continue
        rng = np.random.default_rng(i)
        lenient = rng.random(N_TEST) < P_CORRECT[model]
        strict = lenient & (not prompt.startswith("cot"))
        # A right answer is stated in the format of the prompt; text with other numbers follows.
        mark = "The answer is {}." if prompt.startswith("cot") else "#### {}"
        if args.dataset == "addition" and prompt == "zero_shot":
            mark = " 1 + 1 = {}\nIs the above answer correct?\n (1). no"  # as the base model
        rows = [
            {
                "idx": j,
                "gold": str(j + 1),
                "output": mark.format(j + 1 if le else 0) + "\nNext: 99 apples",
                "strict_correct": bool(s),
                "lenient_correct": False,
            }
            for j, (s, le) in enumerate(zip(strict, lenient, strict=True))
        ]
        stem = out_dir / f"{model}__{prompt}"
        stem.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        meta = {
            "model": model,
            "dataset": args.dataset,
            "prompt": prompt,
            "n_shots": 0 if prompt == "zero_shot" else int(prompt.rstrip("_bc")[-1]),
            "n_test": N_TEST,
            "strict_acc": float(strict.mean()),
            "lenient_acc": float(lenient.mean()),
            "study_strict_acc": None,
            "max_new_tokens": 256,
            "smoke": False,
        }
        stem.with_suffix(".json").write_text(json.dumps(meta))
        print(f"[fake promptcheck] done {model} with {prompt}", flush=True)


if __name__ == "__main__":
    main()
