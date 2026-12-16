"""Stand-in for lora_layers.train used by test_pipeline: writes fake results in milliseconds.

Same command line and same output files as the real script, but no model. Validation loss is a
fixed function of the config and lr so the orchestrator's choices can be asserted:
full FT is best at 3e-5 and diverges at >= 1e-3, LoRA is best at 3e-4, depth blocks 2 and 3
are the best two.
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

from lora_layers.configs import get_config, run_id

DEPTH_PENALTY = [0.30, 0.20, 0.00, 0.05, 0.25, 0.40]
N_TEST = 60


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--blocks", default=None)
    p.add_argument("--out", type=Path, required=True)
    args, _ = p.parse_known_args()
    blocks = tuple(int(b) for b in args.blocks.split(",")) if args.blocks else None
    cfg = get_config(args.config, blocks)
    lr = args.lr if cfg.kind != "fewshot" else None
    rid = run_id(cfg.name, lr, args.seed, blocks)
    run_dir = args.out / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    if os.environ.get("FAKE_CRASH") == cfg.name:
        print("simulated crash")
        sys.exit(1)

    base = {
        "run_id": rid,
        "config": cfg.name,
        "experiment": cfg.experiment,
        "kind": cfg.kind,
        "lr_group": cfg.lr_group,
        "lr": lr,
        "seed": args.seed,
        "rank": cfg.rank,
        "blocks": cfg.extra.get("blocks"),
        "trainable_params": 1000 * cfg.rank,
    }
    if cfg.kind == "full" and lr >= 1e-3:
        none = {"val_loss": None, "test_loss": None, "strict_acc": None, "lenient_acc": None}
        (run_dir / "metrics.json").write_text(json.dumps({**base, "diverged": True, **none}))
        return

    if cfg.kind == "fewshot":
        val = 1.0
    else:
        optimum = 3e-5 if cfg.kind == "full" else 3e-4
        val = 0.6 + 0.1 * abs(math.log10(lr / optimum)) + 0.001 * args.seed
        if cfg.name.startswith("depth_b"):
            val += DEPTH_PENALTY[int(cfg.name[-1])]
        with (run_dir / "train_log.jsonl").open("w") as f:
            for step in range(1, 6):
                rec = {"step": step, "loss": val + 1.0 / step, "lr": lr}
                if step == 5:
                    rec["val_loss_autocast"] = val
                f.write(json.dumps(rec) + "\n")

    rng = random.Random(rid)
    n_strict = n_lenient = 0
    with (run_dir / "predictions.jsonl").open("w") as f:
        for i in range(N_TEST):
            lenient = rng.random() < 0.5
            strict = lenient and rng.random() < 0.8
            n_strict += strict
            n_lenient += lenient
            f.write(json.dumps({"idx": i, "strict_correct": strict, "lenient_correct": lenient}))
            f.write("\n")
    metrics = {
        **base,
        "diverged": False,
        "val_loss": val,
        "test_loss": val + 0.05,
        "strict_acc": n_strict / N_TEST,
        "lenient_acc": n_lenient / N_TEST,
        "n_test": N_TEST,
        "train_time_s": 1.0,
        "eval_time_s": 1.0,
        "peak_mem_gb": 5.0,
        "peak_mem_train_gb": 4.0,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    main()
