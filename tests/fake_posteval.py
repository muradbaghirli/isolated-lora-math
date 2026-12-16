"""Stand-in for lora_layers.posteval used by test_pipeline: writes fake outputs, no model.

Same command line and output files as the real script. The fake training script saves no
weights, so every finished LoRA run counts as a target, as do the base model and the runs
under posteval/runs. Losses reproduce each run's metrics; forgetting grows with the number
of trainable parameters.
"""

import argparse
import json
from pathlib import Path

import numpy as np

SIZES = {"val": 20, "test": 60, "text": 30}


def _arrays(name: str, means: dict[str, float]) -> dict[str, np.ndarray]:
    out = {}
    for k, n in SIZES.items():
        tokens = np.random.default_rng(len(k)).integers(5, 40, size=n)  # same for every target
        noise = np.random.default_rng(abs(hash((name, k))) % 2**32).normal(0.0, 0.05, size=n)
        sums = tokens * (means[k] + noise)
        sums += (means[k] * tokens.sum() - sums.sum()) / n  # exact token-weighted mean
        out[f"{k}_loss_sum"], out[f"{k}_tokens"] = sums, tokens
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--shard", default="0/1")
    args, _ = p.parse_known_args()
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    out_dir = args.results / "posteval"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [("base", "base", {"val_loss": 1.0, "test_loss": 1.05})]
    for runs_dir, kind in ((args.results / "runs", "lora"), (out_dir / "runs", "full")):
        for path in sorted(runs_dir.glob("*/metrics.json")):
            m = json.loads(path.read_text())
            if not m.get("diverged") and m["kind"] == kind:
                targets.append((path.parent.name, kind, m))
    for i, (name, kind, m) in enumerate(targets):
        if i % n_shards != shard:
            continue
        text = 3.0 + (0.0 if kind == "base" else 1e-5 * m["trainable_params"])
        means = {"val": m["val_loss"], "test": m["test_loss"], "text": text}
        np.savez(out_dir / f"{name}.npz", **_arrays(name, means))
        meta = {
            "name": name,
            "kind": kind,
            "dataset": args.dataset,
            "config": "base" if kind == "base" else m["config"],
            "lr": m.get("lr"),
            "seed": m.get("seed"),
            "val_loss": means["val"],
            "test_loss": means["test"],
            "text_loss": means["text"],
        }
        (out_dir / f"{name}.json").write_text(json.dumps(meta))
        print(f"[fake posteval] done {name}", flush=True)


if __name__ == "__main__":
    main()
