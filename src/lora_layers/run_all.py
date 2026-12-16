"""Run the whole study inside one Slurm allocation, several runs per GPU.

Phases:
    1. sweep: lr in {1e-4, 3e-4, 1e-3} for full FT, all-layer LoRA and the rank-45 v check,
       plus the 8-shot base model. The grid is extended while the best value is at its edge.
    2. main:  every remaining configuration at its tuned lr (seed 0), and seed 1 for the
       depth blocks, both groups, all-layer LoRA and rank-2 all-layer allocation.
    3. alloc: rank 6 on the two depth blocks with the lowest mean validation loss (seeds 0, 1).
    4. post:  full fine-tuning is run once more at its tuned lr with the model saved, then
       every saved model is evaluated again (lora_layers.posteval) for per-problem losses
       and for the loss on general text, which measures forgetting.
    5. analyze.

Separately, --phase prompt runs the prompt check on a finished study: the base model and
the fine-tuned models are scored under the same prompts (lora_layers.promptcheck).

--dataset addition runs the same study on the synthetic addition task, with its own results
directory (results_addition/).

Finished runs (metrics.json present) are skipped, so the script can be re-submitted after a
time-out and continues where it stopped.

A run that crashes (as opposed to a run whose loss diverges, which is a valid result) is
retried; if it keeps crashing the pipeline stops before any later phase uses its result, so
no learning rate or block is ever chosen from incomplete data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from lora_layers.configs import DATASETS, NUM_BLOCKS, REGISTRY, run_id

LR_GRID = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
INITIAL_LRS = [1e-4, 3e-4, 1e-3]
SECOND_SEED = ["lora_all_r8", "grp_mlp_r3", "grp_attn_r9", "alloc_all_r2"] + [
    f"depth_b{b}" for b in range(NUM_BLOCKS)
]
SWEEP_CONFIGS = {"full": "full_ft", "lora": "lora_all_r8"}
RANK_CHECK = "mat_v_r45"
MAX_ATTEMPTS = 3
POLL_S = 5.0
SMOKE_EVAL_EXAMPLES = 32  # shared by the smoke runs and their post-evaluation
SMOKE_NEW_TOKENS = 48  # generation length of the smoke-test runs
POSTEVAL_PER_GPU = 2  # post-evaluation processes per GPU


@dataclass
class Job:
    """One training/evaluation run to launch.

    Attributes:
        config: Configuration name.
        lr: Learning rate, None for the few-shot baseline.
        seed: Seed.
        blocks: Blocks for the allocation run.
        attempts: Number of launches so far.
    """

    config: str
    lr: float | None
    seed: int
    blocks: tuple[int, ...] | None = None
    attempts: int = 0

    @property
    def rid(self) -> str:
        """Run identifier (directory name)."""
        return run_id(self.config, self.lr, self.seed, self.blocks)

    def argv(self, out: Path, extra: list[str]) -> list[str]:
        """Command line of the run.

        Args:
            out: Runs directory.
            extra: Extra arguments passed to every run.

        Returns:
            Argument list for subprocess.
        """
        cmd = [sys.executable, "-m", "lora_layers.train", "--config", self.config]
        cmd += ["--seed", str(self.seed), "--out", str(out)]
        if self.lr is not None:
            cmd += ["--lr", f"{self.lr:g}"]
        if self.blocks:
            cmd += ["--blocks", ",".join(map(str, self.blocks))]
        return cmd + extra


def detect_gpus() -> list[str]:
    """Return the GPU ids visible to this job."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [g for g in env.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True)
        n = sum(1 for line in out.stdout.splitlines() if line.startswith("GPU"))
        return [str(i) for i in range(n)] or ["cpu"]
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ["cpu"]


def read_metrics(runs_dir: Path, rid: str) -> dict | None:
    """Return a run's metrics, or None if it has not finished.

    Args:
        runs_dir: Runs directory.
        rid: Run identifier.

    Returns:
        Metrics dict or None.
    """
    path = runs_dir / rid / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def _describe(m: dict) -> str:
    """One-line result of a finished run for the orchestrator log."""
    if m.get("diverged"):
        return "DIVERGED (loss not finite)"
    parts = [f"val_loss {m['val_loss']:.4f}", f"strict {m['strict_acc']:.3f}"]
    if m.get("peak_mem_gb") is not None:
        parts.append(f"peak {m['peak_mem_gb']:.1f} GB")
    if m.get("val_loss_bf16_autocast") is not None:
        parts.append(f"bf16-vs-fp32 {m['val_loss_bf16_autocast'] - m['val_loss']:+.4f}")
    return ", ".join(parts)


def run_jobs(
    jobs: list[Job], runs_dir: Path, gpus: list[str], slots_per_gpu: int, extra: list[str]
) -> list[str]:
    """Run jobs in parallel, `slots_per_gpu` processes per GPU, retrying crashed runs.

    Args:
        jobs: Jobs to run.
        runs_dir: Runs directory.
        gpus: GPU ids.
        slots_per_gpu: Concurrent runs per GPU.
        extra: Extra arguments for every run.

    Returns:
        Run ids that crashed MAX_ATTEMPTS times.
    """
    pending = [j for j in jobs if read_metrics(runs_dir, j.rid) is None]
    print(f"[run_all] {len(pending)} jobs to run, {len(jobs) - len(pending)} already done")
    running: dict[str, tuple[subprocess.Popen, Job, str, IO[str]]] = {}
    failed: list[str] = []
    load = {g: 0 for g in gpus}
    while pending or running:
        while pending and min(load.values()) < slots_per_gpu:
            job = pending.pop(0)
            gpu = min(load, key=lambda g: load[g])
            job.attempts += 1
            (runs_dir / job.rid).mkdir(parents=True, exist_ok=True)
            log = (runs_dir / job.rid / "stdout.log").open("a")
            env = dict(os.environ)
            if gpu != "cpu":
                env["CUDA_VISIBLE_DEVICES"] = gpu
            proc = subprocess.Popen(
                job.argv(runs_dir, extra), stdout=log, stderr=subprocess.STDOUT, env=env
            )
            running[job.rid] = (proc, job, gpu, log)
            load[gpu] += 1
            print(f"[run_all] start {job.rid} on gpu {gpu} (attempt {job.attempts})", flush=True)
        time.sleep(POLL_S)
        for rid, (proc, job, gpu, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            load[gpu] -= 1
            del running[rid]
            metrics = read_metrics(runs_dir, rid)
            if proc.returncode == 0 and metrics is not None:
                print(f"[run_all] done  {rid}: {_describe(metrics)}", flush=True)
            elif job.attempts < MAX_ATTEMPTS:
                print(f"[run_all] CRASH {rid} (exit {proc.returncode}), retrying", flush=True)
                pending.append(job)
            else:
                print(
                    f"[run_all] CRASH {rid} {MAX_ATTEMPTS} times, see "
                    f"{runs_dir / rid / 'stdout.log'}",
                    flush=True,
                )
                failed.append(rid)
    return failed


def run_or_abort(
    phase: str,
    jobs: list[Job],
    runs_dir: Path,
    gpus: list[str],
    slots_per_gpu: int,
    extra: list[str],
) -> None:
    """Run jobs and stop the whole pipeline if any of them keeps crashing.

    Args:
        phase: Phase name for the error message.
        jobs: Jobs to run.
        runs_dir: Runs directory.
        gpus: GPU ids.
        slots_per_gpu: Concurrent runs per GPU.
        extra: Extra arguments for every run.

    Raises:
        SystemExit: If a run crashed MAX_ATTEMPTS times.
    """
    failed = run_jobs(jobs, runs_dir, gpus, slots_per_gpu, extra)
    if failed:
        raise SystemExit(
            f"[run_all] ABORT in phase '{phase}': {len(failed)} run(s) crashed: {failed}. "
            "Later phases depend on them, so nothing further was run. Fix the cause and "
            "submit again; finished runs are skipped."
        )


def _val_loss(runs_dir: Path, rid: str) -> float:
    """Validation loss of a finished run; inf if its training diverged.

    Args:
        runs_dir: Runs directory.
        rid: Run identifier.

    Returns:
        Validation loss.

    Raises:
        RuntimeError: If the run has no metrics (it never finished).
    """
    m = read_metrics(runs_dir, rid)
    if m is None:
        raise RuntimeError(f"run {rid} has no metrics.json; it did not finish")
    if m.get("diverged") or m.get("val_loss") is None:
        return float("inf")
    v = float(m["val_loss"])
    return v if math.isfinite(v) else float("inf")


def pick_lr(losses: dict[float, float]) -> tuple[float, float | None]:
    """Choose the lr with the lowest validation loss and say whether to extend the grid.

    Args:
        losses: lr -> validation loss (inf if diverged).

    Returns:
        (best lr, next lr to try or None if the best lies inside the grid).
    """
    tried = sorted(losses)
    best = min(tried, key=lambda lr: losses[lr])
    i = LR_GRID.index(best)
    if best == tried[0] and i > 0 and LR_GRID[i - 1] not in losses:
        return best, LR_GRID[i - 1]
    if best == tried[-1] and i < len(LR_GRID) - 1 and LR_GRID[i + 1] not in losses:
        return best, LR_GRID[i + 1]
    return best, None


def _jsonable(losses: dict[float, float]) -> dict[str, float | str]:
    """Format lr -> loss for JSON; diverged runs become the string "diverged"."""
    return {f"{k:g}": (v if v != float("inf") else "diverged") for k, v in sorted(losses.items())}


def phase_sweep(
    args: argparse.Namespace, runs_dir: Path, gpus: list[str], extra: list[str]
) -> dict:
    """Tune lr for full FT and all-layer LoRA; run the rank-45 check and the 8-shot baseline.

    Args:
        args: CLI arguments.
        runs_dir: Runs directory.
        gpus: GPU ids.
        extra: Extra run arguments.

    Returns:
        The lr choice record (also written to lr_choice.json).
    """
    lrs = {g: list(INITIAL_LRS) for g in SWEEP_CONFIGS}
    jobs = [Job("base_8shot", None, 0)]
    jobs += [Job(cfg, lr, 0) for g, cfg in SWEEP_CONFIGS.items() for lr in lrs[g]]
    jobs += [Job(RANK_CHECK, lr, 0) for lr in INITIAL_LRS]
    run_or_abort("sweep", jobs, runs_dir, gpus, args.slots_per_gpu, extra)
    choice: dict = {}

    def choose() -> list[tuple[str, float]]:
        """Record the current best lr per group; return (group, lr) extensions needed."""
        ext = []
        for g, cfg in SWEEP_CONFIGS.items():
            losses = {lr: _val_loss(runs_dir, run_id(cfg, lr, 0)) for lr in lrs[g]}
            if all(v == float("inf") for v in losses.values()) and min(lrs[g]) == LR_GRID[0]:
                raise SystemExit(f"[run_all] ABORT: every {cfg} learning rate diverged")
            best, nxt = pick_lr(losses)
            choice[g] = best
            choice[f"{g}_val_losses"] = _jsonable(losses)
            if nxt is not None:
                ext.append((g, nxt))
        return ext

    for _ in range(args.max_extensions):
        ext = choose()
        if not ext:
            break
        for g, lr in ext:
            print(f"[run_all] best {g} lr is at the grid edge, adding {lr:g}", flush=True)
            lrs[g].append(lr)
        new_jobs = [Job(SWEEP_CONFIGS[g], lr, 0) for g, lr in ext]
        run_or_abort("sweep (grid extension)", new_jobs, runs_dir, gpus, args.slots_per_gpu, extra)
    still_at_edge = [g for g, _ in choose()]
    still_at_edge += [g for g in SWEEP_CONFIGS if choice[g] in (LR_GRID[0], LR_GRID[-1])]
    choice["at_grid_edge"] = sorted(set(still_at_edge))
    if still_at_edge and args.max_extensions > 0:
        print(f"[run_all] WARNING: best lr still at the grid edge for {still_at_edge}", flush=True)
    check = {lr: _val_loss(runs_dir, run_id(RANK_CHECK, lr, 0)) for lr in INITIAL_LRS}
    choice["rank45_v_val_losses"] = _jsonable(check)
    choice["rank45_v_best"] = min(check, key=lambda lr: check[lr])
    (runs_dir.parent / "lr_choice.json").write_text(json.dumps(choice, indent=2))
    print(f"[run_all] lr choice: {json.dumps(choice)}", flush=True)
    return choice


def load_lr_choice(runs_dir: Path) -> dict:
    """Read lr_choice.json written by the sweep phase.

    Args:
        runs_dir: Runs directory.

    Returns:
        The lr choice record.
    """
    path = runs_dir.parent / "lr_choice.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run the sweep phase first")
    return json.loads(path.read_text())


def main_jobs(choice: dict) -> list[Job]:
    """Jobs of the main phase: every trained config at its tuned lr, plus second seeds.

    Args:
        choice: The lr choice record.

    Returns:
        Jobs, with the depth runs first because the allocation phase waits on them.
    """
    jobs: list[Job] = []
    for name, cfg in REGISTRY.items():
        if cfg.kind == "fewshot" or cfg.needs_blocks:
            continue
        lr = choice[cfg.lr_group]
        jobs.append(Job(name, lr, 0))
        if name in SECOND_SEED:
            jobs.append(Job(name, lr, 1))
    jobs.sort(key=lambda j: not j.config.startswith("depth"))
    return jobs


def best_blocks(runs_dir: Path, lr: float, n: int = 2) -> tuple[int, ...]:
    """Return the n depth blocks with the lowest validation loss, averaged over both seeds.

    Args:
        runs_dir: Runs directory.
        lr: LoRA learning rate.
        n: Number of blocks.

    Returns:
        Sorted block indices.
    """
    scores = {}
    for b in range(NUM_BLOCKS):
        vals = [_val_loss(runs_dir, run_id(f"depth_b{b}", lr, s)) for s in (0, 1)]
        scores[b] = sum(vals) / len(vals)
    print(f"[run_all] depth block mean val losses: {scores}", flush=True)
    if sum(v != float("inf") for v in scores.values()) < n:
        raise SystemExit("[run_all] ABORT: fewer than two depth blocks trained without diverging")
    ranked = sorted(scores, key=lambda b: scores[b])
    return tuple(sorted(ranked[:n]))


def phase_alloc(
    args: argparse.Namespace, runs_dir: Path, gpus: list[str], extra: list[str]
) -> None:
    """Rank 6 on the two best depth blocks, seeds 0 and 1.

    Args:
        args: CLI arguments.
        runs_dir: Runs directory.
        gpus: GPU ids.
        extra: Extra run arguments.
    """
    lr = load_lr_choice(runs_dir)["lora"]
    blocks = best_blocks(runs_dir, lr)
    (runs_dir.parent / "alloc_blocks.json").write_text(json.dumps({"blocks": list(blocks)}))
    print(f"[run_all] allocation run uses blocks {blocks}", flush=True)
    jobs = [Job("alloc_best_r6", lr, s, blocks) for s in (0, 1)]
    run_or_abort("alloc", jobs, runs_dir, gpus, args.slots_per_gpu, extra)


def posteval_argv(results: Path, dataset: str, shard: int, n_shards: int, smoke: bool) -> list[str]:
    """Command line of one post-evaluation process.

    Args:
        results: Results directory.
        dataset: Dataset name.
        shard: Index of this process.
        n_shards: Number of processes sharing the targets.
        smoke: Use the reduced smoke-test evaluation sets.

    Returns:
        Argument list for subprocess.
    """
    cmd = [sys.executable, "-m", "lora_layers.posteval", "--results", str(results)]
    cmd += ["--dataset", dataset, "--shard", f"{shard}/{n_shards}"]
    if smoke:
        cmd += ["--max-eval-examples", str(SMOKE_EVAL_EXAMPLES), "--max-text-chunks", "8"]
    return cmd


def phase_post(args: argparse.Namespace, runs_dir: Path, gpus: list[str], extra: list[str]) -> None:
    """Evaluate the saved models again: per-problem losses and forgetting.

    Full fine-tuning does not keep its weights in the sweep (2 GB per run), so its tuned
    configuration is trained once more with the model saved, into posteval/runs/. Then
    lora_layers.posteval runs as POSTEVAL_PER_GPU processes per GPU.

    Args:
        args: CLI arguments.
        runs_dir: Runs directory.
        gpus: GPU ids.
        extra: Extra run arguments.

    Raises:
        SystemExit: If the rerun or a post-evaluation process fails.
    """
    results = runs_dir.parent
    lr = load_lr_choice(runs_dir)["full"]
    rerun_dir = results / "posteval" / "runs"
    rerun_dir.mkdir(parents=True, exist_ok=True)
    run_or_abort(
        "post (full fine-tuning rerun)",
        [Job("full_ft", lr, 0)],
        rerun_dir,
        gpus,
        args.slots_per_gpu,
        extra + ["--save-model"],
    )
    n_shards = len(gpus) * POSTEVAL_PER_GPU
    run_shards(
        "post",
        [posteval_argv(results, args.dataset, i, n_shards, args.smoke) for i in range(n_shards)],
        gpus,
    )
    n_done = len(list((results / "posteval").glob("*.json")))
    print(f"[run_all] post-evaluation done, {n_done} models evaluated", flush=True)


def run_shards(phase: str, cmds: list[list[str]], gpus: list[str]) -> None:
    """Run the processes of a sharded evaluation at once, spread over the GPUs.

    Args:
        phase: Phase name for the error message.
        cmds: One command line per process.
        gpus: GPU ids.

    Raises:
        SystemExit: If a process fails.
    """
    procs = []
    for i, cmd in enumerate(cmds):
        gpu = gpus[i % len(gpus)]
        env = dict(os.environ)
        if gpu != "cpu":
            env["CUDA_VISIBLE_DEVICES"] = gpu
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [proc.wait() for proc in procs]
    if any(codes):
        raise SystemExit(
            f"[run_all] ABORT in phase '{phase}': exit codes {codes} of its evaluation "
            "processes; see the messages above. Fix the cause and submit again; what is "
            "finished is skipped."
        )


def promptcheck_argv(
    results: Path, dataset: str, shard: int, n_shards: int, smoke: bool
) -> list[str]:
    """Command line of one process of the prompt check.

    Args:
        results: Results directory.
        dataset: Dataset name.
        shard: Index of this process.
        n_shards: Number of processes sharing the (model, prompt) pairs.
        smoke: Use the evaluation settings of the smoke-test runs.

    Returns:
        Argument list for subprocess.
    """
    cmd = [sys.executable, "-m", "lora_layers.promptcheck", "--results", str(results)]
    cmd += ["--dataset", dataset, "--shard", f"{shard}/{n_shards}"]
    if smoke:
        cmd += ["--max-eval-examples", str(SMOKE_EVAL_EXAMPLES)]
        cmd += ["--max-new-tokens", str(SMOKE_NEW_TOKENS)]
    return cmd


def phase_prompt(args: argparse.Namespace, runs_dir: Path, gpus: list[str]) -> None:
    """Score the base and the fine-tuned models under identical prompts, then summarize.

    Args:
        args: CLI arguments.
        runs_dir: Runs directory of a finished study.
        gpus: GPU ids.

    Raises:
        SystemExit: If the study has not been run, or an evaluation process fails.
    """
    results = runs_dir.parent
    load_lr_choice(runs_dir)  # stops with a clear message if the study has not been run
    n_shards = len(gpus) * args.slots_per_gpu
    cmds = [
        promptcheck_argv(results, args.dataset, i, n_shards, args.smoke) for i in range(n_shards)
    ]
    run_shards("prompt", cmds, gpus)
    from lora_layers.promptcheck import main as promptcheck_main

    promptcheck_main(["--results", str(results), "--summarize"])
    n_done = len(list((results / "promptcheck").glob("*.json")))
    print(f"[run_all] prompt check done, {n_done} model and prompt pairs scored", flush=True)


def check_dataset(results: Path, dataset: str) -> None:
    """Refuse to mix two datasets in one results directory.

    The dataset of a results directory is recorded in dataset.txt on first use. A directory
    without the file that already has runs predates the option and holds GSM8K runs.

    Args:
        results: Results directory.
        dataset: Dataset requested for this invocation.

    Raises:
        SystemExit: If the directory belongs to another dataset.
    """
    marker = results / "dataset.txt"
    if marker.exists():
        existing = marker.read_text().strip()
    elif any((results / "runs").glob("*/metrics.json")):
        existing = "gsm8k"
    else:
        existing = dataset
    if existing != dataset:
        raise SystemExit(
            f"[run_all] {results} holds {existing} runs but --dataset {dataset} was given; "
            "use another --results directory"
        )
    marker.write_text(dataset + "\n")


def main(argv: list[str] | None = None) -> None:
    """Entry point.

    Args:
        argv: Arguments, None for sys.argv.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--phase",
        choices=["all", "sweep", "main", "alloc", "post", "analyze", "prompt"],
        default="all",
        help="prompt: the prompt check on a finished study; not part of 'all'",
    )
    p.add_argument("--dataset", choices=DATASETS, default="gsm8k")
    p.add_argument(
        "--results",
        type=Path,
        default=None,
        help="default: results/ for gsm8k, results_<dataset>/ otherwise (plus _smoke)",
    )
    p.add_argument("--slots-per-gpu", type=int, default=4)
    p.add_argument(
        "--max-extensions",
        type=int,
        default=5,
        help="rounds of learning-rate grid extension; 5 reaches both ends of the grid",
    )
    p.add_argument("--smoke", action="store_true", help="tiny data, *_smoke/; pipeline check")
    p.add_argument(
        "--train-args",
        default="",
        help='extra args for every train run, e.g. "--micro-batch-size 4"',
    )
    args = p.parse_args(argv)

    extra: list[str] = ["--dataset", args.dataset]
    if args.results is None:
        name = "results" if args.dataset == "gsm8k" else f"results_{args.dataset}"
        args.results = Path(name + ("_smoke" if args.smoke else ""))
    if args.smoke:
        extra += ["--max-train-examples", "96", "--max-eval-examples", str(SMOKE_EVAL_EXAMPLES)]
        extra += ["--max-new-tokens", str(SMOKE_NEW_TOKENS), "--eval-every", "2"]
        args.max_extensions = 0
    extra += shlex.split(args.train_args)
    runs_dir = args.results / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    check_dataset(args.results, args.dataset)
    gpus = detect_gpus()
    print(
        f"[run_all] dataset {args.dataset}, gpus {gpus}, {args.slots_per_gpu} runs per gpu, "
        f"results in {args.results}",
        flush=True,
    )

    t0 = time.time()
    if args.phase in ("all", "sweep"):
        phase_sweep(args, runs_dir, gpus, extra)
    if args.phase in ("all", "main"):
        jobs = main_jobs(load_lr_choice(runs_dir))
        run_or_abort("main", jobs, runs_dir, gpus, args.slots_per_gpu, extra)
    if args.phase in ("all", "alloc"):
        phase_alloc(args, runs_dir, gpus, extra)
    if args.phase in ("all", "post"):
        phase_post(args, runs_dir, gpus, extra)
    if args.phase in ("all", "post", "analyze"):
        from lora_layers.analyze import main as analyze_main

        analyze_main(["--results", str(args.results)])
    if args.phase == "prompt":
        phase_prompt(args, runs_dir, gpus)
    print(f"[run_all] finished in {(time.time() - t0) / 60:.1f} min; failed runs: none", flush=True)


if __name__ == "__main__":
    main()
