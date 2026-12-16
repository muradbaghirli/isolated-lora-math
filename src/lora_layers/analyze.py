"""Aggregate runs into tables, paired bootstrap comparisons and plots.

Example:
    python -m lora_layers.analyze --results results

Writes <results>/summary/{summary,comparisons,lr_sweep}.{csv,md} and <results>/plots/*.png.
If <results>/posteval/ exists (written by lora_layers.posteval), lora_layers.analyze_post adds
loss confidence intervals and the forgetting analysis.
With --plots-only it redraws the plots from the saved summary table, which also works on a
downloaded copy of the results that has no predictions.jsonl files.
Seed-averaged configs use the mean correctness over seeds per problem; single-seed CIs cover
only the sampling of test problems, not run-to-run variation (column `single_seed`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from lora_layers.configs import ATTN, MLP, NUM_BLOCKS, REGISTRY  # noqa: E402

N_BOOT = 10_000
# Validated categorical slots (fixed order), text and grid inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
EXP_ORDER = ["baseline", "a_matrix", "a_group", "b_depth", "c_alloc"]
SWEPT = ["full_ft", "lora_all_r8", "mat_v_r45"]  # configs run at several learning rates
ZOOM_RANGE = (0.995, 1.06)  # y range of the sweep's zoom panel, relative to the best loss


def load_runs(runs_dir: Path) -> pd.DataFrame:
    """Load every finished run's metrics.

    Args:
        runs_dir: Directory containing one folder per run.

    Returns:
        One row per run.
    """
    rows = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("*/metrics.json"))]
    if not rows:
        raise SystemExit(f"no finished runs in {runs_dir}")
    return pd.DataFrame(rows)


def load_correct(runs_dir: Path, rid: str, key: str) -> np.ndarray | None:
    """Per-problem correctness vector of one run.

    Args:
        runs_dir: Runs directory.
        rid: Run id.
        key: "strict_correct" or "lenient_correct".

    Returns:
        (n_test,) float array ordered by problem index, or None if missing.
    """
    path = runs_dir / rid / "predictions.jsonl"
    if not path.exists():
        return None
    recs = [json.loads(line) for line in path.open()]
    recs.sort(key=lambda r: r["idx"])
    return np.array([float(r[key]) for r in recs])


def main_runs(df: pd.DataFrame, lr_choice: dict, alloc_blocks: str | None) -> pd.DataFrame:
    """Select, for each configuration, the runs at its tuned learning rate.

    Diverged runs are dropped, and allocation runs on blocks other than the chosen ones
    (left over from an earlier pass) are ignored.

    Args:
        df: All runs.
        lr_choice: Content of lr_choice.json.
        alloc_blocks: Chosen blocks as "b1,b2", or None if not chosen yet.

    Returns:
        Runs that count for the main results.
    """
    keep = []
    for _, r in df.iterrows():
        if r.get("diverged") is True or pd.isna(r.get("val_loss")):
            keep.append(False)
        elif r["kind"] == "fewshot":
            keep.append(True)
        elif r["config"] == "alloc_best_r6" and r.get("blocks") != alloc_blocks:
            keep.append(False)
        else:
            target = lr_choice.get(r["lr_group"])
            keep.append(target is not None and bool(np.isclose(r["lr"], target)))
    return df[np.array(keep, dtype=bool)].copy()


def bootstrap_ci(vec: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    """Percentile 95% CI of the mean of vec over resampled problems.

    Args:
        vec: (n_test,) per-problem values.
        idx: (n_boot, n_test) resampling indices.

    Returns:
        (low, high).
    """
    means = vec[idx].mean(axis=1)  # (n_boot,)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(
    runs_dir: Path, main: pd.DataFrame, idx: np.ndarray | None
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """One row per configuration, averaged over seeds, with bootstrap CIs.

    Args:
        runs_dir: Runs directory.
        main: Main runs.
        idx: Bootstrap indices, or None to build them from the first vector.

    Returns:
        (summary table, config -> {"strict": vec, "lenient": vec}) seed-averaged vectors.
    """
    vecs: dict[str, dict[str, np.ndarray]] = {}
    rows = []
    for name, g in main.groupby("config"):
        per = {}
        for key, short in (("strict_correct", "strict"), ("lenient_correct", "lenient")):
            vs = [load_correct(runs_dir, rid, key) for rid in g["run_id"]]
            vs = [v for v in vs if v is not None]
            if vs:
                per[short] = np.mean(vs, axis=0)  # (n_test,)
        vecs[name] = per
        row = {
            "config": name,
            "experiment": g["experiment"].iloc[0],
            "rank": int(g["rank"].iloc[0]),
            "blocks": g["blocks"].iloc[0] if "blocks" in g else None,
            "lr": g["lr"].iloc[0],
            "n_seeds": len(g),
            "single_seed": len(g) == 1,
            "trainable_params": int(g["trainable_params"].iloc[0]),
            "val_loss": g["val_loss"].mean(),
            "test_loss": g["test_loss"].mean(),
            "strict_acc": g["strict_acc"].mean(),
            "lenient_acc": g["lenient_acc"].mean(),
            "format_gap": (g["lenient_acc"] - g["strict_acc"]).mean(),
            "strict_acc_seed_sd": g["strict_acc"].std(ddof=1) if len(g) > 1 else np.nan,
            "train_time_s": g["train_time_s"].mean() if "train_time_s" in g else np.nan,
            "eval_time_s": g["eval_time_s"].mean(),
            "peak_mem_gb": g["peak_mem_gb"].mean(),
            "peak_mem_train_gb": (
                g["peak_mem_train_gb"].mean() if "peak_mem_train_gb" in g else np.nan
            ),
            "merge_check_max_diff": (
                g["merge_check_diff"].max() if "merge_check_diff" in g else np.nan
            ),
        }
        for short in ("strict", "lenient"):
            if short in per:
                lo, hi = bootstrap_ci(per[short], _idx(idx, per[short]))
                row[f"{short}_ci_lo"], row[f"{short}_ci_hi"] = lo, hi
        rows.append(row)
    out = pd.DataFrame(rows)
    out["exp_order"] = out["experiment"].map(EXP_ORDER.index)
    out["reg_order"] = out["config"].map(list(REGISTRY).index)
    out = out.sort_values(["exp_order", "reg_order"]).drop(columns=["exp_order", "reg_order"])
    return out.reset_index(drop=True), vecs


_IDX_CACHE: dict[int, np.ndarray] = {}


def _idx(idx: np.ndarray | None, vec: np.ndarray) -> np.ndarray:
    if idx is not None and idx.shape[1] == len(vec):
        return idx
    n = len(vec)
    if n not in _IDX_CACHE:
        _IDX_CACHE[n] = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
    return _IDX_CACHE[n]


def comparison_pairs(
    names: set[str], summary: pd.DataFrame
) -> list[tuple[str, str, list[str], list[str]]]:
    """The comparisons of the study, as (hypothesis, description, configs A, configs B).

    A side with several configs stands for their mean. The same list is used for accuracy
    (comparisons) and for losses and forgetting (lora_layers.analyze_post).

    Args:
        names: Configs that have results.
        summary: Summary table (for the best and worst depth block by validation loss).

    Returns:
        Comparison definitions; sides may name configs without results.
    """
    mats = {n for n in names if n.startswith("mat_")}
    mlp_single = sorted(n for n in mats if REGISTRY[n].target_modules[0] in MLP)
    attn_single = sorted(n for n in mats if REGISTRY[n].target_modules[0] in ATTN)
    depth = [f"depth_b{b}" for b in range(NUM_BLOCKS) if f"depth_b{b}" in names]
    pairs: list[tuple[str, str, list[str], list[str]]] = [
        ("H3", "MLP group vs attention group", ["grp_mlp_r3"], ["grp_attn_r9"]),
        ("H3", "mean MLP single vs mean attention single", mlp_single, attn_single),
        ("H3", "MLP group vs mean MLP single (together vs alone)", ["grp_mlp_r3"], mlp_single),
        ("H3", "attn group vs mean attn single (together vs alone)", ["grp_attn_r9"], attn_single),
        ("H2", "best 2 blocks r6 vs all layers r2", ["alloc_best_r6"], ["alloc_all_r2"]),
        ("H2", "best 2 blocks r6 vs all-layer LoRA r8", ["alloc_best_r6"], ["lora_all_r8"]),
        ("base", "full FT vs all-layer LoRA r8", ["full_ft"], ["lora_all_r8"]),
        ("base", "all-layer LoRA r8 vs base 8-shot", ["lora_all_r8"], ["base_8shot"]),
    ]
    for b in depth:
        pairs.append(("H1", f"{b} vs mean of all depth blocks", [b], depth))
    d = summary[summary["experiment"] == "b_depth"].sort_values("val_loss")
    if len(d) >= 2:
        pairs.append(
            (
                "H1",
                "best vs worst depth block (by val loss)",
                [d["config"].iloc[0]],
                [d["config"].iloc[-1]],
            )
        )
    for n in sorted(names):
        if n not in ("lora_all_r8", "base_8shot", "full_ft", "alloc_best_r6"):
            pairs.append(("vs_all", f"{n} vs all-layer LoRA r8", [n], ["lora_all_r8"]))
    return pairs


def comparisons(vecs: dict[str, dict[str, np.ndarray]], summary: pd.DataFrame) -> pd.DataFrame:
    """Paired bootstrap differences for the hypothesis tests.

    Args:
        vecs: Seed-averaged per-problem correctness per config.
        summary: Summary table (for the best/worst depth block).

    Returns:
        Table of differences (A - B) in strict and lenient accuracy with 95% CIs.
    """

    def mean_of(names: list[str], key: str) -> np.ndarray | None:
        vs = [vecs[n][key] for n in names if n in vecs and key in vecs[n]]
        return np.mean(vs, axis=0) if len(vs) == len(names) and vs else None

    pairs = comparison_pairs(set(vecs), summary)
    rows = []
    for hyp, desc, a, b in pairs:
        row: dict[str, object] = {
            "hypothesis": hyp,
            "comparison": desc,
            "a": "+".join(a),
            "b": "+".join(b),
        }
        ok = False
        for key in ("strict", "lenient"):
            va, vb = mean_of(a, key), mean_of(b, key)
            if va is None or vb is None:
                continue
            diff = va - vb  # (n_test,)
            lo, hi = bootstrap_ci(diff, _idx(None, diff))
            row[f"{key}_diff"] = float(diff.mean())
            row[f"{key}_ci_lo"], row[f"{key}_ci_hi"] = lo, hi
            row[f"{key}_sig"] = bool(lo > 0 or hi < 0)
            ok = True
        if ok:
            rows.append(row)
    return pd.DataFrame(rows)


def lr_sweep_table(df: pd.DataFrame) -> pd.DataFrame:
    """All seed-0 runs of the swept configurations, one row per learning rate.

    Args:
        df: All runs.

    Returns:
        Sweep table.
    """
    sw = df[df["config"].isin(SWEPT) & (df["seed"] == 0)]
    cols = ["config", "lr", "diverged", "val_loss", "test_loss", "strict_acc", "lenient_acc"]
    return sw[[c for c in cols if c in sw]].sort_values(["config", "lr"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- plots


# Legend in a row above the plot area, so it can never cover a bar or an error bar.
LEGEND_ABOVE = {
    "frameon": False,
    "fontsize": 9,
    "loc": "lower left",
    "bbox_to_anchor": (0.0, 1.0),
    "ncol": 2,
    "borderaxespad": 0.2,
}


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def _err(sub: pd.DataFrame, key: str) -> np.ndarray:
    """(2, n) asymmetric error bars in accuracy points."""
    lo = (sub[f"{key}_acc"] - sub[f"{key}_ci_lo"]).to_numpy(dtype=float)
    hi = (sub[f"{key}_ci_hi"] - sub[f"{key}_acc"]).to_numpy(dtype=float)
    return np.clip(np.vstack([lo, hi]), 0.0, None) * 100  # never negative (float rounding)


def plot_lr_sweep(sweep: pd.DataFrame, out: Path) -> None:
    """Validation loss against learning rate: the full range, and a zoom near the minimum.

    Args:
        sweep: Sweep table.
        out: Output PNG path.
    """
    sweep = sweep[sweep["val_loss"].notna()]
    if sweep.empty:
        return
    best = float(sweep["val_loss"].min())
    zoom = (best * ZOOM_RANGE[0], best * ZOOM_RANGE[1])
    in_zoom = sweep[sweep["val_loss"] <= zoom[1]].groupby("config").size()
    # The zoom is worth a panel when it compares curves: two of them with two points each.
    with_zoom = int((in_zoom >= 2).sum()) >= 2
    fig, axes = plt.subplots(
        1, 2 if with_zoom else 1, figsize=(10 if with_zoom else 6.4, 4), sharex=True, squeeze=False
    )
    axes = axes[0]
    for i, (name, g) in enumerate(sweep.groupby("config", sort=False)):
        g = g.sort_values("lr")
        for ax in axes:
            ax.plot(
                g["lr"],
                g["val_loss"],
                color=SERIES[i],
                linewidth=2,
                marker="osD"[i % 3],
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=name,
            )
    axes[0].set_ylabel("validation loss (per solution token)")
    axes[0].set_title("Learning-rate sweep (seed 0)", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    if with_zoom:
        axes[1].set_ylim(*zoom)
        axes[1].set_title("Zoom near the minimum (larger losses off scale)", fontsize=11)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("learning rate")
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_depth(summary: pd.DataFrame, main: pd.DataFrame, out: Path) -> None:
    """Depth profile: strict accuracy with CI, and validation loss per seed, by block.

    Args:
        summary: Summary table.
        main: Main runs (for per-seed losses).
        out: Output PNG path.
    """
    d = summary[summary["experiment"] == "b_depth"].copy()
    if d.empty:
        return
    d["block"] = d["config"].str.replace("depth_b", "").astype(int)
    d = d.sort_values("block")
    labels = [f"{4 * b}-{4 * b + 3}" for b in d["block"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.errorbar(
        d["block"],
        d["strict_acc"] * 100,
        yerr=_err(d, "strict"),
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        capsize=3,
    )
    ref = summary[summary["config"] == "lora_all_r8"]
    if not ref.empty:
        a1.axhline(ref["strict_acc"].iloc[0] * 100, color=NEUTRAL, linestyle="--", linewidth=1.5)
        a1.annotate(
            "all-layer LoRA r8 (4.40M)",
            (1.0, ref["strict_acc"].iloc[0] * 100),
            xycoords=("axes fraction", "data"),
            xytext=(-4, 4),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=TEXT2,
        )
    a1.set_ylabel("strict test accuracy (%), 95% CI")
    a1.set_title("Accuracy by adapted block", fontsize=11)
    md = main[main["experiment"] == "b_depth"].copy()
    md["block"] = md["config"].str.replace("depth_b", "").astype(int)
    a2.scatter(md["block"], md["val_loss"], s=30, color=SERIES[0], alpha=0.45, label="per seed")
    a2.plot(
        d["block"],
        d["val_loss"],
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        label="mean over seeds",
    )
    a2.set_ylabel("validation loss")
    a2.set_title("Validation loss by adapted block", fontsize=11)
    a2.legend(frameon=False, fontsize=9)
    for ax in (a1, a2):
        ax.set_xticks(d["block"], labels)
        ax.set_xlabel("adapted layers (all 7 matrices, rank 8)")
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_hbars(
    summary: pd.DataFrame, names: list[str], title: str, out: Path, color_by_group: bool = False
) -> None:
    """Horizontal bars of strict and lenient accuracy with CIs.

    Args:
        summary: Summary table.
        names: Configs to show, top to bottom.
        title: Figure title.
        out: Output PNG path.
        color_by_group: Show strict accuracy only, colored attention vs MLP, instead of
            the strict and lenient series.
    """
    sub = summary.set_index("config").reindex([n for n in names if n in set(summary["config"])])
    if sub.empty:
        return
    sub = sub.reset_index()
    y = np.arange(len(sub))[::-1]
    h = 0.38
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(sub) + 1.6))
    if color_by_group:
        is_mlp = [all(m in MLP for m in REGISTRY[n].target_modules) for n in sub["config"]]
        colors = [SERIES[1] if m else SERIES[0] for m in is_mlp]
        ax.barh(
            y,
            sub["strict_acc"] * 100,
            height=0.7,
            color=colors,
            edgecolor="white",
            linewidth=2,
            xerr=_err(sub, "strict"),
            error_kw={"ecolor": TEXT2, "capsize": 3},
        )
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(color=SERIES[0], label="attention"),
                Patch(color=SERIES[1], label="MLP"),
            ],
            **LEGEND_ABOVE,
        )
        xlabel = "strict test accuracy (%), 95% CI"
    else:
        ax.barh(
            y + h / 2,
            sub["strict_acc"] * 100,
            height=h,
            color=SERIES[0],
            edgecolor="white",
            linewidth=2,
            label="strict",
            xerr=_err(sub, "strict"),
            error_kw={"ecolor": TEXT2, "capsize": 2},
        )
        ax.barh(
            y - h / 2,
            sub["lenient_acc"] * 100,
            height=h,
            color=SERIES[1],
            edgecolor="white",
            linewidth=2,
            label="lenient",
            xerr=_err(sub, "lenient"),
            error_kw={"ecolor": TEXT2, "capsize": 2},
        )
        ax.legend(**LEGEND_ABOVE)
        xlabel = "test accuracy (%), 95% CI"
    labels = [
        f"{n}{' *' if s else ''}" for n, s in zip(sub["config"], sub["single_seed"], strict=True)
    ]
    ax.set_yticks(y, labels)
    if sub["single_seed"].any():
        xlabel += "\n* single seed: the CI covers the sampling of test problems only"
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11, pad=26)  # leaves room for the legend row under it
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _ramp(n: int) -> list:
    """One sequential hue, light to dark, for series that have a natural order."""
    return [plt.cm.Blues(0.35 + 0.6 * i / max(n - 1, 1)) for i in range(n)]


def _curve_figure(lines: list[tuple[str, Path, object]], title: str, out: Path) -> None:
    """Smoothed training loss (left) and validation loss during training (right).

    Args:
        lines: (label, path of train_log.jsonl, color) for each run in the figure.
        title: Prefix of both panel titles.
        out: Output PNG path.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    drawn = 0
    lo, hi = float("inf"), 0.0
    for label, path, c in lines:
        if not path.exists():
            continue
        log = pd.DataFrame([json.loads(line) for line in path.open()])
        if log.empty:
            continue
        drawn += 1
        smooth = log["loss"].ewm(alpha=0.1).mean()
        lo, hi = min(lo, float(smooth.min())), max(hi, float(smooth.max()))
        a1.plot(log["step"], smooth, color=c, linewidth=2, label=label)
        if "val_loss_autocast" in log:
            v = log.dropna(subset=["val_loss_autocast"])
            a2.plot(
                v["step"],
                v["val_loss_autocast"],
                color=c,
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                label=label,
            )
    if not drawn:
        plt.close(fig)
        return
    a1.set_title(f"{title}: training loss (EMA 0.1)", fontsize=11)
    a2.set_title(f"{title}: validation loss during training", fontsize=11)
    wide = lo > 0 and hi / lo > 5  # e.g. a sweep with a far too high learning rate
    for ax in (a1, a2):
        ax.set_xlabel("optimizer step")
        if wide:  # plain tick labels at 1, 2, 5, 10, ... instead of powers of ten
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        _style(ax)
    a1.set_ylabel("loss (log scale)" if wide else "loss")
    # Outside the plot area, so the legend cannot cover a curve in any figure.
    a2.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_curves(runs_dir: Path, main: pd.DataFrame, df: pd.DataFrame, out_dir: Path) -> None:
    """Training curves for every run.

    Writes one figure per experiment and seed (`<experiment>.png` for seed 0,
    `<experiment>_seed<n>.png` for the others) and one per swept configuration with a line
    per learning rate (`sweep_<config>.png`), so every training run appears in a figure.

    Args:
        runs_dir: Runs directory.
        main: Main runs (tuned learning rate).
        df: All runs, including the other learning rates of the sweeps.
        out_dir: Output directory.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    trained = main[main["kind"] != "fewshot"]
    for (exp, seed), g in trained.groupby(["experiment", "seed"]):
        names = sorted(g["config"], key=list(REGISTRY).index)
        # Depth blocks are ordered, so they get one hue from light to dark.
        cols = _ramp(len(names)) if exp == "b_depth" else [SERIES[i % 8] for i in range(len(names))]
        lines = [
            (n, runs_dir / g[g["config"] == n]["run_id"].iloc[0] / "train_log.jsonl", c)
            for n, c in zip(names, cols, strict=True)
        ]
        seed = int(seed)
        name = f"{exp}.png" if seed == 0 else f"{exp}_seed{seed}.png"
        _curve_figure(lines, f"{exp}, seed {seed}", out_dir / name)
    sweep = df[df["config"].isin(SWEPT) & (df["seed"] == 0)]
    for cfg, g in sweep.groupby("config"):
        g = g.sort_values("lr")
        lines = [
            (f"lr {lr:g}", runs_dir / rid / "train_log.jsonl", c)
            for lr, rid, c in zip(g["lr"], g["run_id"], _ramp(len(g)), strict=True)
        ]
        _curve_figure(lines, f"{cfg} sweep", out_dir / f"sweep_{cfg}.png")


def write_table(df: pd.DataFrame, stem: Path) -> None:
    """Write a table as CSV and Markdown.

    Args:
        df: Table.
        stem: Path without extension.
    """
    df.to_csv(stem.with_suffix(".csv"), index=False)
    md, as_text = markdown_view(df)
    stem.with_suffix(".md").write_text(
        # Without disable_numparse, tabulate would read "3e-06" back as a number.
        md.to_markdown(index=False, floatfmt=".4f", disable_numparse=as_text)
        if _has_tabulate()
        else md.to_string(index=False)
    )


def markdown_view(df: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Copy of a table with the columns that four decimals would print as 0.0000 as text.

    Learning rates (down to 1e-6) are written like "3e-06", and the differences of the
    merge check (around 1e-7) like "7.4e-08". The CSV keeps the full numbers.

    Args:
        df: Table.

    Returns:
        Table for the Markdown file, and the positions of its columns written as text.
    """
    md = df.copy()
    as_text = []
    for i, col in enumerate(md.columns):
        if col == "lr":
            fmt = "{:g}"
        elif str(col).endswith("_diff") and "check" in str(col):
            fmt = "{:.1e}"
        else:
            continue
        md[col] = [fmt.format(v) if pd.notna(v) else "nan" for v in md[col]]
        as_text.append(i)
    return md, as_text


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    """Entry point.

    Args:
        argv: Arguments, None for sys.argv.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument(
        "--plots-only",
        action="store_true",
        help="redraw the plots from the saved summary/summary.csv; tables are left as they are "
        "(works on a results copy without predictions.jsonl)",
    )
    args = p.parse_args(argv)
    runs_dir = args.results / "runs"
    summ_dir, plot_dir = args.results / "summary", args.results / "plots"
    summ_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    df = load_runs(runs_dir)
    if not args.plots_only:
        write_table(df.sort_values("run_id"), summ_dir / "all_runs")
    lr_path = args.results / "lr_choice.json"
    lr_choice = json.loads(lr_path.read_text()) if lr_path.exists() else {}
    blocks_path = args.results / "alloc_blocks.json"
    alloc_blocks = None
    if blocks_path.exists():
        alloc_blocks = ",".join(
            str(b) for b in sorted(json.loads(blocks_path.read_text())["blocks"])
        )
    main_df = main_runs(df, lr_choice, alloc_blocks)
    if main_df.empty:
        raise SystemExit("no usable runs at the tuned learning rates (is lr_choice.json there?)")
    sweep = lr_sweep_table(df)
    if args.plots_only:
        summary_path = summ_dir / "summary.csv"
        if not summary_path.exists():
            raise SystemExit(f"{summary_path} missing: run the full analysis first")
        summary, comp = pd.read_csv(summary_path), pd.DataFrame()
    else:
        summary, vecs = summarize(runs_dir, main_df, None)
        write_table(summary, summ_dir / "summary")
        comp = comparisons(vecs, summary)
        write_table(comp, summ_dir / "comparisons")
        write_table(sweep, summ_dir / "lr_sweep")

    plot_lr_sweep(sweep, plot_dir / "lr_sweep.png")
    plot_depth(summary, main_df, plot_dir / "depth_profile.png")
    a_names = [n for n, c in REGISTRY.items() if c.experiment in ("a_matrix", "a_group")]
    plot_hbars(
        summary,
        a_names,
        "(a) matrix types and groups, ~1.1-1.2M params",
        plot_dir / "matrix_types.png",
        color_by_group=True,
    )
    plot_hbars(
        summary, list(REGISTRY), "All configurations: strict vs lenient", plot_dir / "overview.png"
    )
    plot_hbars(
        summary,
        ["alloc_all_r2", "alloc_best_r6", "lora_all_r8"],
        "(c) allocation at 1.10M params (lora_all_r8: 4.40M, for reference)",
        plot_dir / "allocation.png",
    )
    plot_curves(runs_dir, main_df, df, plot_dir / "training_curves")
    from lora_layers import analyze_post  # imported here: it imports this module

    if analyze_post.run(args.results, summary, main_df, df, tables=not args.plots_only):
        print("[analyze] post-evaluation (loss intervals and forgetting) included", flush=True)
    if args.plots_only:
        print(f"[analyze] redrew the plots in {plot_dir}")
        return

    cols = [
        "config",
        "n_seeds",
        "trainable_params",
        "val_loss",
        "test_loss",
        "strict_acc",
        "strict_ci_lo",
        "strict_ci_hi",
        "lenient_acc",
        "format_gap",
    ]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[[c for c in cols if c in summary]].to_string(index=False))
        if not comp.empty:
            print(
                comp[["comparison", "strict_diff", "strict_ci_lo", "strict_ci_hi"]].to_string(
                    index=False
                )
            )
    print(f"[analyze] wrote {summ_dir} and {plot_dir}")


if __name__ == "__main__":
    main()
