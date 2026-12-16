"""Tables and plots from the post-evaluation: loss confidence intervals and forgetting.

Called by lora_layers.analyze when <results>/posteval/ holds outputs of lora_layers.posteval.

Writes <results>/summary/{post_summary,post_comparisons,post_lr}.{csv,md} and
<results>/plots/{test_loss,forgetting,learn_vs_forget}.png.

Forgetting is the increase of the loss on general text (WikiText-2 test) over the base
model. All confidence intervals are 95% paired bootstrap intervals: over the test problems
for the task loss, over the text chunks for forgetting. Losses are token-weighted means, so
problems are resampled together with their token counts. Configurations with two seeds use
the mean of the two per-example losses; the intervals then cover the sampling of problems,
not run-to-run variation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox

from lora_layers.analyze import (
    EXP_ORDER,
    NEUTRAL,
    SERIES,
    SWEPT,
    TEXT2,
    _idx,
    _style,
    comparison_pairs,
    write_table,
)

BASE = "base"  # target name used by lora_layers.posteval for the untrained model
BASE_CONFIG = "base_8shot"  # the config whose row and comparisons the base model fills
SPLITS = ("val", "test", "text")
Vec = dict[str, np.ndarray]  # "<split>_loss_sum" and "<split>_tokens" arrays of one config
POINT_CLEARANCE = 5.5  # points kept free around a scatter marker (its radius is 4.7)
# Label positions tried in order: (dx, dy) in points from the marker, and the text anchor.
LABEL_SPOTS = (
    (0, 7, "center", "bottom"),
    (0, -7, "center", "top"),
    (8, 0, "left", "center"),
    (-8, 0, "right", "center"),
    (6, 6, "left", "bottom"),
    (-6, 6, "right", "bottom"),
    (6, -6, "left", "top"),
    (-6, -6, "right", "top"),
)


def load_post(results: Path) -> dict[str, dict]:
    """Load every finished post-evaluation target.

    Args:
        results: Results directory.

    Returns:
        Target name -> {"meta": aggregates, "<split>_loss_sum": (n,), "<split>_tokens": (n,)}.
    """
    out = {}
    for path in sorted((results / "posteval").glob("*.json")):
        npz = path.with_suffix(".npz")
        if not npz.exists():
            continue
        with np.load(npz) as arrays:
            out[path.stem] = {"meta": json.loads(path.read_text()), **dict(arrays)}
    return out


def config_vectors(main: pd.DataFrame, post: dict[str, dict]) -> dict[str, Vec]:
    """Seed-averaged per-example loss sums for every configuration that is fully evaluated.

    Args:
        main: Main runs (tuned learning rates).
        post: Output of load_post.

    Returns:
        Config -> arrays. The base model appears under BASE_CONFIG. A configuration is left
        out unless every one of its main runs was post-evaluated.

    Raises:
        RuntimeError: If two targets were evaluated on different examples.
    """
    groups = {name: list(g["run_id"]) for name, g in main.groupby("config")}
    groups[BASE_CONFIG] = [BASE]
    ref = post.get(BASE) or next(iter(post.values()))
    vecs: dict[str, Vec] = {}
    for name, rids in groups.items():
        if not all(r in post for r in rids):
            continue
        vec: Vec = {}
        for split in SPLITS:
            tokens = ref[f"{split}_tokens"]
            for r in rids:
                if not np.array_equal(post[r][f"{split}_tokens"], tokens):
                    raise RuntimeError(f"{r} was post-evaluated on other {split} examples")
            sums = [post[r][f"{split}_loss_sum"] for r in rids]
            vec[f"{split}_loss_sum"] = np.mean(sums, axis=0)  # (n,)
            vec[f"{split}_tokens"] = tokens.astype(np.float64)  # (n,)
        vecs[name] = vec
    return vecs


def ratio_ci(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Percentile 95% CI of sum(num) / sum(den) over resampled examples.

    Args:
        num: (n,) per-example loss sums, or differences of loss sums.
        den: (n,) per-example token counts.

    Returns:
        (low, high).
    """
    idx = _idx(None, num)  # (n_boot, n)
    ratios = num[idx].sum(axis=1) / den[idx].sum(axis=1)  # (n_boot,)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def _stat(vec: Vec, split: str) -> tuple[float, float, float]:
    """Token-weighted mean loss of a split with its CI."""
    num, den = vec[f"{split}_loss_sum"], vec[f"{split}_tokens"]
    return (float(num.sum() / den.sum()), *ratio_ci(num, den))


def _diff(a: Vec, b: Vec, split: str) -> tuple[float, float, float]:
    """Paired difference (a - b) of the mean loss of a split with its CI."""
    num, den = a[f"{split}_loss_sum"] - b[f"{split}_loss_sum"], a[f"{split}_tokens"]
    return (float(num.sum() / den.sum()), *ratio_ci(num, den))


def post_summary(
    summary: pd.DataFrame, vecs: dict[str, Vec], post: dict[str, dict]
) -> pd.DataFrame:
    """One row per configuration: task loss with CI, general-text loss, and forgetting.

    Args:
        summary: Main summary table (order, accuracy, parameter counts).
        vecs: Output of config_vectors.
        post: Output of load_post.

    Returns:
        Table in the order of the summary.
    """
    base = vecs.get(BASE_CONFIG)
    rows = []
    for _, s in summary.iterrows():
        name = s["config"]
        if name not in vecs:
            continue
        v = vecs[name]
        test, test_lo, test_hi = _stat(v, "test")
        text, text_lo, text_hi = _stat(v, "text")
        is_base = name == BASE_CONFIG
        kinds = {t["meta"]["kind"] for t in post.values() if t["meta"].get("config") == name}
        row = {
            "config": "base (no training)" if is_base else name,
            "experiment": s["experiment"],
            "n_seeds": 1 if is_base else int(s["n_seeds"]),
            "trainable_params": 0 if is_base else int(s["trainable_params"]),
            "source": "base model"
            if is_base
            else ("rerun with saved model" if "full" in kinds else "saved adapter"),
            "strict_acc": np.nan if is_base else s["strict_acc"],
            "val_loss": _stat(v, "val")[0],
            "val_loss_in_main_table": s["val_loss"],
            "test_loss": test,
            "test_loss_ci_lo": test_lo,
            "test_loss_ci_hi": test_hi,
            "text_loss": text,
            "text_loss_ci_lo": text_lo,
            "text_loss_ci_hi": text_hi,
        }
        if base is not None:
            if is_base:
                row.update(forgetting=0.0, forgetting_ci_lo=np.nan, forgetting_ci_hi=np.nan)
            else:
                d, lo, hi = _diff(v, base, "text")
                row.update(forgetting=d, forgetting_ci_lo=lo, forgetting_ci_hi=hi)
            row["forgetting_pct"] = 100 * row["forgetting"] / _stat(base, "text")[0]
        rows.append(row)
    return pd.DataFrame(rows)


def post_comparisons(summary: pd.DataFrame, vecs: dict[str, Vec]) -> pd.DataFrame:
    """Paired differences (A - B) in test loss and in general-text loss.

    Uses the comparisons of the accuracy analysis. A negative test-loss difference means A
    fits the task better; a negative forgetting difference means A forgot less.

    Args:
        summary: Main summary table.
        vecs: Output of config_vectors.

    Returns:
        One row per comparison whose two sides are fully evaluated.
    """

    def side(names: list[str]) -> Vec | None:
        if not names or not all(n in vecs for n in names):
            return None
        keys = vecs[names[0]].keys()
        return {k: np.mean([vecs[n][k] for n in names], axis=0) for k in keys}

    rows = []
    for hyp, desc, a, b in comparison_pairs(set(vecs), summary):
        va, vb = side(a), side(b)
        if va is None or vb is None:
            continue
        row: dict[str, object] = {"hypothesis": hyp, "comparison": desc}
        for split, key in (("test", "test_loss"), ("text", "forgetting")):
            d, lo, hi = _diff(va, vb, split)
            row[f"{key}_diff"] = d
            row[f"{key}_ci_lo"], row[f"{key}_ci_hi"] = lo, hi
            row[f"{key}_sig"] = bool(lo > 0 or hi < 0)
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:  # the base model is evaluated without examples in the prompt
        out["comparison"] = out["comparison"].str.replace("base 8-shot", "base model (0-shot)")
    return out


def post_lr(df: pd.DataFrame, post: dict[str, dict]) -> pd.DataFrame:
    """Task loss and forgetting of the swept LoRA configurations at every learning rate.

    Args:
        df: All runs.
        post: Output of load_post.

    Returns:
        One row per post-evaluated sweep run (seed 0).
    """
    base = post.get(BASE)
    rows = []
    swept = df["config"].isin(SWEPT) & (df["kind"] == "lora") & (df["seed"] == 0)
    sweep = df[swept].sort_values(["config", "lr"])
    for _, r in sweep.iterrows():
        t = post.get(r["run_id"])
        if t is None:
            continue
        m = t["meta"]
        row = {"config": r["config"], "lr": r["lr"], "val_loss": m["val_loss"]}
        row.update(test_loss=m["test_loss"], text_loss=m["text_loss"])
        if base is not None:
            row["forgetting"] = m["text_loss"] - base["meta"]["text_loss"]
        rows.append(row)
    return pd.DataFrame(rows)


def split_off_scale(table: pd.DataFrame, key: str) -> tuple[pd.DataFrame, str]:
    """Separate rows whose value would flatten all the others in a plot.

    A row is off scale if its absolute value is more than 3 times the largest absolute
    value of the remaining rows (typically full fine-tuning next to the LoRA runs).

    Args:
        table: Rows to draw.
        key: Column that is plotted.

    Returns:
        (rows to draw, note naming the rows left out with their values, "" if none).
    """
    keep = table
    while len(keep) > 2:
        worst = keep[key].abs().idxmax()
        rest = keep.drop(index=worst)
        if keep.loc[worst, key] == 0 or abs(keep.loc[worst, key]) <= 3 * rest[key].abs().max():
            break
        keep = rest
    out = table.drop(index=keep.index)
    note = ", ".join(f"{r['config']} {r[key]:.3f}" for _, r in out.iterrows())
    return keep, (f"off scale, not drawn: {note}" if note else "")


SHORT = {"lora_all_r8": "all r8", "full_ft": "full FT", "alloc_all_r2": "all r2"}


def short_name(config: str) -> str:
    """Short point label for the scatter plot, e.g. mat_gate_r8 -> gate, depth_b2 -> b2."""
    if config in SHORT:
        return SHORT[config]
    parts = config.split("_")
    if parts[0] == "alloc":
        return "best " + parts[-1]
    return parts[1] if len(parts) > 1 else config


def _dots(
    table: pd.DataFrame, key: str, xlabel: str, title: str, out: Path, zero: str | None = None
) -> None:
    """Horizontal dot plot of one measure with its CI, one row per configuration.

    Args:
        table: Rows to draw, top to bottom, with columns key, key_ci_lo and key_ci_hi.
        key: Column to plot.
        xlabel: Axis label.
        title: Figure title.
        out: Output PNG path.
        zero: Label of a reference line at 0, or None for no line.
    """
    if table.empty:
        return
    table, note = split_off_scale(table, key)
    y = np.arange(len(table))[::-1]
    val = table[key].to_numpy(dtype=float)
    lo = np.nan_to_num(val - table[f"{key}_ci_lo"].to_numpy(dtype=float))
    hi = np.nan_to_num(table[f"{key}_ci_hi"].to_numpy(dtype=float) - val)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(table) + 1.5))
    ax.errorbar(
        val,
        y,
        xerr=np.clip(np.vstack([lo, hi]), 0.0, None),
        fmt="o",
        color=SERIES[0],
        ecolor=TEXT2,
        markersize=7,
        markeredgecolor="white",
        capsize=3,
        linewidth=1.5,
    )
    if zero is not None:
        ax.axvline(0.0, color=NEUTRAL, linestyle="--", linewidth=1.5)
        ax.annotate(
            zero,
            (0.0, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -10),
            textcoords="offset points",
            fontsize=8,
            color=TEXT2,
        )
    ax.set_yticks(y, list(table["config"]))
    ax.set_ylim(-0.7, len(table) - 0.3)
    ax.set_xlabel(xlabel + (f"\n{note}" if note else ""))
    ax.set_title(title, fontsize=11)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_learn_vs_forget(table: pd.DataFrame, out: Path) -> None:
    """Scatter of task loss against forgetting, one point per trained configuration.

    Args:
        table: Post summary without the base model.
        out: Output PNG path.
    """
    if table.empty or "forgetting" not in table:
        return
    table, note = split_off_scale(table, "forgetting")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, exp in enumerate(EXP_ORDER):
        g = table[table["experiment"] == exp]
        if g.empty:
            continue
        ax.scatter(
            g["test_loss"],
            g["forgetting"],
            s=70,
            color=SERIES[i],
            edgecolor="white",
            linewidth=1.5,
            label=exp,
            zorder=3,
        )
    ax.axhline(0.0, color=NEUTRAL, linestyle="--", linewidth=1.5)
    ax.set_xlabel("test loss on the task (lower is better)" + (f"\n{note}" if note else ""))
    ax.set_ylabel("forgetting: increase of general-text loss")
    ax.set_title("Learning against forgetting (dashed line: base model)", fontsize=11)
    ax.legend(
        frameon=False,
        fontsize=8,
        title="experiment",
        title_fontsize=8,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    ax.margins(x=0.06, y=0.12)
    _style(ax)
    fig.tight_layout()
    # Placed last: the positions are measured in pixels, so the layout must be final.
    ordered = table.sort_values("test_loss")
    place_labels(
        ax,
        ordered["test_loss"].to_numpy(),
        ordered["forgetting"].to_numpy(),
        [short_name(c) for c in ordered["config"]],
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def place_labels(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, names: list[str]) -> None:
    """Label scatter points, each at the first spot that touches no point and no other label.

    Args:
        ax: Axes with final limits and layout.
        xs: X positions of the points, in data units, (n,).
        ys: Y positions of the points, in data units, (n,).
        names: Label of each point.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = ax.transData.transform(np.column_stack([xs, ys]))  # (n, 2) pixel positions
    r = POINT_CLEARANCE * fig.dpi / 72
    taken = [Bbox.from_extents(x - r, y - r, x + r, y + r) for x, y in px]
    for x, y, name in zip(xs, ys, names, strict=True):
        for k, (dx, dy, ha, va) in enumerate((*LABEL_SPOTS, LABEL_SPOTS[0])):
            text = ax.annotate(
                name,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7,
                color=TEXT2,
            )
            box = text.get_window_extent(renderer).expanded(1.08, 1.15)
            # The extra last round takes the first spot when every spot touches something.
            if k == len(LABEL_SPOTS) or not any(box.overlaps(b) for b in taken):
                taken.append(box)
                break
            text.remove()


def run(
    results: Path, summary: pd.DataFrame, main: pd.DataFrame, df: pd.DataFrame, tables: bool = True
) -> bool:
    """Write the post-evaluation tables and plots, if there is a post-evaluation.

    Args:
        results: Results directory.
        summary: Main summary table.
        main: Main runs.
        df: All runs.
        tables: Write the tables too (False redraws the plots only).

    Returns:
        False if the results directory has no post-evaluation outputs.
    """
    post = load_post(results)
    if not post:
        return False
    vecs = config_vectors(main, post)
    table = post_summary(summary, vecs, post)
    if table.empty:
        return False
    if tables:
        write_table(table, results / "summary" / "post_summary")
        write_table(post_comparisons(summary, vecs), results / "summary" / "post_comparisons")
        write_table(post_lr(df, post), results / "summary" / "post_lr")
    plot_dir = results / "plots"
    trained = table[table["source"] != "base model"]
    base = table[table["source"] == "base model"]
    note = f" (base model, no training: {base['test_loss'].iloc[0]:.3f})" if len(base) else ""
    _dots(
        trained,
        "test_loss",
        "test loss per solution token, 95% CI over problems",
        f"Task loss by configuration{note}",
        plot_dir / "test_loss.png",
    )
    if "forgetting" in table:
        _dots(
            trained,
            "forgetting",
            "increase of general-text loss over the base model, 95% CI over text chunks",
            "Forgetting by configuration",
            plot_dir / "forgetting.png",
            zero="base model",
        )
        plot_learn_vs_forget(trained, plot_dir / "learn_vs_forget.png")
    return True
