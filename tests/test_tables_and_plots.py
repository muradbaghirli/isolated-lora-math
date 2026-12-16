"""Formatting of the Markdown tables and layout decisions of the plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Annotation

from lora_layers import analyze as A
from lora_layers import analyze_post as AP


def test_markdown_keeps_small_numbers_readable(tmp_path: Path) -> None:
    """Learning rates and merge-check differences must not be printed as 0.0000."""
    df = pd.DataFrame(
        {
            "config": ["full_ft", "lora_all_r8", "base_8shot"],
            "lr": [3e-6, 1e-4, np.nan],
            "val_loss": [0.53551234, 0.5377, 0.9742],
            "merge_check_max_diff": [np.nan, 7.35e-8, np.nan],
            "strict_diff": [0.0125, -0.0003, 0.0],
        }
    )
    A.write_table(df, tmp_path / "t")
    md = (tmp_path / "t.md").read_text()
    assert "3e-06" in md and "0.0001" in md
    assert "7.3e-08" in md or "7.4e-08" in md
    assert "0.5355" in md and "-0.0003" in md  # other columns keep four decimals
    back = pd.read_csv(tmp_path / "t.csv")  # the CSV keeps the full numbers
    assert back["lr"].tolist()[:2] == [3e-6, 1e-4]
    assert back["merge_check_max_diff"][1] == 7.35e-8
    assert df["lr"].dtype == float  # the table passed in is not changed


def _sweep(losses: dict[str, list[float]]) -> pd.DataFrame:
    rows = [
        {"config": cfg, "lr": 10.0 ** (i - 5), "val_loss": v}
        for cfg, vals in losses.items()
        for i, v in enumerate(vals)
    ]
    return pd.DataFrame(rows)


def test_lr_sweep_zooms_only_when_the_zoom_compares_curves(tmp_path: Path) -> None:
    """The zoom panel is dropped when only one curve has points near the minimum."""
    close = _sweep({"full_ft": [0.544, 0.536, 0.560], "lora_all_r8": [0.543, 0.538, 0.631]})
    apart = _sweep({"full_ft": [0.517, 0.439, 0.980], "lora_all_r8": [0.471, 0.407, 0.708]})
    A.plot_lr_sweep(close, tmp_path / "close.png")
    A.plot_lr_sweep(apart, tmp_path / "apart.png")
    wide = mpimg.imread(tmp_path / "close.png").shape[1]  # two panels
    narrow = mpimg.imread(tmp_path / "apart.png").shape[1]  # one panel
    assert wide == 1600 and narrow == 1024


def test_scatter_labels_do_not_overlap() -> None:
    """Labels of close points are moved apart, and none covers a point."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    xs = np.array([0.4500, 0.4520, 0.4525, 0.4700, 0.4705, 0.60])
    ys = np.array([0.0110, 0.0118, 0.0105, 0.0300, 0.0304, 0.05])
    ax.scatter(xs, ys, s=70)
    AP.place_labels(ax, xs, ys, ["full FT", "up", "attn", "b1", "q", "k"])
    renderer = fig.canvas.get_renderer()
    labels = [c for c in ax.get_children() if isinstance(c, Annotation)]
    assert sorted(t.get_text() for t in labels) == ["attn", "b1", "full FT", "k", "q", "up"]
    boxes = [t.get_window_extent(renderer) for t in labels]
    for i, a in enumerate(boxes):
        assert not any(a.overlaps(b) for b in boxes[i + 1 :])
        for x, y in ax.transData.transform(np.column_stack([xs, ys])):
            assert not a.contains(x, y)
    plt.close(fig)
