"""End-to-end test of the orchestrator and the analysis with a fake training script."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from lora_layers import analyze, run_all

FAKE = Path(__file__).parent / "fake_train.py"
FAKE_POST = Path(__file__).parent / "fake_posteval.py"
FAKE_PROMPT = Path(__file__).parent / "fake_promptcheck.py"


@pytest.fixture
def fake(monkeypatch):
    real_argv = run_all.Job.argv

    def argv(self, out, extra):
        # [python, -m, lora_layers.train, ...] -> [python, fake_train.py, ...]
        return [sys.executable, str(FAKE)] + real_argv(self, out, extra)[3:]

    real_post = run_all.posteval_argv

    def post_argv(*args):
        # [python, -m, lora_layers.posteval, ...] -> [python, fake_posteval.py, ...]
        return [sys.executable, str(FAKE_POST)] + real_post(*args)[3:]

    real_prompt = run_all.promptcheck_argv

    def prompt_argv(*args):
        return [sys.executable, str(FAKE_PROMPT)] + real_prompt(*args)[3:]

    monkeypatch.setattr(run_all.Job, "argv", argv)
    monkeypatch.setattr(run_all, "posteval_argv", post_argv)
    monkeypatch.setattr(run_all, "promptcheck_argv", prompt_argv)
    monkeypatch.setattr(run_all, "POLL_S", 0.05)
    monkeypatch.setattr(run_all, "detect_gpus", lambda: ["0", "1"])
    monkeypatch.delenv("FAKE_CRASH", raising=False)


def test_full_pipeline(fake, tmp_path):
    res = tmp_path / "res"
    run_all.main(["--results", str(res), "--slots-per-gpu", "4"])

    choice = json.loads((res / "lr_choice.json").read_text())
    assert choice["lora"] == 3e-4
    # 1e-4 is the best of the first grid for full FT -> extended to 3e-5, then 1e-5.
    assert choice["full"] == 3e-5
    assert set(choice["full_val_losses"]) == {"1e-05", "3e-05", "0.0001", "0.0003", "0.001"}
    assert choice["full_val_losses"]["0.001"] == "diverged"
    assert choice["at_grid_edge"] == []
    assert json.loads((res / "alloc_blocks.json").read_text()) == {"blocks": [2, 3]}

    done = sorted(p.parent.name for p in (res / "runs").glob("*/metrics.json"))
    # 36 planned training runs + 2 grid-extension runs + the 8-shot baseline
    assert len(done) == 39
    assert "alloc_best_r6__blk2-3__lr0.0003__s0" in done
    assert "alloc_best_r6__blk2-3__lr0.0003__s1" in done

    summary = pd.read_csv(res / "summary" / "summary.csv").set_index("config")
    assert len(summary) == 20  # 19 trained configs + base_8shot
    two_seed = set(run_all.SECOND_SEED) | {"alloc_best_r6"}
    assert len(two_seed) == 11
    for name, row in summary.iterrows():
        assert row["n_seeds"] == (2 if name in two_seed else 1), name
        assert row["strict_ci_lo"] <= row["strict_acc"] <= row["strict_ci_hi"], name
    assert summary.loc["full_ft", "lr"] == 3e-5

    comp = pd.read_csv(res / "summary" / "comparisons.csv")
    assert {"H1", "H2", "H3"} <= set(comp["hypothesis"])
    assert "best 2 blocks r6 vs all layers r2" in set(comp["comparison"])
    sweep = pd.read_csv(res / "summary" / "lr_sweep.csv")
    assert len(sweep) == 5 + 3 + 3

    for name in ("lr_sweep", "depth_profile", "matrix_types", "overview", "allocation"):
        assert (res / "plots" / f"{name}.png").stat().st_size > 0
    for exp in ("baseline", "a_matrix", "a_group", "b_depth", "c_alloc"):
        assert (res / "plots" / "training_curves" / f"{exp}.png").exists()
    # Every run has a training curve: second seeds and the other sweep learning rates too.
    for name in ("b_depth_seed1", "c_alloc_seed1", "sweep_full_ft", "sweep_lora_all_r8"):
        assert (res / "plots" / "training_curves" / f"{name}.png").exists()

    # Post-evaluation: full FT is rerun once with its model saved, outside the main runs.
    assert (res / "dataset.txt").read_text().strip() == "gsm8k"
    assert [p.parent.name for p in (res / "posteval" / "runs").glob("*/metrics.json")] == [
        "full_ft__lr3e-05__s0"
    ]
    post = pd.read_csv(res / "summary" / "post_summary.csv").set_index("config")
    assert len(post) == 20  # every row of the summary, the base model in place of base_8shot
    assert post.loc["base (no training)", "forgetting"] == 0
    assert post.loc["full_ft", "source"] == "rerun with saved model"
    for name, row in post.drop(index="base (no training)").iterrows():
        assert row["test_loss_ci_lo"] <= row["test_loss"] <= row["test_loss_ci_hi"], name
        assert row["forgetting_ci_lo"] <= row["forgetting"] <= row["forgetting_ci_hi"], name
        assert row["val_loss"] == pytest.approx(row["val_loss_in_main_table"]), name
    # The fake forgetting grows with the parameter count: all-layer r8 forgets more than r2.
    assert post.loc["lora_all_r8", "forgetting"] > post.loc["alloc_all_r2", "forgetting"] > 0
    pcomp = pd.read_csv(res / "summary" / "post_comparisons.csv")
    assert list(pcomp["comparison"]) == [
        c.replace("base 8-shot", "base model (0-shot)") for c in comp["comparison"]
    ]
    row = pcomp.set_index("comparison").loc["depth_b0 vs all-layer LoRA r8"]
    assert row["test_loss_diff"] == pytest.approx(
        post.loc["depth_b0", "test_loss"] - post.loc["lora_all_r8", "test_loss"]
    )
    assert row["test_loss_ci_lo"] <= row["test_loss_diff"] <= row["test_loss_ci_hi"]
    assert len(pd.read_csv(res / "summary" / "post_lr.csv")) == 3 + 3  # LoRA sweeps, seed 0
    for name in ("test_loss", "forgetting", "learn_vs_forget"):
        assert (res / "plots" / f"{name}.png").stat().st_size > 0


def test_crash_aborts_then_resume_completes(fake, tmp_path, monkeypatch):
    res = tmp_path / "res"
    monkeypatch.setenv("FAKE_CRASH", "full_ft")
    with pytest.raises(SystemExit) as exc:
        run_all.main(["--results", str(res)])
    assert "ABORT" in str(exc.value)
    # No learning rate was chosen and no later phase started.
    assert not (res / "lr_choice.json").exists()
    assert not list((res / "runs").glob("depth_*"))
    assert not list((res / "runs").glob("full_ft*/metrics.json"))

    monkeypatch.delenv("FAKE_CRASH")
    run_all.main(["--results", str(res)])
    assert len(list((res / "runs").glob("*/metrics.json"))) == 39
    assert (res / "summary" / "summary.csv").exists()


def test_stale_alloc_runs_are_ignored(fake, tmp_path):
    res = tmp_path / "res"
    run_all.main(["--results", str(res)])
    # An allocation run on other blocks, left over from an earlier pass.
    stale = run_all.Job("alloc_best_r6", 3e-4, 0, (0, 5))
    assert run_all.run_jobs([stale], res / "runs", ["0"], 1, []) == []
    run_all.main(["--results", str(res), "--phase", "analyze"])
    summary = pd.read_csv(res / "summary" / "summary.csv").set_index("config")
    assert summary.loc["alloc_best_r6", "n_seeds"] == 2
    assert summary.loc["alloc_best_r6", "blocks"] == "2,3"


def test_plots_only_works_without_predictions(fake, tmp_path):
    """The plots can be redrawn on a downloaded copy that has no predictions.jsonl."""
    res = tmp_path / "res"
    run_all.main(["--results", str(res)])
    before = (res / "summary" / "summary.csv").read_bytes()
    for path in (res / "runs").glob("*/predictions.jsonl"):
        path.unlink()
    plots = res / "plots"
    for path in plots.glob("*.png"):
        path.unlink()
    analyze.main(["--results", str(res), "--plots-only"])
    names = {p.name for p in plots.glob("*.png")}
    assert {"lr_sweep.png", "depth_profile.png", "matrix_types.png", "overview.png"} <= names
    assert (res / "summary" / "summary.csv").read_bytes() == before  # tables are untouched


def test_datasets_do_not_mix(fake, tmp_path, monkeypatch):
    """Each dataset gets its own results directory, and a directory keeps its dataset."""
    monkeypatch.chdir(tmp_path)
    run_all.main(["--dataset", "addition", "--smoke", "--phase", "sweep"])
    res = tmp_path / "results_addition_smoke"
    assert (res / "dataset.txt").read_text().strip() == "addition"
    assert (res / "lr_choice.json").exists()
    with pytest.raises(SystemExit) as exc:
        run_all.main(["--results", str(res), "--phase", "sweep"])  # gsm8k by default
    assert "holds addition runs" in str(exc.value)

    # A results directory from before the option existed holds GSM8K runs.
    old = tmp_path / "old"
    (old / "runs" / "x").mkdir(parents=True)
    (old / "runs" / "x" / "metrics.json").write_text("{}")
    with pytest.raises(SystemExit):
        run_all.main(["--results", str(old), "--dataset", "addition", "--phase", "sweep"])


def test_best_lr_at_the_end_of_the_grid_is_flagged(fake, tmp_path, monkeypatch):
    """A best learning rate that cannot be extended any further must not pass silently."""
    monkeypatch.setattr(run_all, "LR_GRID", [3e-5, 1e-4, 3e-4, 1e-3])
    res = tmp_path / "res"
    run_all.main(["--results", str(res), "--phase", "sweep"])
    choice = json.loads((res / "lr_choice.json").read_text())
    assert choice["full"] == 3e-5  # the fake optimum, now the lowest value of the grid
    assert choice["at_grid_edge"] == ["full"]


def test_prompt_phase_scores_and_summarizes(fake, tmp_path, capsys):
    res = tmp_path / "res"
    with pytest.raises(SystemExit, match="run the sweep phase first"):
        run_all.main(["--results", str(res), "--phase", "prompt"])
    run_all.main(["--results", str(res), "--slots-per-gpu", "4"])
    assert not (res / "promptcheck").exists()  # not part of the default phases
    tables = {p.name: p.read_bytes() for p in (res / "summary").iterdir()}
    capsys.readouterr()

    run_all.main(["--results", str(res), "--phase", "prompt", "--slots-per-gpu", "4"])
    log = capsys.readouterr().out
    assert "prompt check done, 21 model and prompt pairs scored" in log
    assert "failed runs: none" in log
    assert len(list((res / "promptcheck").glob("*.json"))) == 21  # 8 processes, no pair twice
    check = pd.read_csv(res / "summary" / "prompt_check.csv")
    assert len(check) == 21 and set(check["prompt"]) == set(fake_prompts())
    lora = check[check["model"] == "lora_all_r8"]
    assert (lora["diff_vs_base"] > 0).all()  # the stand-in makes the fine-tuned models better
    assert (check[check["model"] == "base"]["diff_vs_base"].isna()).all()
    cot = check[check["prompt"] == "cot8"]
    assert (cot["strict_acc"] == 0).all() and (cot["answer_acc"] > 0).all()
    assert (check["last_number_acc"] == 0).all()  # the stand-in writes text after each answer
    # The study's own tables are not touched by the check.
    for name, content in tables.items():
        assert (res / "summary" / name).read_bytes() == content, name


def fake_prompts() -> tuple[str, ...]:
    from lora_layers.promptcheck import PROMPTS

    return PROMPTS


def test_prompt_phase_on_the_addition_study(fake, tmp_path):
    res = tmp_path / "res_add"
    run_all.main(["--results", str(res), "--dataset", "addition", "--slots-per-gpu", "4"])
    run_all.main(["--results", str(res), "--dataset", "addition", "--phase", "prompt"])
    check = pd.read_csv(res / "summary" / "prompt_check.csv")
    assert len(check) == 15 and not check["prompt"].str.startswith("cot").any()
    metas = [json.loads(p.read_text()) for p in (res / "promptcheck").glob("*.json")]
    assert {m["dataset"] for m in metas} == {"addition"}
    # Without exemplars the stand-in writes a comment with other numbers after its answer,
    # as the base model does; only the first line may count.
    zero = check[check["prompt"] == "zero_shot"].set_index("model")
    assert zero.loc["lora_all_r8", "answer_acc"] > zero.loc["base", "answer_acc"] > 0
    assert (zero["last_number_acc"] == 0).all()
    # The check of one dataset is not continued as the other.
    with pytest.raises(SystemExit, match="holds addition runs"):
        run_all.main(["--results", str(res), "--phase", "prompt"])
