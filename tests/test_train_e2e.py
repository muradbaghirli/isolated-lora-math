"""End-to-end tests of the real training script on a tiny random Qwen2 model.

Everything in lora_layers.train runs for real (PEFT adapters, bf16-autocast training over
several optimizer steps, merging, loss evaluation, batched generation, scoring, metrics); only
the 0.5B checkpoint is replaced by a 24-layer model with hidden size 32, and GSM8K by a few
synthetic problems, so each run takes seconds on a CPU. Needs the Qwen tokenizer that
setup.sh caches in .hf/; skipped otherwise.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from lora_layers import posteval as P
from lora_layers import promptcheck as C
from lora_layers import train as T
from lora_layers.configs import MODEL_ID, NUM_LAYERS, get_config
from lora_layers.data import Example

ROOT = Path(__file__).resolve().parents[1]
TINY_SHAPES = {
    "q_proj": 32 + 32,
    "k_proj": 32 + 16,
    "v_proj": 32 + 16,
    "o_proj": 32 + 32,
    "gate_proj": 32 + 64,
    "up_proj": 32 + 64,
    "down_proj": 64 + 32,
}


@pytest.fixture(scope="module")
def tok():
    hub = ROOT / ".hf" / "hub"
    if not hub.exists():
        pytest.skip("Qwen tokenizer not cached (run setup.sh first)")
    try:
        return AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=hub, local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not cached (run setup.sh first)")


def _examples(n: int, offset: int) -> list[Example]:
    out = []
    for i in range(n):
        a, b = i + offset, 2 * i + 1
        out.append(
            Example(i, f"What is {a} plus {b}?", f"{a} + {b} = {a + b}\n#### {a + b}", str(a + b))
        )
    return out


@pytest.fixture
def tiny(tok, monkeypatch, tmp_path):
    """Patch the model, tokenizer, data and device of lora_layers.train; return the out dir."""

    real_from_pretrained = T.AutoModelForCausalLM.from_pretrained

    def from_pretrained(*args, dtype=torch.float32, **kwargs):
        if args and Path(str(args[0])).is_dir():  # a model saved by a run: load it for real
            return real_from_pretrained(*args, dtype=dtype, **kwargs)
        cfg = Qwen2Config(
            vocab_size=151936,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=NUM_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        torch.manual_seed(1234)
        return Qwen2ForCausalLM(cfg).to(dtype)

    def tiny_param_count(target_modules, rank, layers):
        n_layers = NUM_LAYERS if layers is None else len(layers)
        return rank * sum(TINY_SHAPES[m] for m in target_modules) * n_layers

    splits = {
        "train": _examples(70, 0),  # 70 examples -> optimizer steps of 32, 32 and 6
        "val": _examples(10, 100),
        "test": _examples(6, 200),
        "shots": _examples(8, 300),
    }
    monkeypatch.setattr(T.AutoModelForCausalLM, "from_pretrained", from_pretrained)
    monkeypatch.setattr(T.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr(T, "load_splits", lambda *_a: {k: list(v) for k, v in splits.items()})
    monkeypatch.setattr(T, "lora_param_count", tiny_param_count)
    monkeypatch.setattr(T, "pick_device", lambda name="auto": torch.device("cpu"))
    # The post-evaluation reads the same data, plus a small general text.
    (tmp_path / "text").mkdir()
    words = " ".join(f"Item {i} costs {3 * i} dollars." for i in range(60))
    (tmp_path / "text" / P.load_text_chunks.__globals__["TEXT_FILE"]).write_text(words)
    real_chunks = P.load_text_chunks
    monkeypatch.setattr(P, "load_splits", lambda *_a: {k: list(v) for k, v in splits.items()})
    monkeypatch.setattr(P, "pick_device", lambda name="auto": torch.device("cpu"))
    monkeypatch.setattr(
        P, "load_text_chunks", lambda t, n, m: real_chunks(t, n, m, data_dir=tmp_path / "text")
    )
    # The prompt check reads the same data.
    monkeypatch.setattr(C, "load_splits", lambda *_a: {k: list(v) for k, v in splits.items()})
    monkeypatch.setattr(C, "pick_device", lambda name="auto": torch.device("cpu"))
    return tmp_path / "runs"


def _run(out: Path, *argv: str) -> tuple[dict, Path]:
    """Run the training script once; return its metrics and its (new) run directory."""
    before = set(out.iterdir()) if out.exists() else set()
    T.main([*argv, "--out", str(out), "--max-new-tokens", "6", "--eval-every", "1"])
    (run_dir,) = set(out.iterdir()) - before
    return json.loads((run_dir / "metrics.json").read_text()), run_dir


def _check_outputs(m: dict, run_dir: Path, steps: int) -> None:
    assert m["diverged"] is False
    assert m["steps"] == steps
    assert m["n_test"] == 6
    for key in ("val_loss", "test_loss", "train_loss_ema", "val_loss_bf16_autocast"):
        assert math.isfinite(m[key]), key
    assert 0.0 <= m["strict_acc"] <= m["lenient_acc"] <= 1.0
    log = [json.loads(line) for line in (run_dir / "train_log.jsonl").open()]
    assert [r["step"] for r in log] == list(range(1, steps + 1))
    assert [r["tokens"] > 0 for r in log] == [True] * steps
    # warmup: lr rises linearly over the first 10 steps
    assert log[0]["lr"] == pytest.approx(float(m["lr"]) * 0.1)
    assert log[1]["lr"] == pytest.approx(float(m["lr"]) * 0.2)
    preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").open()]
    assert [p["idx"] for p in preds] == list(range(6))
    assert all({"gold", "output", "strict_correct", "lenient_correct"} <= set(p) for p in preds)


def test_lora_block_run(tiny):
    m, run_dir = _run(tiny, "--config", "depth_b2", "--lr", "1e-2", "--seed", "0")
    _check_outputs(m, run_dir, steps=3)
    assert run_dir.name == "depth_b2__lr0.01__s0"
    assert m["trainable_params"] == 8 * sum(TINY_SHAPES.values()) * 4
    assert (run_dir / "adapter" / "adapter_config.json").exists()
    # Training changed the model, and merging the adapter did not change its loss.
    log = [json.loads(line) for line in (run_dir / "train_log.jsonl").open()]
    assert log[-1]["val_loss_autocast"] != log[0]["val_loss_autocast"]
    assert m["merge_check_diff"] < 1e-3
    assert m["val_loss"] == pytest.approx(m["val_loss_before_merge"], abs=1e-3)
    # bf16 autocast (training) and fp32 (evaluation) agree on the same weights
    assert m["val_loss"] == pytest.approx(m["val_loss_bf16_autocast"], abs=0.05)


def test_full_finetuning_run(tiny):
    m, run_dir = _run(tiny, "--config", "full_ft", "--lr", "1e-3", "--seed", "1")
    _check_outputs(m, run_dir, steps=3)
    assert m["trainable_params"] > 4_000_000  # every parameter, embeddings included
    assert not (run_dir / "adapter").exists()
    assert m["merge_check_diff"] is None  # nothing to merge
    assert m["val_loss"] == pytest.approx(m["val_loss_bf16_autocast"], abs=0.05)


def test_allocation_run_uses_given_blocks(tiny):
    m, run_dir = _run(
        tiny, "--config", "alloc_best_r6", "--lr", "1e-2", "--blocks", "4,1", "--no-save-adapter"
    )
    _check_outputs(m, run_dir, steps=3)
    assert run_dir.name == "alloc_best_r6__blk1-4__lr0.01__s0"
    assert m["blocks"] == "1,4"
    assert m["trainable_params"] == 6 * sum(TINY_SHAPES.values()) * 8
    assert not (run_dir / "adapter").exists()


def test_single_matrix_run(tiny):
    m, run_dir = _run(tiny, "--config", "mat_v_r45", "--lr", "1e-2", "--no-save-adapter")
    _check_outputs(m, run_dir, steps=3)
    assert m["trainable_params"] == 45 * TINY_SHAPES["v_proj"] * NUM_LAYERS


def test_fewshot_baseline(tiny):
    m, run_dir = _run(tiny, "--config", "base_8shot")
    assert run_dir.name == "base_8shot__lrNA__s0"
    assert m["lr"] is None and m["trainable_params"] == 0 and m["diverged"] is False
    assert math.isfinite(m["val_loss"]) and math.isfinite(m["test_loss"])
    assert not (run_dir / "train_log.jsonl").exists()
    assert len((run_dir / "predictions.jsonl").read_text().splitlines()) == 6


def test_divergence_is_recorded_not_raised(tiny, monkeypatch):
    real = T.target_loss_sum
    calls = {"n": 0}

    def flaky(model, batch):
        loss, n = real(model, batch)
        calls["n"] += 1
        return (loss * float("nan"), n) if calls["n"] == 6 else (loss, n)

    monkeypatch.setattr(T, "target_loss_sum", flaky)
    m, run_dir = _run(tiny, "--config", "depth_b0", "--lr", "1e-2")
    assert m["diverged"] is True and m["val_loss"] is None
    assert not (run_dir / "predictions.jsonl").exists()


def test_non_finite_final_model_counts_as_diverged(tiny, monkeypatch):
    real = T.eval_loss

    def nan_when_merged(model, data, pad_id, device, batch_size, use_autocast):
        v = real(model, data, pad_id, device, batch_size, use_autocast)
        return float("nan") if not use_autocast else v  # fp32 passes = after training

    monkeypatch.setattr(T, "eval_loss", nan_when_merged)
    m, run_dir = _run(tiny, "--config", "full_ft", "--lr", "1e-3")
    assert m["diverged"] is True and m["val_loss"] is None
    assert not (run_dir / "predictions.jsonl").exists()


def test_wrong_merge_is_a_hard_error(tiny, monkeypatch):
    monkeypatch.setattr(T, "MERGE_TOL", -1.0)  # any difference counts as a failed merge
    with pytest.raises(RuntimeError, match="merging changed"):
        T.main(
            ["--config", "depth_b4", "--lr", "1e-2", "--out", str(tiny), "--max-new-tokens", "4"]
        )
    assert not list(tiny.glob("*/metrics.json"))  # a failed run must not look finished


def test_finished_run_is_skipped(tiny, monkeypatch):
    m, run_dir = _run(tiny, "--config", "depth_b5", "--lr", "1e-2", "--no-save-adapter")
    before = (run_dir / "metrics.json").stat().st_mtime_ns

    def boom(*_a, **_k):
        raise AssertionError("a finished run must not be trained again")

    monkeypatch.setattr(T, "build_model", boom)
    T.main(["--config", "depth_b5", "--lr", "1e-2", "--out", str(tiny)])
    assert (run_dir / "metrics.json").stat().st_mtime_ns == before


def test_placement_check_rejects_wrong_layers(tiny):
    model = T.build_model(get_config("depth_b2"), torch.device("cpu"))
    T.check_adapter_placement(model, get_config("depth_b2"))
    with pytest.raises(RuntimeError, match="placement"):
        T.check_adapter_placement(model, get_config("depth_b3"))
    with pytest.raises(RuntimeError, match="placement"):
        T.check_adapter_placement(model, get_config("mat_q_r26"))


def test_seed_changes_data_order_and_init(tiny):
    m0, d0 = _run(tiny, "--config", "depth_b1", "--lr", "1e-2", "--seed", "0", "--no-save-adapter")
    m1, d1 = _run(tiny, "--config", "depth_b1", "--lr", "1e-2", "--seed", "1", "--no-save-adapter")
    l0 = [json.loads(line)["loss"] for line in (d0 / "train_log.jsonl").open()]
    l1 = [json.loads(line)["loss"] for line in (d1 / "train_log.jsonl").open()]
    assert l0 != l1


def test_analysis_reads_real_training_outputs(tiny):
    from lora_layers import analyze

    lr = ["--lr", "1e-2", "--no-save-adapter"]
    _run(tiny, "--config", "base_8shot")
    _run(tiny, "--config", "full_ft", "--lr", "1e-3")
    for seed in ("0", "1"):
        _run(tiny, "--config", "lora_all_r8", "--seed", seed, *lr)
        _run(tiny, "--config", "depth_b2", "--seed", seed, *lr)
        _run(tiny, "--config", "alloc_best_r6", "--blocks", "2,3", "--seed", seed, *lr)
    _run(tiny, "--config", "mat_gate_r8", *lr)
    _run(tiny, "--config", "lora_all_r8", "--lr", "1e-3", "--no-save-adapter")  # other sweep lr
    res = tiny.parent
    (res / "lr_choice.json").write_text(json.dumps({"lora": 1e-2, "full": 1e-3}))
    (res / "alloc_blocks.json").write_text(json.dumps({"blocks": [2, 3]}))
    analyze.main(["--results", str(res)])

    import pandas as pd

    summary = pd.read_csv(res / "summary" / "summary.csv").set_index("config")
    assert set(summary.index) == {
        "base_8shot",
        "full_ft",
        "lora_all_r8",
        "depth_b2",
        "alloc_best_r6",
        "mat_gate_r8",
    }
    assert summary.loc["lora_all_r8", "n_seeds"] == 2  # the lr 1e-3 sweep run is not counted
    assert summary.loc["alloc_best_r6", "blocks"] == "2,3"
    assert summary.loc["depth_b2", "merge_check_max_diff"] < 0.02
    assert len(pd.read_csv(res / "summary" / "lr_sweep.csv")) == 3
    assert not pd.read_csv(res / "summary" / "comparisons.csv").empty
    assert (res / "plots" / "overview.png").exists()
    assert (res / "plots" / "training_curves" / "b_depth.png").exists()


POST = ["--text-chunk-len", "16", "--text-batch-size", "3"]


def test_per_example_loss_matches_the_model_loss(tiny, tok):
    """Per-example sums equal the model's own loss on each example alone (no padding)."""
    model = T.AutoModelForCausalLM.from_pretrained("tiny").eval()
    data = [T.tokenize_example(e, tok) for e in _examples(5, 40)]
    sums, counts = P.example_losses(model, data, tok.pad_token_id, torch.device("cpu"), 3)
    for (ids, labels), loss_sum, n in zip(data, sums, counts, strict=True):
        with torch.no_grad():
            ref = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
        assert n == sum(x != -100 for x in labels)
        assert loss_sum / n == pytest.approx(ref.item(), rel=1e-5)


def test_posteval_reproduces_the_evaluated_models(tiny):
    res = tiny.parent
    _run(tiny, "--config", "base_8shot")
    m_lora, d_lora = _run(tiny, "--config", "depth_b2", "--lr", "1e-2")
    m_full, d_full = _run(
        res / "posteval" / "runs", "--config", "full_ft", "--lr", "1e-3", "--save-model"
    )
    _run(tiny, "--config", "mat_gate_r8", "--lr", "1e-2", "--no-save-adapter")  # not a target
    assert (d_lora / "adapter").is_dir() and (d_full / "model").is_dir()

    P.main(["--results", str(res), *POST])
    out = res / "posteval"
    metas = {p.stem: json.loads(p.read_text()) for p in out.glob("*.json")}
    assert set(metas) == {"base", d_lora.name, d_full.name}
    base_run = json.loads((tiny / "base_8shot__lrNA__s0" / "metrics.json").read_text())
    for name, ref in (("base", base_run), (d_lora.name, m_lora), (d_full.name, m_full)):
        assert metas[name]["val_loss"] == pytest.approx(ref["val_loss"], abs=1e-4), name
        assert metas[name]["test_loss"] == pytest.approx(ref["test_loss"], abs=1e-4), name
        assert metas[name]["val_check_diff"] < 1e-4 and metas[name]["test_check_diff"] < 1e-4
        with np.load(out / f"{name}.npz") as a:
            assert a["val_loss_sum"].shape == a["val_tokens"].shape == (10,)
            assert a["test_loss_sum"].shape == (6,)
            assert a["text_loss_sum"].shape == (metas[name]["n_text_chunks"],)
            assert (a["text_tokens"] == 15).all()  # every token of a chunk but its first
            assert a["val_loss_sum"].sum() / a["val_tokens"].sum() == pytest.approx(
                metas[name]["val_loss"]
            )
    assert metas["base"]["kind"] == "base" and metas[d_full.name]["kind"] == "full"
    assert metas[d_lora.name]["config"] == "depth_b2"
    # Training changed the loss on general text; that difference is the forgetting measure.
    assert metas[d_lora.name]["text_loss"] != metas["base"]["text_loss"]
    assert metas[d_full.name]["text_loss"] != metas["base"]["text_loss"]

    # Running again does nothing; two shards together cover every target exactly once.
    stamp = {p.name: p.stat().st_mtime_ns for p in out.glob("*.json")}
    P.main(["--results", str(res), *POST])
    assert stamp == {p.name: p.stat().st_mtime_ns for p in out.glob("*.json")}
    for p in list(out.glob("*.json")) + list(out.glob("*.npz")):
        p.unlink()
    P.main(["--results", str(res), "--shard", "0/2", *POST])
    P.main(["--results", str(res), "--shard", "1/2", *POST])
    assert {p.stem for p in out.glob("*.json")} == set(metas)


def test_posteval_stops_when_weights_do_not_match_the_run(tiny):
    res = tiny.parent
    m, run_dir = _run(tiny, "--config", "depth_b2", "--lr", "1e-2")
    m["val_loss"] += 0.1  # as if the saved adapter were not the evaluated model
    (run_dir / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="differs from the run"):
        P.main(["--results", str(res), *POST])
    assert not (res / "posteval" / f"{run_dir.name}.json").exists()


def test_posteval_stops_on_another_evaluation_subset(tiny):
    res = tiny.parent
    _run(tiny, "--config", "depth_b2", "--lr", "1e-2", "--max-eval-examples", "4")
    with pytest.raises(RuntimeError, match="max_eval_examples"):
        P.main(["--results", str(res), *POST])
    P.main(["--results", str(res), "--max-eval-examples", "4", *POST])  # same subset: fine
    meta = json.loads((res / "posteval" / "depth_b2__lr0.01__s0.json").read_text())
    assert meta["n_val"] == meta["n_test"] == 4 and meta["smoke"] is True


def test_analysis_includes_the_real_post_evaluation(tiny):
    import pandas as pd

    from lora_layers import analyze

    res = tiny.parent
    _run(tiny, "--config", "base_8shot")
    _run(tiny, "--config", "full_ft", "--lr", "1e-3")
    _run(res / "posteval" / "runs", "--config", "full_ft", "--lr", "1e-3", "--save-model")
    for seed in ("0", "1"):
        _run(tiny, "--config", "lora_all_r8", "--seed", seed, "--lr", "1e-2")
    _run(tiny, "--config", "depth_b2", "--lr", "1e-2")
    _run(tiny, "--config", "mat_gate_r8", "--lr", "1e-2", "--no-save-adapter")
    (res / "lr_choice.json").write_text(json.dumps({"lora": 1e-2, "full": 1e-3}))
    P.main(["--results", str(res), *POST])
    analyze.main(["--results", str(res)])

    post = pd.read_csv(res / "summary" / "post_summary.csv").set_index("config")
    # mat_gate_r8 has no saved adapter, so it has a summary row but no post-evaluation.
    assert list(post.index) == ["base (no training)", "full_ft", "lora_all_r8", "depth_b2"]
    assert post.loc["lora_all_r8", "n_seeds"] == 2
    assert post.loc["full_ft", "source"] == "rerun with saved model"
    summary = pd.read_csv(res / "summary" / "summary.csv").set_index("config")
    for name in ("lora_all_r8", "depth_b2"):  # same models as the main table
        assert post.loc[name, "test_loss"] == pytest.approx(
            summary.loc[name, "test_loss"], abs=1e-4
        )
        assert post.loc[name, "test_loss_ci_lo"] <= post.loc[name, "test_loss"]
        assert math.isfinite(post.loc[name, "forgetting"])
    assert post.loc["base (no training)", "forgetting"] == 0
    pcomp = pd.read_csv(res / "summary" / "post_comparisons.csv").set_index("comparison")
    d = pcomp.loc["depth_b2 vs all-layer LoRA r8"]
    assert d["test_loss_diff"] == pytest.approx(
        post.loc["depth_b2", "test_loss"] - post.loc["lora_all_r8", "test_loss"]
    )
    assert d["forgetting_diff"] == pytest.approx(
        post.loc["depth_b2", "forgetting"] - post.loc["lora_all_r8", "forgetting"]
    )
    assert (res / "plots" / "forgetting.png").exists()
    assert (res / "plots" / "test_loss.png").exists()


def test_prompt_check_scores_every_model_under_every_prompt(tiny):
    import pandas as pd

    res = tiny.parent
    m_base, d_base = _run(tiny, "--config", "base_8shot")
    m_lora, d_lora = _run(tiny, "--config", "lora_all_r8", "--lr", "1e-2")
    _run(tiny, "--config", "lora_all_r8", "--lr", "1e-3")  # a sweep run: not the tuned one
    _run(tiny, "--config", "lora_all_r8", "--lr", "1e-2", "--seed", "1")  # not seed 0
    m_full, d_full = _run(
        res / "posteval" / "runs", "--config", "full_ft", "--lr", "1e-3", "--save-model"
    )
    (res / "lr_choice.json").write_text(json.dumps({"lora": 1e-2, "full": 1e-3}))

    # The runs above generated 6 new tokens; the check must use the same to repeat them.
    with pytest.raises(RuntimeError, match="max_new_tokens"):
        C.main(["--results", str(res)])
    assert not list((res / "promptcheck").iterdir())  # refused before anything was written
    check = ["--results", str(res), "--max-new-tokens", "6"]
    C.main([*check, "--shard", "0/2"])
    C.main([*check, "--shard", "1/2"])
    out = res / "promptcheck"
    metas = {}
    for path in out.glob("*.json"):
        meta = json.loads(path.read_text())
        metas[(meta["model"], meta["prompt"])] = meta
    assert set(metas) == {(m, prompt) for m in C.MODELS for prompt in C.PROMPTS}
    assert {m["run"] for m in metas.values()} == {"base", d_lora.name, d_full.name}
    for meta in metas.values():
        assert meta["n_test"] == 6 and meta["max_new_tokens"] == 6
        assert meta["n_shots"] == {"z": 0, "t": 8, "c": 8}[meta["prompt"][0]] or (
            meta["prompt"].endswith("4") and meta["n_shots"] == 4
        )
        rows = (out / f"{meta['model']}__{meta['prompt']}.jsonl").read_text().splitlines()
        assert len(rows) == 6 and {"idx", "gold", "output", "lenient_correct"} <= set(
            json.loads(rows[0])
        )
    # The pairs that repeat a run of the study give that run's predictions again.
    for key, ref, run_dir in (
        (("base", "train8"), m_base, d_base),
        (("lora_all_r8", "zero_shot"), m_lora, d_lora),
        (("full_ft", "zero_shot"), m_full, d_full),
    ):
        assert metas[key]["study_run"] == run_dir.name
        assert metas[key]["strict_acc"] == ref["strict_acc"] == metas[key]["study_strict_acc"]
        assert metas[key]["lenient_acc"] == ref["lenient_acc"]
        again = (out / f"{key[0]}__{key[1]}.jsonl").read_text()
        assert again == (run_dir / "predictions.jsonl").read_text()
    assert metas[("base", "cot8")]["study_run"] is None

    C.main([*check, "--summarize"])
    table = pd.read_csv(res / "summary" / "prompt_check.csv")
    assert len(table) == 21 and list(table["prompt"][:3]) == ["zero_shot"] * 3
    assert list(table["model"][:3]) == list(C.MODELS)
    assert table["diff_vs_base"].notna().sum() == 14  # both fine-tuned models, every prompt
    assert (res / "summary" / "prompt_check.md").read_text().startswith("| prompt")

    # Running again does nothing.
    stamp = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    C.main(check)
    assert stamp == {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    # Another test subset than the study's is refused as well.
    with pytest.raises(RuntimeError, match="max_eval_examples"):
        C.main([*check, "--max-eval-examples", "4"])


def test_prompt_check_stops_when_it_does_not_repeat_the_study(tiny):
    res = tiny.parent
    m_base, d_base = _run(tiny, "--config", "base_8shot")
    _run(tiny, "--config", "lora_all_r8", "--lr", "1e-2")
    (res / "lr_choice.json").write_text(json.dumps({"lora": 1e-2, "full": 1e-3}))
    m_base["strict_acc"] = m_base["lenient_acc"] = 1.0  # as if the study had used another prompt
    (d_base / "metrics.json").write_text(json.dumps(m_base))
    with pytest.raises(RuntimeError, match="does not repeat the study"):
        C.main(["--results", str(res), "--max-new-tokens", "6"])
    assert not (res / "promptcheck" / "base__train8.json").exists()


def test_prompt_check_on_addition_runs(tiny):
    res = tiny.parent
    add = ("--dataset", "addition")
    m_base, d_base = _run(tiny, "--config", "base_8shot", *add)
    m_lora, d_lora = _run(tiny, "--config", "lora_all_r8", "--lr", "1e-2", *add)
    (res / "lr_choice.json").write_text(json.dumps({"lora": 1e-2, "full": 1e-3}))

    # Runs of the addition study are not repeated as GSM8K runs.
    with pytest.raises(RuntimeError, match="dataset"):
        C.main(["--results", str(res), "--max-new-tokens", "6"])
    C.main(["--results", str(res), "--max-new-tokens", "6", *add])
    out = res / "promptcheck"
    metas = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert len(metas) == 2 * 5  # no saved full model here; five prompts, none of them cot
    assert {m["dataset"] for m in metas} == {"addition"}
    assert {m["prompt"] for m in metas} == set(C.PROMPTS_OF["addition"])
    by = {(m["model"], m["prompt"]): m for m in metas}
    assert by[("base", "train8")]["study_run"] == d_base.name
    assert by[("base", "train8")]["strict_acc"] == m_base["strict_acc"]
    assert by[("lora_all_r8", "zero_shot")]["strict_acc"] == m_lora["strict_acc"]
    C.main(["--results", str(res), "--summarize"])
    table = (res / "summary" / "prompt_check.csv").read_text().splitlines()
    assert len(table) == 1 + 10
