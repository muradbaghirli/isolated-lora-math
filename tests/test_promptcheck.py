"""Prompts, model selection and summary table of the prompt check (no model needed)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from lora_layers import promptcheck as C
from lora_layers.data import Example, format_fewshot_prompt, format_prompt
from lora_layers.posteval import Target
from lora_layers.scoring import score


def _examples(n: int, offset: int) -> list[Example]:
    return [
        Example(offset + i, f"What is {i} plus {offset}?", f"#### {i + offset}", str(i + offset))
        for i in range(n)
    ]


def _splits() -> dict[str, list[Example]]:
    train = _examples(60, 0)
    return {"train": train, "test": _examples(5, 1000), "shots": train[10:18]}


def test_exemplar_sets_cover_every_prompt_without_overlap() -> None:
    splits = _splits()
    sets = C.exemplar_sets(splits)
    assert tuple(sets) == C.PROMPTS
    assert sets["zero_shot"] == []
    assert sets["train8"] == splits["shots"] and sets["train4"] == splits["shots"][:4]
    assert [len(sets[k]) for k in ("train8_b", "train8_c", "cot8", "cot4")] == [8, 8, 8, 4]
    drawn = [e.idx for k in ("train8", "train8_b", "train8_c") for e in sets[k]]
    assert len(set(drawn)) == 24  # three different draws of training problems
    assert all(e in splits["train"] for k in ("train8_b", "train8_c") for e in sets[k])
    assert C.exemplar_sets(splits) == sets  # the draws do not depend on the call


def test_prompts_are_the_ones_of_the_study() -> None:
    """zero_shot and train8 must be exactly what lora_layers.train feeds the models."""
    splits = _splits()
    sets = C.exemplar_sets(splits)
    q = splits["test"][0].question
    assert format_fewshot_prompt(q, sets["zero_shot"]) == format_prompt(q)
    study = format_fewshot_prompt(q, splits["shots"])
    assert format_fewshot_prompt(q, sets["train8"]) == study
    assert format_fewshot_prompt(q, sets["train4"]).count("Question:") == 5
    cot = format_fewshot_prompt(q, sets["cot8"])
    assert cot.count("Question:") == 9 and cot.endswith(format_prompt(q))
    assert "The answer is 6.\n\nQuestion: If there are 3 cars" in cot


def test_cot_exemplars_state_their_answers() -> None:
    assert len(C.COT_EXEMPLARS) == 8
    for question, reasoning, gold in C.COT_EXEMPLARS:
        assert question.endswith("?")
        assert reasoning.endswith(f"The answer is {gold}.")
        scored = score(reasoning, gold)  # the scoring used for the model outputs
        assert scored["lenient_correct"] and scored["strict_pred"] is None


def _target(name: str, kind: str, config: str, lr: float | None, seed: int = 0) -> Target:
    metrics = {"run_id": name, "config": config, "lr": lr, "seed": seed}
    metrics |= {"strict_acc": 0.5, "lenient_acc": 0.5}
    run_args = {"max_eval_examples": "None", "max_new_tokens": "256", "gen_batch_size": "64"}
    return Target(name, kind, Path(name), metrics, run_args)


def test_pick_models_takes_the_tuned_runs_of_seed_zero(tmp_path: Path, monkeypatch) -> None:
    targets = [
        _target("base", "base", "base_8shot", None),
        _target("depth_b2__lr0.0001__s0", "lora", "depth_b2", 1e-4),
        _target("lora_all_r8__lr0.0001__s0", "lora", "lora_all_r8", 1e-4),
        _target("lora_all_r8__lr0.0001__s1", "lora", "lora_all_r8", 1e-4, seed=1),
        _target("lora_all_r8__lr0.0003__s0", "lora", "lora_all_r8", 3e-4),  # a sweep run
        _target("full_ft__lr3e-06__s0", "full", "full_ft", 3e-6),
    ]
    monkeypatch.setattr(C, "find_targets", lambda _results: targets)
    with pytest.raises(RuntimeError, match="needs the finished study"):
        C.pick_models(tmp_path)
    (tmp_path / "lr_choice.json").write_text(json.dumps({"lora": 1e-4, "full": 3e-6}))
    picked = C.pick_models(tmp_path)
    assert [(label, t.name) for label, t in picked] == [
        ("base", "base"),
        ("lora_all_r8", "lora_all_r8__lr0.0001__s0"),
        ("full_ft", "full_ft__lr3e-06__s0"),
    ]
    # Without the saved full model the check runs on two models; without the adapter it stops.
    monkeypatch.setattr(C, "find_targets", lambda _results: targets[:5])
    assert [label for label, _ in C.pick_models(tmp_path)] == ["base", "lora_all_r8"]
    monkeypatch.setattr(C, "find_targets", lambda _results: targets[:2])
    with pytest.raises(RuntimeError, match="no finished lora_all_r8 run"):
        C.pick_models(tmp_path)


def test_study_reference_only_for_repeated_runs_with_equal_settings() -> None:
    args = argparse.Namespace(
        dataset="gsm8k", max_eval_examples=None, max_new_tokens=256, gen_batch_size=64
    )
    base = _target("base_8shot__lrNA__s0", "base", "base_8shot", None)
    lora = _target("lora_all_r8__lr0.0001__s0", "lora", "lora_all_r8", 1e-4)
    assert C.study_reference("base", base, "train8", args)["study_strict_acc"] == 0.5
    assert C.study_reference("lora_all_r8", lora, "zero_shot", args)["study_run"] == lora.name
    for label, target, prompt in (("base", base, "cot8"), ("lora_all_r8", lora, "train8")):
        assert C.study_reference(label, target, prompt, args)["study_run"] is None
    args.max_new_tokens = 48
    with pytest.raises(RuntimeError, match="max_new_tokens"):
        C.study_reference("base", base, "train8", args)
    assert C.study_reference("base", base, "cot8", args)["study_run"] is None  # nothing repeated
    # A run without a recorded dataset is a GSM8K run and is not repeated as an addition run.
    args.max_new_tokens, args.dataset = 256, "addition"
    with pytest.raises(RuntimeError, match="dataset"):
        C.study_reference("base", base, "train8", args)
    base.run_args["dataset"] = "addition"
    assert C.study_reference("base", base, "train8", args)["study_strict_acc"] == 0.5


def _write_pair(out: Path, model: str, prompt: str, correct: list[int], **meta: object) -> None:
    # A right answer is followed by other numbers, as in the outputs of the base model: only
    # the stated answer scores it as right, the last number never does.
    rows = [
        {
            "idx": i,
            "gold": "7",
            "output": f"The answer is {7 if c else 5}.\n[Question]A school has 2000 students",
            "strict_correct": False,
            "lenient_correct": False,
        }
        for i, c in enumerate(correct)
    ]
    (out / f"{model}__{prompt}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    record = {"model": model, "prompt": prompt, "n_shots": 8, "n_test": len(correct)}
    record |= {"max_new_tokens": 256, "study_strict_acc": None} | meta
    (out / f"{model}__{prompt}.json").write_text(json.dumps(record))


def test_summary_pairs_each_model_with_the_base_model(tmp_path: Path) -> None:
    out = tmp_path / "promptcheck"
    out.mkdir()
    with pytest.raises(RuntimeError, match="no finished prompt check"):
        C.summarize(tmp_path)
    base = [1, 0] * 20  # 50% right
    _write_pair(out, "base", "train8", base, study_strict_acc=0.0)
    _write_pair(out, "lora_all_r8", "train8", [1] * 40)  # right on all 40
    _write_pair(out, "lora_all_r8", "cot8", [0] * 40)  # no base row for this prompt
    table = C.summarize(tmp_path)
    assert list(zip(table["prompt"], table["model"], strict=True)) == [
        ("train8", "base"),
        ("train8", "lora_all_r8"),
        ("cot8", "lora_all_r8"),
    ]
    b, lora, alone = (row for _, row in table.iterrows())
    assert b["answer_acc"] == 0.5 and b["answer_ci_lo"] < 0.5 < b["answer_ci_hi"]
    assert b["last_number_acc"] == 0.0 and b["strict_acc"] == 0.0
    assert b["study_strict_acc"] == 0.0 and b["diff_sig"] == ""
    assert lora["answer_acc"] == 1.0 and lora["diff_vs_base"] == 0.5
    assert 0.3 < lora["diff_ci_lo"] < 0.5 < lora["diff_ci_hi"] < 0.7 and lora["diff_sig"] == "True"
    assert alone["answer_acc"] == 0.0 and alone["diff_vs_base"] != alone["diff_vs_base"]  # NaN

    _write_pair(out, "base", "cot8", [1] * 12)  # a leftover of a smoke test
    with pytest.raises(RuntimeError, match="mixes evaluation settings"):
        C.summarize(tmp_path)


def test_finished_pairs_of_other_settings_are_not_continued(tmp_path: Path) -> None:
    args = argparse.Namespace(dataset="gsm8k", max_eval_examples=None, max_new_tokens=256)
    C.check_finished(tmp_path, args)  # nothing finished yet: fine
    _write_pair(tmp_path, "base", "cot8", [1, 0], smoke=False)
    C.check_finished(tmp_path, args)  # same settings: fine
    for other in (
        argparse.Namespace(dataset="gsm8k", max_eval_examples=32, max_new_tokens=256),
        argparse.Namespace(dataset="gsm8k", max_eval_examples=None, max_new_tokens=48),
        argparse.Namespace(dataset="addition", max_eval_examples=None, max_new_tokens=256),
    ):
        with pytest.raises(RuntimeError, match="made with other settings"):
            C.check_finished(tmp_path, other)


def test_addition_has_no_word_problem_prompts() -> None:
    sets = C.exemplar_sets(_splits(), "addition")
    assert tuple(sets) == ("zero_shot", "train8", "train8_b", "train8_c", "train4")
    assert sets == {k: v for k, v in C.exemplar_sets(_splits()).items() if k in sets}


def test_addition_answer_is_read_from_the_first_line() -> None:
    """Real outputs of the base model without exemplars: it comments on its own answer."""
    out = " 8 + 55 + 192 + 9 = 264\nIs the above answer correct?\n\nAvailable options:\n (1). no"
    assert not C.answer_correct(out, "264")  # the last number of the output is the 1
    assert C.answer_text(out, "addition") == " 8 + 55 + 192 + 9 = 264"
    assert C.answer_correct(C.answer_text(out, "addition"), "264")
    chain = " 932 + 7 + 83 + 883 = 1000 + 83 + 883 = 1083 + 883 = 1966\nIs the above true?"
    assert C.answer_correct(C.answer_text(chain, "addition"), "1966")
    assert C.answer_text("\n #### 6779\n\nmore 5", "addition") == " #### 6779"
    assert C.answer_text("", "addition") == "" and C.answer_text("\n \n", "addition") == ""
    # GSM8K solutions take several lines: the whole output is read.
    steps = " She has 7 eggs.\nShe sells 7 x $2 = $14.\n#### 14"
    assert C.answer_text(steps, "gsm8k") == steps


def test_summary_of_an_addition_check_reads_first_lines(tmp_path: Path) -> None:
    out = tmp_path / "promptcheck"
    out.mkdir()
    rows = [
        {
            "idx": i,
            "gold": "7",
            "output": f" 3 + 4 = {7 if i < 30 else 8}\nIs the above answer correct?\n (1). no",
            "strict_correct": False,
            "lenient_correct": False,
        }
        for i in range(40)
    ]
    (out / "base__zero_shot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"model": "base", "prompt": "zero_shot", "dataset": "addition", "n_shots": 0}
    meta |= {"n_test": 40, "max_new_tokens": 256, "study_strict_acc": None}
    (out / "base__zero_shot.json").write_text(json.dumps(meta))
    table = C.summarize(tmp_path)
    assert table["answer_acc"].tolist() == [0.75] and table["last_number_acc"].tolist() == [0.0]
    meta["dataset"] = "gsm8k"  # the same outputs read as GSM8K: the last number, the 1
    (out / "base__zero_shot.json").write_text(json.dumps(meta))
    assert C.summarize(tmp_path)["answer_acc"].tolist() == [0.0]
