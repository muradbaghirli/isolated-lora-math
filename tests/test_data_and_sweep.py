import pytest

from lora_layers.data import Example, clean_solution, collate_prompts, collate_train
from lora_layers.run_all import pick_lr


def test_clean_solution():
    s = "He has 48/2 = <<48/2=24>>24 left.\n#### 24"
    assert clean_solution(s) == "He has 48/2 = 24 left.\n#### 24"


def test_collate_train_masks_padding():
    b = collate_train([([1, 2, 3], [-100, 2, 3]), ([4], [4])], pad_id=0)
    assert b["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert b["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_collate_prompts_left_pads():
    b = collate_prompts([[1, 2], [3]], pad_id=0)
    assert b["input_ids"].tolist() == [[1, 2], [0, 3]]
    assert b["attention_mask"].tolist() == [[1, 1], [0, 1]]


def test_tokenize_masks_prompt():
    from lora_layers.data import tokenize_example

    class Tok:
        eos_token_id = 99

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [len(w) for w in text.split()]}

    ids, labels = tokenize_example(Example(0, "a bb", "ccc\n#### 1", "1"), Tok())
    n_prompt = len("Question: a bb\nAnswer:".split())
    assert labels[:n_prompt] == [-100] * n_prompt
    assert ids[-1] == 99 and labels[-1] == 99
    assert len(ids) == len(labels)


def test_pick_lr_extends_at_edges():
    assert pick_lr({1e-4: 1.0, 3e-4: 0.9, 1e-3: 1.2}) == (3e-4, None)
    assert pick_lr({1e-4: 0.8, 3e-4: 0.9, 1e-3: float("inf")}) == (1e-4, 3e-5)
    assert pick_lr({1e-4: 1.0, 3e-4: 0.9, 1e-3: 0.8}) == (1e-3, 3e-3)
    assert pick_lr({3e-5: 0.85, 1e-4: 0.9, 3e-4: 0.95, 1e-3: 2.0}) == (3e-5, 1e-5)


def test_addition_dataset_is_correct_and_has_no_duplicates():
    from lora_layers.make_addition import MAX_TERMS, MIN_TERMS, N_TEST, N_TRAIN, make_dataset
    from lora_layers.scoring import gold_answer, score

    data = make_dataset()
    assert (len(data["train"]), len(data["test"])) == (N_TRAIN, N_TEST) == (7473, 1319)
    assert data == make_dataset()  # deterministic
    questions = [r["question"] for split in data.values() for r in split]
    assert len(set(questions)) == len(questions)  # no problem twice, in or across splits
    n_terms = set()
    for split in data.values():
        for r in split:
            terms = [int(t) for t in r["question"][len("What is ") : -1].split(" + ")]
            n_terms.add(len(terms))
            assert all(0 <= t < 10_000 for t in terms)
            assert r["answer"] == f"#### {sum(terms)}"
            assert gold_answer(r["answer"]) == str(sum(terms))
            assert score(" " + r["answer"], gold_answer(r["answer"]))["strict_correct"]
    assert n_terms == set(range(MIN_TERMS, MAX_TERMS + 1))


def test_addition_loads_with_the_sizes_of_gsm8k(tmp_path):
    from lora_layers import make_addition
    from lora_layers.data import load_splits

    make_addition.main(["--data-dir", str(tmp_path)])
    splits = load_splits("addition", tmp_path)
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 6973,
        "val": 500,
        "test": 1319,
        "shots": 8,
    }
    assert splits["test"][0].solution.startswith("#### ")
    with pytest.raises(ValueError):
        load_splits("other", tmp_path)


def test_keep_longest_keeps_original_order():
    from lora_layers.data import keep_longest

    data = [([0] * n, []) for n in (3, 9, 1, 7, 5)]
    assert keep_longest(data, 3) == [1, 3, 4]
    assert keep_longest(data, None) == [0, 1, 2, 3, 4]
    assert keep_longest(data, 99) == [0, 1, 2, 3, 4]


def test_text_chunks_are_equal_and_fully_scored(tmp_path):
    from lora_layers.data import TEXT_FILE, load_text_chunks

    class Tok:
        def __call__(self, text, add_special_tokens=False, verbose=True):
            return {"input_ids": list(range(len(text.split())))}

    (tmp_path / TEXT_FILE).write_text(" ".join(["w"] * 23))
    chunks = load_text_chunks(Tok(), chunk_len=5, data_dir=tmp_path)
    assert [ids for ids, _ in chunks] == [list(range(s, s + 5)) for s in (0, 5, 10, 15)]
    assert all(ids == labels for ids, labels in chunks)  # the short tail of 3 is dropped
    assert len(load_text_chunks(Tok(), chunk_len=5, max_chunks=2, data_dir=tmp_path)) == 2
