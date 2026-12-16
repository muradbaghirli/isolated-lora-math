"""Dataset loading, cleaning, splitting, prompt formatting and batching.

Two datasets share one format (a question and a solution whose last line is "#### N"):
GSM8K, and a synthetic multi-term addition task made by lora_layers.make_addition.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from lora_layers.configs import DATASETS
from lora_layers.scoring import gold_answer

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TEXT_FILE = "wikitext2_test.txt"  # general text for the forgetting measurement
SPLIT_SEED = 1234  # fixed: the validation split never depends on the run seed
N_VAL = 500
N_SHOTS = 8
MAX_LEN = 512
CALC_RE = re.compile(r"<<[^<>]*>>")


@dataclass(frozen=True)
class Example:
    """One problem of either dataset.

    Attributes:
        idx: Index within its split.
        question: Problem text.
        solution: Cleaned step-by-step solution ending with "#### N".
        gold: Normalized numeric answer.
    """

    idx: int
    question: str
    solution: str
    gold: str


def clean_solution(solution: str) -> str:
    """Remove calculator annotations such as <<48/2=24>>.

    Args:
        solution: Raw GSM8K solution.

    Returns:
        Solution without annotations.
    """
    return CALC_RE.sub("", solution).strip()


def format_prompt(question: str) -> str:
    """Return the prompt the model sees; the solution follows after a space.

    Args:
        question: Problem text.

    Returns:
        Prompt string ending in "Answer:".
    """
    return f"Question: {question.strip()}\nAnswer:"


def format_fewshot_prompt(question: str, shots: list[Example]) -> str:
    """Return an 8-shot prompt built from training exemplars.

    Args:
        question: Test problem.
        shots: Exemplars with cleaned solutions.

    Returns:
        Few-shot prompt string.
    """
    blocks = [f"{format_prompt(s.question)} {s.solution}" for s in shots]
    blocks.append(format_prompt(question))
    return "\n\n".join(blocks)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing: run `uv run python -m lora_layers.prefetch` first"
        )
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _to_examples(rows: list[dict]) -> list[Example]:
    out = []
    for i, r in enumerate(rows):
        sol = clean_solution(r["answer"])
        out.append(Example(i, r["question"], sol, gold_answer(sol)))
    return out


def load_splits(dataset: str = "gsm8k", data_dir: Path = DATA_DIR) -> dict[str, list[Example]]:
    """Load a dataset and split 500 training problems off for validation.

    Args:
        dataset: "gsm8k" or "addition".
        data_dir: Directory with <dataset>_train.jsonl and <dataset>_test.jsonl.

    Returns:
        Dict with "train" (6,973), "val" (500), "test" (1,319) and "shots" (8, from train);
        both datasets have the same sizes.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {DATASETS}")
    train_all = _to_examples(_read_jsonl(data_dir / f"{dataset}_train.jsonl"))
    test = _to_examples(_read_jsonl(data_dir / f"{dataset}_test.jsonl"))
    perm = list(range(len(train_all)))
    random.Random(SPLIT_SEED).shuffle(perm)
    val = [train_all[i] for i in sorted(perm[:N_VAL])]
    train = [train_all[i] for i in sorted(perm[N_VAL:])]
    shots_idx = random.Random(SPLIT_SEED + 1).sample(range(len(train)), N_SHOTS)
    shots = [train[i] for i in shots_idx]
    return {"train": train, "val": val, "test": test, "shots": shots}


def keep_longest(tokenized: list[tuple[list[int], list[int]]], n: int | None) -> list[int]:
    """Indices of the n longest examples, in their original order (all of them if n is None).

    Smoke tests evaluate on the longest examples because they are the worst case for memory.

    Args:
        tokenized: Tokenized (input_ids, labels).
        n: Number of examples to keep, or None or 0 for all.

    Returns:
        Sorted indices into `tokenized`.
    """
    if not n:
        return list(range(len(tokenized)))
    return sorted(sorted(range(len(tokenized)), key=lambda i: -len(tokenized[i][0]))[:n])


def load_text_chunks(
    tok: PreTrainedTokenizerBase,
    chunk_len: int = MAX_LEN,
    max_chunks: int | None = None,
    data_dir: Path = DATA_DIR,
) -> list[tuple[list[int], list[int]]]:
    """General text cut into equal chunks, every token of which is scored.

    The text is tokenized as one stream and split into non-overlapping chunks of
    `chunk_len` tokens; a shorter last chunk is dropped. The labels equal the input ids,
    so the loss covers every token of a chunk except its first.

    Args:
        tok: Tokenizer.
        chunk_len: Tokens per chunk.
        max_chunks: Keep only the first chunks (smoke tests), or None for all.
        data_dir: Directory holding the text file written by lora_layers.prefetch.

    Returns:
        Tokenized (input_ids, labels) per chunk, in the format of tokenize_example.
    """
    path = data_dir / TEXT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing: run `uv run python -m lora_layers.prefetch` first"
        )
    # verbose=False: no warning that the text exceeds the model length; it is chunked below.
    ids = tok(path.read_text(), add_special_tokens=False, verbose=False)["input_ids"]
    chunks = [ids[s : s + chunk_len] for s in range(0, len(ids) - chunk_len + 1, chunk_len)]
    if max_chunks:
        chunks = chunks[:max_chunks]
    return [(c, list(c)) for c in chunks]


def tokenize_example(
    ex: Example, tok: PreTrainedTokenizerBase, max_len: int = MAX_LEN
) -> tuple[list[int], list[int]]:
    """Tokenize prompt + solution; labels mask the prompt with -100.

    Args:
        ex: Problem.
        tok: Tokenizer.
        max_len: Maximum total length.

    Returns:
        (input_ids, labels), both of length <= max_len.
    """
    p = tok(format_prompt(ex.question), add_special_tokens=False)["input_ids"]
    t = tok(" " + ex.solution, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p + t)[:max_len]
    labels = ([-100] * len(p) + t)[:max_len]
    return ids, labels


def collate_train(batch: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch of (input_ids, labels).

    Args:
        batch: Tokenized examples.
        pad_id: Padding token id.

    Returns:
        Dict with input_ids, attention_mask, labels, each (batch, seq_len).
    """
    n = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), n), pad_id, dtype=torch.long)  # (batch, seq_len)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)  # (batch, seq_len)
    attn = torch.zeros((len(batch), n), dtype=torch.long)  # (batch, seq_len)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(lab)] = torch.tensor(lab)
        attn[i, : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def collate_prompts(prompts: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """Left-pad prompts for batched generation.

    Args:
        prompts: Tokenized prompts.
        pad_id: Padding token id.

    Returns:
        Dict with input_ids and attention_mask, each (batch, seq_len).
    """
    n = max(len(p) for p in prompts)
    input_ids = torch.full((len(prompts), n), pad_id, dtype=torch.long)  # (batch, seq_len)
    attn = torch.zeros((len(prompts), n), dtype=torch.long)  # (batch, seq_len)
    for i, p in enumerate(prompts):
        input_ids[i, n - len(p) :] = torch.tensor(p)
        attn[i, n - len(p) :] = 1
    return {"input_ids": input_ids, "attention_mask": attn}
