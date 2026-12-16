"""Make the synthetic addition dataset: sums of several numbers below 10,000.

Example:
    python -m lora_layers.make_addition

Writes data/addition_{train,test}.jsonl in the format of GSM8K (a question and an answer
whose last line is "#### N"), with the same sizes as GSM8K (7,473 train, 1,319 test), so the
whole pipeline runs on it unchanged. The answer is given directly, without intermediate
steps. Problems mix 2 to 5 terms so that accuracy does not saturate: two-term sums are easy
and five-term sums are hard for a small model. No problem occurs twice, in or across splits.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from lora_layers.data import DATA_DIR

N_TRAIN, N_TEST = 7473, 1319  # the sizes of GSM8K
MIN_TERMS, MAX_TERMS = 2, 5
MAX_DIGITS = 4  # every term is below 10,000
SEED = 20261214


def make_problem(rng: random.Random) -> tuple[int, ...]:
    """Draw the terms of one problem.

    The number of terms and the number of digits of each term are uniform, so short and
    long numbers are equally common.

    Args:
        rng: Random generator.

    Returns:
        The terms.
    """
    terms = []
    for _ in range(rng.randint(MIN_TERMS, MAX_TERMS)):
        digits = rng.randint(1, MAX_DIGITS)
        low = 0 if digits == 1 else 10 ** (digits - 1)
        terms.append(rng.randint(low, 10**digits - 1))
    return tuple(terms)


def to_row(terms: tuple[int, ...]) -> dict[str, str]:
    """Format a problem like a GSM8K row.

    Args:
        terms: The numbers to add.

    Returns:
        Dict with "question" and "answer".
    """
    return {
        "question": f"What is {' + '.join(map(str, terms))}?",
        "answer": f"#### {sum(terms)}",
    }


def make_dataset(seed: int = SEED) -> dict[str, list[dict[str, str]]]:
    """Generate both splits without duplicate problems.

    Args:
        seed: Generator seed.

    Returns:
        Dict with "train" and "test" rows.
    """
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    problems: list[tuple[int, ...]] = []
    while len(problems) < N_TRAIN + N_TEST:
        terms = make_problem(rng)
        if terms not in seen:
            seen.add(terms)
            problems.append(terms)
    rows = [to_row(t) for t in problems]
    return {"train": rows[:N_TRAIN], "test": rows[N_TRAIN:]}


def main(argv: list[str] | None = None) -> None:
    """Write data/addition_{train,test}.jsonl.

    Args:
        argv: Arguments, None for sys.argv.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args(argv)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in make_dataset().items():
        path = args.data_dir / f"addition_{split}.jsonl"
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
