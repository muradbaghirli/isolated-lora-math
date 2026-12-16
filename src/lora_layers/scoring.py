"""Answer extraction and strict / lenient GSM8K scoring."""

from __future__ import annotations

import re

# A number with proper thousands separators, or a plain integer/decimal.
_NUM = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?"
NUM_RE = re.compile(_NUM)
STRICT_RE = re.compile(r"####\s*\$?\s*(" + _NUM + r")")
ANSWER_RE = re.compile(r"(?i)the answer is\s*:?\s*\$?\s*(" + _NUM + r")")
STOP_MARKERS = ("\nQuestion:", "Question:")


def normalize_number(s: str) -> str | None:
    """Normalize a numeric string: drop commas, trailing zeros after a decimal point.

    Args:
        s: Raw numeric string, such as "1,234.50".

    Returns:
        Canonical string such as "1234.5", or None if it does not parse.
    """
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        val = float(s)
    except ValueError:
        return None
    if val == int(val):
        return str(int(val))
    return repr(val)


def truncate_generation(text: str) -> str:
    """Cut a generation at the start of a new few-shot question, if any.

    Args:
        text: Raw decoded generation.

    Returns:
        The generation up to the first stop marker.
    """
    cut = len(text)
    for marker in STOP_MARKERS:
        i = text.find(marker)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def extract_strict(text: str) -> str | None:
    """Return the number after the first "####", normalized.

    Args:
        text: Truncated generation.

    Returns:
        Normalized number or None if there is no "#### N".
    """
    m = STRICT_RE.search(text)
    return normalize_number(m.group(1)) if m else None


def extract_lenient(text: str) -> str | None:
    """Return the last number in the text, normalized.

    Args:
        text: Truncated generation.

    Returns:
        Normalized number or None if the text has no number.
    """
    nums = NUM_RE.findall(text)
    return normalize_number(nums[-1]) if nums else None


def extract_answer(text: str) -> str | None:
    """Return the answer a generation states, whatever its format.

    The number after the first "####", else the number after the first "the answer is",
    else the last number. Unlike the last number alone, this stays right when a model
    writes on after its answer: the base model without exemplars ends a solution with
    "The answer is 18." and then starts a question of its own.

    Args:
        text: Truncated generation.

    Returns:
        Normalized number or None if the text has no number.
    """
    strict = extract_strict(text)
    if strict is not None:
        return strict
    m = ANSWER_RE.search(text)
    if m:
        return normalize_number(m.group(1))
    return extract_lenient(text)


def answer_correct(text: str, gold: str) -> bool:
    """Whether the answer a generation states equals the gold answer.

    Args:
        text: Truncated generation.
        gold: Normalized gold answer.

    Returns:
        True if extract_answer finds the gold answer.
    """
    pred = extract_answer(text)
    return pred is not None and _eq(pred, gold)


def gold_answer(solution: str) -> str:
    """Extract the gold answer from a GSM8K solution string.

    Args:
        solution: Solution text ending with "#### N".

    Returns:
        Normalized gold number.
    """
    ans = extract_strict(solution)
    if ans is None:
        raise ValueError(f"no #### answer in solution: {solution[-80:]!r}")
    return ans


def score(text: str, gold: str) -> dict[str, object]:
    """Score one generation in both ways.

    Args:
        text: Raw generation.
        gold: Normalized gold answer.

    Returns:
        Dict with truncated output, both predictions and both correctness flags.
    """
    out = truncate_generation(text)
    strict = extract_strict(out)
    lenient = extract_lenient(out)
    return {
        "output": out,
        "strict_pred": strict,
        "lenient_pred": lenient,
        "strict_correct": strict is not None and _eq(strict, gold),
        "lenient_correct": lenient is not None and _eq(lenient, gold),
    }


def _eq(a: str, b: str) -> bool:
    return abs(float(a) - float(b)) < 1e-6
