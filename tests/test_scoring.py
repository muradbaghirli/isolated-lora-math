from lora_layers.scoring import extract_lenient, extract_strict, gold_answer, score


def test_strict_and_lenient():
    out = "She has 3 + 4 = 7 apples.\n#### 7"
    assert extract_strict(out) == "7"
    assert extract_lenient(out) == "7"


def test_strict_missing_but_lenient_present():
    sc = score("So the answer is 1,200.", "1200")
    assert sc["strict_pred"] is None
    assert not sc["strict_correct"]
    assert sc["lenient_correct"]


def test_commas_dollars_decimals():
    assert extract_strict("#### $1,234") == "1234"
    assert extract_strict("#### 5.50") == "5.5"
    assert extract_strict("#### 5.") == "5"
    assert extract_lenient("costs -3.0 dollars") == "-3"


def test_truncates_next_question():
    sc = score(" 2 + 2 = 4\n#### 4\n\nQuestion: next one 99\nAnswer: #### 99", "4")
    assert sc["strict_correct"] and sc["lenient_correct"]
    assert "Question" not in sc["output"]


def test_first_strict_answer_wins():
    assert extract_strict("#### 3\n#### 5") == "3"


def test_gold():
    assert gold_answer("blah\n#### 1,000") == "1000"


def test_stated_answer_survives_text_after_it():
    """The base model without exemplars writes on after its answer (real outputs below)."""
    from lora_layers.scoring import answer_correct, extract_answer, extract_lenient

    rambling = (
        " Each bag contains 50 pounds of oats, so Uncle Ben needs 200 / 50 = 4 bags of oats. "
        "The answer is 4.\n[Question]A certain school has 2000 students, among which 1200 a"
    )
    assert extract_lenient(rambling) == "1200"  # the last number is from the next question
    assert extract_answer(rambling) == "4" and answer_correct(rambling, "4")
    assert extract_answer("3 + 4 = 7 eggs.\nSo the answer is 25.5.\n") == "25.5"
    assert extract_answer("The answer is $1,234.50. The answer is 9.") == "1234.5"  # the first
    assert extract_answer("The answer is: 18 dollars") == "18"
    # "####" wins over "the answer is", and without either the last number is used.
    assert extract_answer("the answer is 5\n#### 71\n#### 3") == "71"
    assert extract_answer("so 2 + 2 = 4 and then 9") == "9"
    assert extract_answer("no digits") is None and not answer_correct("no digits", "4")
    assert not answer_correct("The answer is 5.", "4")
