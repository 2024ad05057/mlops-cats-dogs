from src.api_beforeprometheus_backup import classify_probability


def test_classify_probability_dog():

    result = classify_probability(0.90)

    assert result == "dog"


def test_classify_probability_cat():

    result = classify_probability(0.10)

    assert result == "cat"


def test_probability_range():

    probability = 0.75

    assert 0.0 <= probability <= 1.0