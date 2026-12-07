import math

import pytest

from cardioxai.validator import ValidationError, validate


def test_valid_record(patient):
    df = validate(patient)
    assert list(df.columns)[0] == "Age" and len(df) == 1
    assert df.iloc[0]["Cholesterol"] == 270


@pytest.mark.parametrize("value", ["unknown", None, "", 0])
def test_cholesterol_unknown_becomes_missing(patient, value):
    patient["Cholesterol"] = value
    assert math.isnan(validate(patient).iloc[0]["Cholesterol"])


def test_cholesterol_may_be_omitted(patient):
    del patient["Cholesterol"]
    assert math.isnan(validate(patient).iloc[0]["Cholesterol"])


def test_case_insensitive_categories(patient):
    patient["ChestPainType"] = "asy"
    assert validate(patient).iloc[0]["ChestPainType"] == "ASY"


@pytest.mark.parametrize("field,value,fragment", [
    ("Age", 150, "between"), ("RestingBP", 0, "between"), ("Age", "abc", "number"),
    ("Sex", "X", "one of"), ("FastingBS", 2, "0 or 1"), ("MaxHR", float("inf"), "finite"),
])
def test_invalid_values(patient, field, value, fragment):
    patient[field] = value
    with pytest.raises(ValidationError) as e:
        validate(patient)
    assert fragment in e.value.errors[field]


def test_missing_required_and_extra_fields(patient):
    del patient["Age"]
    patient["Name"] = "John"
    with pytest.raises(ValidationError) as e:
        validate(patient)
    assert "Age" in e.value.errors and "_" in e.value.errors


def test_not_a_dict():
    with pytest.raises(ValidationError):
        validate(["not", "a", "dict"])
