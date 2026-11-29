import numpy as np
import pandas as pd

from src.graph.upload import check_csv, positive_class


def _df(n=200, classes=2, rare=50):
    rng = np.random.default_rng(0)
    y = np.array(["yes"] * rare + ["no"] * (n - rare)) if classes == 2 else rng.integers(0, classes, n)
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "y": y})


def test_good_csv_passes():
    assert check_csv(_df(), "y") == []


def test_missing_target_column():
    assert "not in the file" in check_csv(_df(), "nope")[0]


def test_too_few_rows():
    assert any("rows" in p for p in check_csv(_df(n=50, rare=20), "y"))


def test_multiclass_target_is_rejected():
    assert any("exactly 2 classes" in p for p in check_csv(_df(classes=3), "y"))


def test_tiny_rare_class_is_rejected():
    assert any("rarer class" in p for p in check_csv(_df(rare=3), "y"))


def test_empty_target_values_are_reported():
    df = _df()
    df.loc[:4, "y"] = None
    assert any("empty values" in p for p in check_csv(df, "y"))


def test_single_column_file():
    assert "only one column" in check_csv(pd.DataFrame({"y": [0, 1] * 60}), "y")[0]


def test_rarer_class_is_positive():
    assert positive_class(pd.Series(["no"] * 30 + ["yes"] * 10)) == "yes"
    assert positive_class(pd.Series([1] * 30 + [0] * 10)) == 0


def test_tie_picks_the_class_that_sorts_last():
    assert positive_class(pd.Series([1, 0] * 75)) == 1
    assert positive_class(pd.Series([0, 1] * 75)) == 1
    assert positive_class(pd.Series(["yes", "no"] * 20)) == "yes"
