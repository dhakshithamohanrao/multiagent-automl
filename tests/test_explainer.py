from src.agents.explainer import valid_text

TOP = [{"feature": "V1", "share_percent": 44},
       {"feature": "V1_per_V3", "share_percent": 29},
       {"feature": "mass", "share_percent": 8}]


def test_digits_inside_feature_names_are_allowed():
    text = "V1 has the largest influence (44%), followed by V1_per_V3 at 29% and mass at 8%."
    assert valid_text(text, TOP)


def test_invented_number_is_rejected():
    assert not valid_text("V1 has 44% of the influence and the AUC is 0.91.", TOP)


def test_number_that_is_not_a_share_is_rejected():
    assert not valid_text("V1 accounts for 45% of the influence.", TOP)


def test_digits_glued_to_a_name_are_still_checked():
    # "V12" is not a feature, so its 12 must not slip through as part of "V1"
    assert not valid_text("V12 matters most.", TOP)


def test_empty_text_is_rejected():
    assert not valid_text("   ", TOP)
