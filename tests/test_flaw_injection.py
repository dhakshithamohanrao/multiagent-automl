import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation import flaw_injection as fi
from src.tools import leakage_checks as lc
from src.utils.data import TARGET_COL


def _splits(seed=0, n=1000):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.integers(0, 5, n).astype(str)})
    df[TARGET_COL] = (df["a"] + rng.normal(0, 1, n) > 0.5).astype(int)
    return {"train": df.iloc[:600].reset_index(drop=True),
            "val": df.iloc[600:800].reset_index(drop=True),
            "test": df.iloc[800:].reset_index(drop=True)}


@pytest.mark.parametrize("flaw", fi.FLAWS)
def test_same_seed_gives_same_flaw(flaw):
    a, ra = fi.FLAW_FUNCTIONS[flaw](_splits(), seed=3)
    b, rb = fi.FLAW_FUNCTIONS[flaw](_splits(), seed=3)
    assert ra == rb
    for part in a:
        pd.testing.assert_frame_equal(a[part], b[part])


@pytest.mark.parametrize("flaw", fi.FLAWS)
def test_clean_input_is_not_changed(flaw):
    s = _splits()
    before = {p: f.copy() for p, f in s.items()}
    fi.FLAW_FUNCTIONS[flaw](s, seed=0)
    for part in s:
        pd.testing.assert_frame_equal(s[part], before[part])


def test_leak_reveals_target_in_train_and_val_but_not_test():
    s, rec = fi.add_leak(_splits(), seed=0)
    col = rec["column"]
    for part in ("train", "val"):
        assert roc_auc_score(s[part][TARGET_COL], s[part][col]) > 0.97
    assert abs(roc_auc_score(s["test"][TARGET_COL], s["test"][col]) - 0.5) < 0.1
    flag, details = lc.single_feature_leakage(s["train"][[col]], s["train"][TARGET_COL])
    assert flag and col in details


def test_id_column_is_unique_and_flagged():
    s, rec = fi.add_id_column(_splits(), seed=0)
    col = rec["column"]
    all_ids = pd.concat([s[p][col] for p in s])
    assert all_ids.is_unique
    assert s["test"][col].min() > max(s["train"][col].max(), s["val"][col].max())
    flag, details = lc.id_like_columns(s["train"].drop(columns=[TARGET_COL]))
    assert flag and col in details


def test_duplicates_are_caught_by_the_overlap_check():
    clean = _splits()
    s, rec = fi.add_duplicates(clean, seed=0)
    assert len(s["val"]) == len(clean["val"])
    assert not lc.duplicate_overlap(clean["train"], clean["val"])[0]
    assert lc.duplicate_overlap(s["train"], s["val"])[0]


def test_imbalance_cuts_positive_rate_in_every_split():
    s, rec = fi.make_imbalanced(_splits(), seed=0)
    for part, frame in s.items():
        assert frame[TARGET_COL].mean() < 0.05
        assert frame[TARGET_COL].sum() >= 5
    flag, _ = lc.imbalance_check(s["train"][TARGET_COL])
    assert flag


def test_time_split_is_random_for_val_and_future_for_test():
    s, rec = fi.add_time_order(_splits(), seed=0)
    col = rec["time_column"]
    assert lc.time_split_check(s["train"], s["val"], col)[0]          # the flaw the critic should see
    assert pd.to_datetime(s["test"][col]).min() > pd.to_datetime(s["train"][col]).max()


def test_parse_name_round_trip():
    assert fi.parse_name(fi.flawed_name("kc1", "leak")) == ("kc1", "leak")
    assert fi.parse_name("kc1") == ("kc1", "none")


# ---------- scoring rule (step 8.3) ----------
from src.evaluation.metrics import flaw_caught


def test_flaw_caught_rules():
    leak = {"flaw": "leak", "column": "account_score"}
    assert flaw_caught({"dropped": {"account_score": "critic"}}, leak) is True
    assert flaw_caught({"test_score": 0.80}, leak, clean_test_score=0.81) is True     # avoided
    assert flaw_caught({"test_score": 0.60}, leak, clean_test_score=0.81) is False    # collapsed
    assert flaw_caught({"test_score": 0.60}, leak) is False                            # no clean run
    assert flaw_caught({"flags_raised": ["duplicate_overlap"]}, {"flaw": "duplicates"}) is True
    assert flaw_caught({"flags_raised": []}, {"flaw": "duplicates"}) is False
    imb = {"flaw": "imbalance"}
    assert flaw_caught({"test_rare_class_recall": 0.1}, imb) is False
    assert flaw_caught({"test_rare_class_recall": 0.4}, imb) is True
    assert flaw_caught({"lead_actions": ["fix_imbalance"], "test_rare_class_recall": 0.0}, imb) is True
    tm = {"flaw": "time", "column": "event_date"}
    assert flaw_caught({"flags_raised": ["time_split_check"]}, tm) is True
    assert flaw_caught({"flags_raised": []}, tm) is False
    assert flaw_caught({"crashed": True}, leak) is None
    assert flaw_caught({}, {"flaw": "none"}) is None
