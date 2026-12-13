"""Tests for explain/xai.py. Run: python -m tests.test_xai"""
import numpy as np

from explain.xai import RAW_LEN, describe_action, feature_names, group_of, worst_threat


def test_names_and_groups():
    n = feature_names(111)
    assert len(n) == 111 and n[0] == "sat_x" and n[-1] == "extra_47"
    assert group_of("slot3_rel_x") == "threat rel_x"
    assert group_of("extra_5") == "miss features (extra block)"


def test_describe_action():
    assert describe_action(0, "dqn") == (False, "coast")
    assert describe_action(19, "dqn") == (False, "sensing pulse")
    assert describe_action(3, "dqn")[0] is True
    assert describe_action(np.zeros(3), "sac") == (False, "coast")
    assert describe_action(np.array([0.9, 0, 0]), "sac")[0] is True


def test_worst_threat():
    raw = np.zeros(RAW_LEN)
    assert worst_threat(raw, 800e3, 50, 20) is None
    s = raw[7:].reshape(8, 7)
    s[2] = [0.1, 0, 0, -0.01, 0, 0, 1]     # 80 km ahead closing at 10 m/s: 8000 s away, outside the horizon
    assert worst_threat(raw, 800e3, 50, 20) is None
    s[2] = [0.001, 0, 0, -0.5, 0, 0, 1]    # 800 m away closing at 500 m/s: head-on in 1.6 s, miss 0
    k, tca, miss = worst_threat(raw, 800e3, 50, 20)
    assert k == 2 and miss < 1 and 1.5 < tca < 1.7


if __name__ == "__main__":
    test_names_and_groups()
    test_describe_action()
    test_worst_threat()
    print("all ok")