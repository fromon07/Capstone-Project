import numpy as np
import pandas as pd
import pytest

from src.analyze import (
    bootstrap_mean_ci,
    categorical_sex_test,
    normality_and_group_test,
    omnibus_5class_test,
    optimize_st_lead_weights,
)
from src.classify import cluster_purity_agreement, compute_adjusted_r2


def test_bootstrap_mean_ci_contains_sample_mean():
    rng = np.random.default_rng(7)
    data = rng.normal(loc=10.0, scale=2.0, size=100)
    mean, lo, hi = bootstrap_mean_ci(data, n_boot=500, seed=42)
    assert lo < mean < hi
    assert mean == pytest.approx(np.mean(data), rel=1e-6)
    with pytest.raises(ValueError):
        bootstrap_mean_ci(np.array([1.0]))


def test_normality_and_group_test_routing():
    rng = np.random.default_rng(11)
    g_a = rng.normal(loc=0.0, scale=1.0, size=60)
    g_b = rng.normal(loc=3.0, scale=1.0, size=60)
    res_norm = normality_and_group_test(g_a, g_b)
    assert res_norm["selected_test"] == "ttest_ind"
    assert res_norm["selected_p"] < 1e-6

    s_a = rng.exponential(scale=1.0, size=80)
    s_b = rng.exponential(scale=4.0, size=80)
    res_skew = normality_and_group_test(s_a, s_b)
    assert res_skew["selected_test"] == "mannwhitneyu"
    assert res_skew["selected_p"] < 1e-4


def test_omnibus_5class_and_categorical_sex_chi2():
    rng = np.random.default_rng(21)
    groups = [rng.normal(loc=float(i * 2), scale=1.0, size=30) for i in range(5)]
    omni = omnibus_5class_test(groups)
    assert omni["selected_test"] in ("anova", "kruskal")
    assert omni["selected_p"] < 1e-8

    df_sex = pd.DataFrame(
        {
            "superclass": ["NORM"] * 40 + ["MI"] * 40,
            "sex": [1] * 30 + [0] * 10 + [1] * 10 + [0] * 30,
        }
    )
    chi = categorical_sex_test(df_sex)
    assert chi["chi2"] > 10.0
    assert chi["p_value"] < 1e-4
    with pytest.raises(ValueError):
        categorical_sex_test(df_sex, sex_col="missing_col")


def test_slsqp_constrained_lead_weights():
    rng = np.random.default_rng(19)
    X_norm = rng.normal(0.0, 0.05, size=(50, 12))
    X_mi = rng.normal(0.0, 0.05, size=(50, 12))

    X_norm[:, 10] += 0.25
    X_mi[:, 10] -= 0.25

    weights, fisher, ok = optimize_st_lead_weights(X_norm, X_mi)
    assert ok
    assert fisher > 1.0
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-6)
    assert np.all(weights >= -1e-9)
    assert int(np.argmax(weights)) == 10


def test_adjusted_r2_and_cluster_purity_agreement():
    adj = compute_adjusted_r2(r2=0.50, n=100, p=10)
    assert adj < 0.50
    assert adj == pytest.approx(1.0 - 0.50 * 99.0 / 89.0, rel=1e-6)

    y_true = np.array(["NORM", "NORM", "HYP", "HYP", "HYP"])
    labels_swapped = np.array([1, 1, 0, 0, 0])
    assert cluster_purity_agreement(y_true, labels_swapped) == pytest.approx(1.0)
