from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit, minimize

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.signal_processing import LEAD_NAMES, compute_shannon_entropy

CLASS_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_COLORS = {
    "NORM": "#1b9e77",
    "MI": "#d95f02",
    "STTC": "#7570b3",
    "CD": "#e7298a",
    "HYP": "#e6ab02",
}


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        raise ValueError("Need at least 2 valid observations for bootstrap CI.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(np.mean(arr)), lo, hi


def normality_and_group_test(g0: np.ndarray, g1: np.ndarray) -> dict[str, float | str]:
    a = np.asarray(g0, dtype=float)
    b = np.asarray(g1, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        raise ValueError("Each group must have at least 3 valid samples.")

    w_a, p_norm_a = stats.shapiro(a[:5000])
    w_b, p_norm_b = stats.shapiro(b[:5000])
    t_stat, p_ttest = stats.ttest_ind(a, b, equal_var=False)
    u_stat, p_mw = stats.mannwhitneyu(a, b, alternative="two-sided")

    both_normal = (p_norm_a >= 0.05) and (p_norm_b >= 0.05)
    selected_test = "ttest_ind" if both_normal else "mannwhitneyu"
    selected_p = float(p_ttest if both_normal else p_mw)

    return {
        "shapiro_w_0": float(w_a),
        "shapiro_p_0": float(p_norm_a),
        "shapiro_w_1": float(w_b),
        "shapiro_p_1": float(p_norm_b),
        "ttest_stat": float(t_stat),
        "ttest_p": float(p_ttest),
        "mw_u": float(u_stat),
        "mw_p": float(p_mw),
        "selected_test": selected_test,
        "selected_p": selected_p,
    }


def omnibus_5class_test(groups: list[np.ndarray]) -> dict[str, float | str]:
    if len(groups) < 2:
        raise ValueError("Need at least 2 groups for omnibus comparison.")
    cleaned = []
    for g in groups:
        arr = np.asarray(g, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) < 3:
            raise ValueError("Each group in omnibus test must have at least 3 valid observations.")
        cleaned.append(arr)

    all_normal = all(stats.shapiro(arr[:5000])[1] >= 0.05 for arr in cleaned)
    f_stat, p_anova = stats.f_oneway(*cleaned)
    h_stat, p_kruskal = stats.kruskal(*cleaned)
    return {
        "anova_F": float(f_stat),
        "anova_p": float(p_anova),
        "kruskal_H": float(h_stat),
        "kruskal_p": float(p_kruskal),
        "selected_test": "anova" if all_normal else "kruskal",
        "selected_p": float(p_anova if all_normal else p_kruskal),
    }


def categorical_sex_test(
    df: pd.DataFrame, group_col: str = "superclass", sex_col: str = "sex"
) -> dict[str, float | int | pd.DataFrame]:
    if group_col not in df.columns or sex_col not in df.columns:
        raise ValueError(f"Columns '{group_col}' and '{sex_col}' must exist in DataFrame.")
    ct = pd.crosstab(df[group_col], df[sex_col])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError("Contingency table must have at least 2 groups and 2 sex levels.")
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    return {"chi2": float(chi2), "p_value": float(p_val), "dof": int(dof), "table": ct}


def optimize_st_lead_weights(X_norm_st: np.ndarray, X_mi_st: np.ndarray) -> tuple[np.ndarray, float, bool]:
    if X_norm_st.shape[1] != X_mi_st.shape[1]:
        raise ValueError("Feature dimensions of NORM and MI matrices must match.")
    n_leads = X_norm_st.shape[1]
    if np.any(np.isnan(X_norm_st)) or np.any(np.isnan(X_mi_st)):
        raise ValueError("Input ST-integral matrices must not contain NaNs.")

    def objective(w: np.ndarray) -> float:
        s0 = X_norm_st @ w
        s1 = X_mi_st @ w
        diff2 = float((np.mean(s0) - np.mean(s1)) ** 2)
        pooled_var = float(np.var(s0, ddof=1) + np.var(s1, ddof=1)) + 1e-8
        return -diff2 / pooled_var

    w0 = np.full(n_leads, 1.0 / n_leads)
    bounds = [(0.0, 1.0)] * n_leads
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    return res.x, float(-res.fun), bool(res.success)


def _linear_model(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a * x + b


def _exp_decay_model(x: np.ndarray, amp: float, k: float, offset: float) -> np.ndarray:
    return amp * np.exp(-k * x) + offset


def run_analysis(features_path: str, summary_json_path: str, out_csv: str, fig_dir: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    df = pd.read_csv(features_path)
    with open(summary_json_path, "r", encoding="utf-8") as fh:
        db_summary = json.load(fh)

    records: list[dict] = []

    def log_row(
        section: str,
        comparison: str,
        metric: str,
        stat_name: str,
        value: float,
        p_value: float = np.nan,
        ci_low: float = np.nan,
        ci_high: float = np.nan,
        n_samples: int = 0,
    ) -> None:
        records.append(
            {
                "section": section,
                "comparison": comparison,
                "metric": metric,
                "statistic": stat_name,
                "value": float(value),
                "p_value": float(p_value) if not np.isnan(p_value) else np.nan,
                "ci_low": float(ci_low) if not np.isnan(ci_low) else np.nan,
                "ci_high": float(ci_high) if not np.isnan(ci_high) else np.nan,
                "n_samples": int(n_samples),
            }
        )


    cont_metrics = ["age", "hr_bpm", "sdnn_ms", "rms_II", "ptp_II", "slope_II", "st_V5", "sokolow_mv", "spec_centroid_ii"]
    for cls_name in CLASS_ORDER:
        sub = df[df["superclass"] == cls_name]
        for m in cont_metrics:
            vals = sub[m].to_numpy()
            mean, lo, hi = bootstrap_mean_ci(vals, n_boot=2000, seed=42)
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            w_stat, p_norm = stats.shapiro(vals)
            log_row("descriptive_mean", cls_name, m, "mean_boot95", mean, p_norm, lo, hi, len(vals))
            log_row("descriptive_se", cls_name, m, "se", se, p_norm, mean - 2 * se, mean + 2 * se, len(vals))
            log_row("normality", cls_name, m, "shapiro_W", float(w_stat), float(p_norm), np.nan, np.nan, len(vals))


        sex_vals = sub["sex"].to_numpy()
        female_prop, sex_lo, sex_hi = bootstrap_mean_ci(sex_vals, n_boot=2000, seed=42)
        n_male = int((sex_vals == 0).sum())
        n_female = int((sex_vals == 1).sum())
        sex_ent = compute_shannon_entropy([n_male, n_female])
        log_row("demographics_sex", cls_name, "female_prop", "prop_boot95", female_prop, np.nan, sex_lo, sex_hi, len(sub))
        log_row("demographics_sex", cls_name, "male_count", "count", float(n_male), n_samples=len(sub))
        log_row("demographics_sex", cls_name, "female_count", "count", float(n_female), n_samples=len(sub))
        log_row("demographics_sex", cls_name, "sex_entropy", "shannon_bits", sex_ent, n_samples=len(sub))


    for m in cont_metrics:
        grp_arrays = [df[df["superclass"] == c][m].to_numpy() for c in CLASS_ORDER]
        omni = omnibus_5class_test(grp_arrays)
        stat_val = omni["anova_F"] if omni["selected_test"] == "anova" else omni["kruskal_H"]
        log_row("omnibus_5class", "all_5_classes", m, str(omni["selected_test"]), float(stat_val), float(omni["selected_p"]), n_samples=len(df))

    sex_omni = categorical_sex_test(df, "superclass", "sex")
    log_row("omnibus_5class", "all_5_classes", "sex", "chi2_contingency", float(sex_omni["chi2"]), float(sex_omni["p_value"]), n_samples=len(df))


    norm_df = df[df["superclass"] == "NORM"]
    for path_cls in ["MI", "STTC", "CD", "HYP"]:
        other_df = df[df["superclass"] == path_cls]
        for m in cont_metrics:
            res = normality_and_group_test(norm_df[m].to_numpy(), other_df[m].to_numpy())
            diff = float(other_df[m].mean() - norm_df[m].mean())
            log_row(
                "group_test",
                f"{path_cls}_vs_NORM",
                m,
                f"{res['selected_test']}_diff",
                diff,
                float(res["selected_p"]),
                np.nan,
                np.nan,
                len(norm_df) + len(other_df),
            )
        pair_df = df[df["superclass"].isin(["NORM", path_cls])]
        pair_sex = categorical_sex_test(pair_df, "superclass", "sex")
        female_diff = float(other_df["sex"].mean() - norm_df["sex"].mean())
        log_row(
            "group_test",
            f"{path_cls}_vs_NORM",
            "sex",
            "chi2_female_prop_diff",
            female_diff,
            float(pair_sex["p_value"]),
            n_samples=len(pair_df),
        )


    for m in ["hr_bpm", "rms_II", "ptp_II", "slope_II", "st_V5", "sokolow_mv", "sdnn_ms"]:
        r_all, p_all = stats.pearsonr(df["age"], df[m])
        rho_all, sp_all = stats.spearmanr(df["age"], df[m])
        log_row("correlation_all", "all_cohort", f"age_vs_{m}", "pearson_r", r_all, p_all, n_samples=len(df))
        log_row("correlation_all", "all_cohort", f"age_vs_{m}", "spearman_rho", rho_all, sp_all, n_samples=len(df))
        for cls_name in ["NORM", "MI", "STTC"]:
            sub = df[df["superclass"] == cls_name]
            r_c, p_c = stats.pearsonr(sub["age"], sub[m])
            log_row("correlation_by_class", cls_name, f"age_vs_{m}", "pearson_r", r_c, p_c, n_samples=len(sub))

    age_strata = [("under_50", df["age"] < 50), ("age_50_65", (df["age"] >= 50) & (df["age"] <= 65)), ("over_65", df["age"] > 65)]
    for label, mask in age_strata:
        stratum = df[mask]
        g0 = stratum[stratum["superclass"] == "NORM"]
        g1 = stratum[stratum["superclass"] == "MI"]
        for m in ["st_V5", "slope_II", "hr_bpm"]:
            _, p_mw = stats.mannwhitneyu(g0[m], g1[m], alternative="two-sided")
            log_row(
                "age_stratified_test",
                f"MI_vs_NORM_{label}",
                m,
                "mannwhitney_diff",
                float(g1[m].mean() - g0[m].mean()),
                float(p_mw),
                n_samples=len(g0) + len(g1),
            )


    for m in ["age", "hr_bpm", "rms_II", "ptp_II", "slope_II", "st_V5", "sokolow_mv"]:
        m_norm = norm_df[norm_df["sex"] == 0][m].to_numpy()
        f_norm = norm_df[norm_df["sex"] == 1][m].to_numpy()
        res_mf = normality_and_group_test(m_norm, f_norm)
        log_row(
            "sex_within_norm",
            "Female_vs_Male_NORM",
            m,
            f"{res_mf['selected_test']}_diff",
            float(np.mean(f_norm) - np.mean(m_norm)),
            float(res_mf["selected_p"]),
            n_samples=len(norm_df),
        )

    for sex_code, sex_lbl in [(0, "male"), (1, "female")]:
        s_df = df[df["sex"] == sex_code]
        g0 = s_df[s_df["superclass"] == "NORM"]
        for cmp_cls in ["MI", "HYP"]:
            g1 = s_df[s_df["superclass"] == cmp_cls]
            for m in ["st_V5", "slope_II", "sokolow_mv", "rms_II"]:
                _, p_mw = stats.mannwhitneyu(g0[m], g1[m], alternative="two-sided")
                log_row(
                    "sex_stratified_test",
                    f"{cmp_cls}_vs_NORM_{sex_lbl}",
                    m,
                    "mannwhitney_diff",
                    float(g1[m].mean() - g0[m].mean()),
                    float(p_mw),
                    n_samples=len(g0) + len(g1),
                )


    log_row(
        "entropy",
        "full_single_label_ptbxl",
        "superclass",
        "shannon_bits",
        float(db_summary["single_superclass_entropy_bits"]),
        n_samples=int(db_summary["single_superclass_records"]),
    )
    log_row(
        "entropy",
        "stratified_cohort",
        "superclass",
        "shannon_bits",
        float(db_summary["cohort_entropy_bits"]),
        n_samples=int(db_summary["cohort_size"]),
    )
    log_row("entropy", "uniform_5class_max", "superclass", "shannon_bits", float(np.log2(5)), n_samples=5)


    age_n = norm_df["age"].to_numpy()
    slope_n = norm_df["slope_II"].to_numpy()
    popt_lin, pcov_lin = curve_fit(_linear_model, age_n, slope_n, p0=[-0.5, 70.0])
    perr_lin = np.sqrt(np.diag(pcov_lin))
    pred_lin = _linear_model(age_n, *popt_lin)
    r2_lin = 1.0 - np.sum((slope_n - pred_lin) ** 2) / np.sum((slope_n - np.mean(slope_n)) ** 2)

    popt_exp, pcov_exp = curve_fit(
        _exp_decay_model, age_n, slope_n, p0=[50.0, 0.015, 10.0], bounds=([0.0, 1e-4, -20.0], [200.0, 0.2, 80.0]), maxfev=10000
    )
    perr_exp = np.sqrt(np.diag(pcov_exp))
    pred_exp = _exp_decay_model(age_n, *popt_exp)
    r2_exp = 1.0 - np.sum((slope_n - pred_exp) ** 2) / np.sum((slope_n - np.mean(slope_n)) ** 2)


    def sse_exp(params: np.ndarray) -> float:
        return float(np.sum((slope_n - _exp_decay_model(age_n, params[0], params[1], params[2])) ** 2))

    slsqp_exp = minimize(sse_exp, x0=[50.0, 0.015, 10.0], method="SLSQP", bounds=[(0.0, 200.0), (1e-4, 0.2), (-20.0, 80.0)])

    log_row("l2_curve_fit", "NORM_slope_vs_age", "linear_slope", "mV_per_s_per_yr", float(popt_lin[0]), r2_lin, float(popt_lin[0] - perr_lin[0]), float(popt_lin[0] + perr_lin[0]), len(age_n))
    log_row("l2_curve_fit", "NORM_slope_vs_age", "linear_r2", "R2", float(r2_lin), n_samples=len(age_n))
    log_row("l2_curve_fit", "NORM_slope_vs_age", "exp_rate_k", "per_year", float(popt_exp[1]), r2_exp, float(popt_exp[1] - perr_exp[1]), float(popt_exp[1] + perr_exp[1]), len(age_n))
    log_row("l2_curve_fit", "NORM_slope_vs_age", "exp_r2", "R2", float(r2_exp), n_samples=len(age_n))
    log_row("l2_curve_fit", "NORM_slope_vs_age", "slsqp_sse", "SSE", float(slsqp_exp.fun), float(slsqp_exp.success), n_samples=len(age_n))


    st_cols = [f"st_{ln}" for ln in LEAD_NAMES]
    tr_df = df[df["strat_fold"] <= 8]
    X_norm_st = tr_df[tr_df["superclass"] == "NORM"][st_cols].to_numpy()
    X_mi_st = tr_df[tr_df["superclass"] == "MI"][st_cols].to_numpy()
    opt_weights, fisher_ratio, slsqp_ok = optimize_st_lead_weights(X_norm_st, X_mi_st)
    for ln, w in zip(LEAD_NAMES, opt_weights):
        log_row("l2_slsqp_weights", "NORM_vs_MI_train", f"weight_{ln}", "convex_weight", float(w), n_samples=len(X_norm_st) + len(X_mi_st))
    log_row("l2_slsqp_weights", "NORM_vs_MI_train", "fisher_ratio", "separation", float(fisher_ratio), float(slsqp_ok), n_samples=len(X_norm_st) + len(X_mi_st))


    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.6))
    qq_vars = [("hr_bpm", "Heart Rate (bpm)"), ("sdnn_ms", "SDNN (ms)"), ("slope_II", "Max |dV/dt| Lead II (mV/s)"), ("st_V5", "ST-T Integral V5 (mV·s)")]
    for col_idx, (col_name, label) in enumerate(qq_vars):
        vals = df[col_name].to_numpy()
        w_val, p_val = stats.shapiro(vals)
        axes[0, col_idx].hist(vals, bins=25, color="#4c72b0", edgecolor="white", alpha=0.88)
        axes[0, col_idx].set_title(f"{label}\nShapiro W={w_val:.3f}, p={p_val:.1e}", fontsize=9)
        axes[0, col_idx].set_ylabel("Count" if col_idx == 0 else "")

        stats.probplot(vals, dist="norm", plot=axes[1, col_idx])
        axes[1, col_idx].get_lines()[0].set_markersize(2.8)
        axes[1, col_idx].get_lines()[0].set_color("#1f77b4")
        axes[1, col_idx].get_lines()[1].set_color("#d62728")
        axes[1, col_idx].set_title("Normal Q-Q Plot", fontsize=9)
        axes[1, col_idx].set_ylabel("Ordered Values" if col_idx == 0 else "")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig05_normality_qq.png"), dpi=300)
    plt.close(fig)


    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    comp_vars = [
        ("slope_II", "Lead II Max |dV/dt| (mV/s)", "Ventricular Depolarization Slope"),
        ("st_V5", "Lead V5 ST–T Integral (mV·s)", "Repolarization ST–T Integral"),
        ("sokolow_mv", "Sokolow–Lyon Index (mV)", "Hypertrophy Voltage (V5 R + |V1 S|)"),
        ("spec_centroid_ii", "FFT Spectral Centroid (Hz)", "Frequency Centroid (QRS Bandwidth)"),
    ]
    for ax, (col_name, ylabel, title) in zip(axes.flat, comp_vars):
        groups = [df[df["superclass"] == c][col_name].to_numpy() for c in CLASS_ORDER]
        bp = ax.boxplot(groups, tick_labels=CLASS_ORDER, patch_artist=True, showfliers=False, widths=0.52)
        for patch, c in zip(bp["boxes"], CLASS_ORDER):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.45)
        for idx, (c, g) in enumerate(zip(CLASS_ORDER, groups), start=1):
            m_val = float(np.mean(g))
            two_se = 2.0 * float(np.std(g, ddof=1) / np.sqrt(len(g)))
            ax.errorbar(idx, m_val, yerr=two_se, fmt="o", color="black", capsize=4, markersize=5, zorder=5)
        _, p_mi = stats.mannwhitneyu(groups[0], groups[1])
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title} (MI vs NORM p={p_mi:.1e})", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig06_class_comparisons.png"), dpi=300)
    plt.close(fig)


    corr_cols = ["age", "hr_bpm", "sdnn_ms", "rms_II", "slope_II", "st_V5", "sokolow_mv", "spec_centroid_ii"]
    corr_labels = ["Age", "HR", "SDNN", "RMS II", "Slope II", "ST V5", "Sokolow", "Centroid"]
    corr_mat = df[corr_cols].corr(method="pearson").to_numpy()

    fig, (ax_hm, ax_cf) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    im = ax_hm.imshow(corr_mat, cmap="coolwarm", vmin=-0.6, vmax=0.6)
    ax_hm.set_xticks(range(len(corr_labels)))
    ax_hm.set_xticklabels(corr_labels, rotation=35, ha="right", fontsize=8.5)
    ax_hm.set_yticks(range(len(corr_labels)))
    ax_hm.set_yticklabels(corr_labels, fontsize=8.5)
    ax_hm.set_title("Pearson Correlation Matrix (N = 600)")
    for i in range(len(corr_labels)):
        for j in range(len(corr_labels)):
            ax_hm.text(j, i, f"{corr_mat[i, j]:+.2f}", ha="center", va="center", fontsize=7.2, color="black")
    fig.colorbar(im, ax=ax_hm, shrink=0.82)

    for cls_name in ["NORM", "STTC", "MI"]:
        sub = df[df["superclass"] == cls_name]
        r_c, p_c = stats.pearsonr(sub["age"], sub["hr_bpm"])
        ax_cf.scatter(sub["age"], sub["hr_bpm"], s=18, alpha=0.45, color=CLASS_COLORS[cls_name], label=f"{cls_name} (r={r_c:+.2f}, p={p_c:.2g})")
        m_lin, b_lin = np.polyfit(sub["age"], sub["hr_bpm"], 1)
        x_grid = np.linspace(sub["age"].min(), sub["age"].max(), 50)
        ax_cf.plot(x_grid, m_lin * x_grid + b_lin, color=CLASS_COLORS[cls_name], lw=1.8)
    r_pool, p_pool = stats.pearsonr(df["age"], df["hr_bpm"])
    m_all, b_all = np.polyfit(df["age"], df["hr_bpm"], 1)
    xg_all = np.linspace(df["age"].min(), df["age"].max(), 50)
    ax_cf.plot(xg_all, m_all * xg_all + b_all, color="black", ls="--", lw=2.0, label=f"Pooled N=600 (r={r_pool:+.2f}, p={p_pool:.1e})")
    ax_cf.set_xlabel("Patient Age (years)")
    ax_cf.set_ylabel("Resting Heart Rate (bpm)")
    ax_cf.set_title("Confounder Expose: Age–HR Link Inside Classes")
    ax_cf.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig07_correlation_confounding.png"), dpi=300)
    plt.close(fig)


    fig, (ax_cf_fit, ax_slsqp) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    ax_cf_fit.scatter(age_n, slope_n, s=24, alpha=0.6, color=CLASS_COLORS["NORM"], label="NORM patients (n=150)")
    xg = np.linspace(age_n.min(), age_n.max(), 200)
    ax_cf_fit.plot(xg, _linear_model(xg, *popt_lin), color="#1f77b4", lw=2.0, ls="--", label=f"Linear curve_fit (R²={r2_lin:.3f})")
    ax_cf_fit.plot(xg, _exp_decay_model(xg, *popt_exp), color="#d62728", lw=2.0, label=f"Exp decay k={popt_exp[1]:.4f}/yr (R²={r2_exp:.3f})")
    ax_cf_fit.set_xlabel("Patient Age (years)")
    ax_cf_fit.set_ylabel("Max Lead II |dV/dt| (mV/s)")
    ax_cf_fit.set_title("Lecture 2 curve_fit: Healthy QRS Slope vs. Age")
    ax_cf_fit.legend(fontsize=8.5)

    bars = ax_slsqp.bar(LEAD_NAMES, opt_weights, color="#7570b3", edgecolor="white")
    for b_patch, w in zip(bars, opt_weights):
        if w > 0.1:
            b_patch.set_color("#d95f02")
    ax_slsqp.set_ylabel("SLSQP Optimal Weight wᵢ (∑wᵢ = 1)")
    ax_slsqp.set_title(f"SLSQP Convex 12-Lead Weights (J={fisher_ratio:.3f})")
    ax_slsqp.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig08_l2_curve_fit_slsqp.png"), dpi=300)
    plt.close(fig)


    fig, (ax_boot, ax_ent) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    rng = np.random.default_rng(42)
    for cls_name in ["NORM", "MI", "STTC"]:
        vals = df[df["superclass"] == cls_name]["st_V5"].to_numpy()
        idx = rng.integers(0, len(vals), size=(2000, len(vals)))
        bmeans = vals[idx].mean(axis=1)
        m, lo, hi = float(vals.mean()), np.percentile(bmeans, 2.5), np.percentile(bmeans, 97.5)
        ax_boot.hist(bmeans, bins=30, alpha=0.55, color=CLASS_COLORS[cls_name], label=f"{cls_name}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
        ax_boot.axvline(m, color=CLASS_COLORS[cls_name], lw=1.8)
    ax_boot.set_xlabel("Mean ST–T Integral Lead V5 (mV·s)")
    ax_boot.set_ylabel("Bootstrap Resamples (N = 2000)")
    ax_boot.set_title("Bootstrap 95% CIs for Mean ST–T Integral (V5)")
    ax_boot.legend(fontsize=8)

    ent_labels = [
        f"Full Single-Label PTB-XL\n(N={db_summary['single_superclass_records']:,})",
        f"Stratified Cohort\n(N={db_summary['cohort_size']})",
        "Uniform Max\n(log₂ 5)",
    ]
    ent_vals = [
        db_summary["single_superclass_entropy_bits"],
        db_summary["cohort_entropy_bits"],
        np.log2(5),
    ]
    b_ent = ax_ent.bar(ent_labels, ent_vals, color=["#66c2a5", "#1b9e77", "#8da0cb"], width=0.55)
    for rect, v in zip(b_ent, ent_vals):
        ax_ent.text(rect.get_x() + rect.get_width() / 2.0, v + 0.04, f"{v:.3f} bits", ha="center", va="bottom", fontsize=9)
    ax_ent.set_ylim(0, 2.7)
    ax_ent.set_ylabel("Shannon Entropy H (bits)")
    ax_ent.set_title("Diagnostic Class Shannon Entropy (H)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig09_bootstrap_entropy.png"), dpi=300)
    plt.close(fig)


    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0))


    age_groups = [df[df["superclass"] == c]["age"].to_numpy() for c in CLASS_ORDER]
    _, p_age_kw = stats.kruskal(*age_groups)
    bp_age = axes[0, 0].boxplot(age_groups, tick_labels=CLASS_ORDER, patch_artist=True, showfliers=False, widths=0.52)
    for patch, c in zip(bp_age["boxes"], CLASS_ORDER):
        patch.set_facecolor(CLASS_COLORS[c])
        patch.set_alpha(0.45)
    for idx, g in enumerate(age_groups, start=1):
        m_val = float(np.mean(g))
        two_se = 2.0 * float(np.std(g, ddof=1) / np.sqrt(len(g)))
        axes[0, 0].errorbar(idx, m_val, yerr=two_se, fmt="o", color="black", capsize=4, markersize=5, zorder=5)
    axes[0, 0].set_ylabel("Patient Age (years)")
    axes[0, 0].set_title(f"Age Distribution by Superclass (Kruskal p={p_age_kw:.1e})", fontsize=10)


    male_pcts = [100.0 * float((df[df["superclass"] == c]["sex"] == 0).mean()) for c in CLASS_ORDER]
    female_pcts = [100.0 - mp for mp in male_pcts]
    x_idx = np.arange(len(CLASS_ORDER))
    axes[0, 1].bar(x_idx, male_pcts, width=0.55, color="#4c72b0", alpha=0.85, label="Male (sex=0)")
    axes[0, 1].bar(x_idx, female_pcts, bottom=male_pcts, width=0.55, color="#dd8452", alpha=0.85, label="Female (sex=1)")
    for i, (mp, fp) in enumerate(zip(male_pcts, female_pcts)):
        axes[0, 1].text(i, mp / 2.0, f"{mp:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        axes[0, 1].text(i, mp + fp / 2.0, f"{fp:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    axes[0, 1].set_xticks(x_idx)
    axes[0, 1].set_xticklabels(CLASS_ORDER)
    axes[0, 1].set_ylim(0, 108)
    axes[0, 1].set_ylabel("Share of Patients (%)")
    axes[0, 1].set_title(f"Sex Distribution Across Superclasses (χ²={sex_omni['chi2']:.1f}, p={sex_omni['p_value']:.1e})", fontsize=10)
    axes[0, 1].legend(loc="upper right", fontsize=8.5)


    hr_groups = [df[df["superclass"] == c]["hr_bpm"].to_numpy() for c in CLASS_ORDER]
    _, p_hr_kw = stats.kruskal(*hr_groups)
    bp_hr = axes[1, 0].boxplot(hr_groups, tick_labels=CLASS_ORDER, patch_artist=True, showfliers=False, widths=0.52)
    for patch, c in zip(bp_hr["boxes"], CLASS_ORDER):
        patch.set_facecolor(CLASS_COLORS[c])
        patch.set_alpha(0.45)
    for idx, g in enumerate(hr_groups, start=1):
        m_val = float(np.mean(g))
        two_se = 2.0 * float(np.std(g, ddof=1) / np.sqrt(len(g)))
        axes[1, 0].errorbar(idx, m_val, yerr=two_se, fmt="o", color="black", capsize=4, markersize=5, zorder=5)
    axes[1, 0].set_ylabel("Heart Rate (bpm)")
    axes[1, 0].set_title(f"Resting Heart Rate by Superclass (Kruskal p={p_hr_kw:.1e})", fontsize=10)


    rms_groups = [df[df["superclass"] == c]["rms_II"].to_numpy() for c in CLASS_ORDER]
    _, p_rms_kw = stats.kruskal(*rms_groups)
    bp_rms = axes[1, 1].boxplot(rms_groups, tick_labels=CLASS_ORDER, patch_artist=True, showfliers=False, widths=0.52)
    for patch, c in zip(bp_rms["boxes"], CLASS_ORDER):
        patch.set_facecolor(CLASS_COLORS[c])
        patch.set_alpha(0.45)
    for idx, g in enumerate(rms_groups, start=1):
        m_val = float(np.mean(g))
        two_se = 2.0 * float(np.std(g, ddof=1) / np.sqrt(len(g)))
        axes[1, 1].errorbar(idx, m_val, yerr=two_se, fmt="o", color="black", capsize=4, markersize=5, zorder=5)
    axes[1, 1].set_ylabel("Lead II RMS Amplitude (mV)")
    axes[1, 1].set_title(f"Lead II Signal RMS Energy by Superclass (Kruskal p={p_rms_kw:.1e})", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig15_demographics_ecg_overview.png"), dpi=300)
    plt.close(fig)

    out_df = pd.DataFrame(records)
    out_df.to_csv(out_csv, index=False)
    print(f"[analyze] Wrote {len(out_df)} summary statistics rows -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run L2 & L3 statistical and optimization analysis.")
    parser.add_argument("--features", default=os.path.join(REPO_ROOT, "results", "features.csv"))
    parser.add_argument("--summary-json", default=os.path.join(REPO_ROOT, "data", "dataset_summary.json"))
    parser.add_argument("--out-csv", default=os.path.join(REPO_ROOT, "results", "statistics.csv"))
    parser.add_argument("--fig-dir", default=os.path.join(REPO_ROOT, "results", "figures"))
    args = parser.parse_args()
    run_analysis(args.features, args.summary_json, args.out_csv, args.fig_dir)


if __name__ == "__main__":
    main()
