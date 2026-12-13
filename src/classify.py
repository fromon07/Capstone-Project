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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.signal_processing import LEAD_NAMES

CLASS_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_COLORS = {
    "NORM": "#1b9e77",
    "MI": "#d95f02",
    "STTC": "#7570b3",
    "CD": "#e7298a",
    "HYP": "#e6ab02",
}


def compute_adjusted_r2(r2: float, n: int, p: int) -> float:
    denom = n - p - 1
    if denom <= 0:
        return float("nan")
    return float(1.0 - (1.0 - r2) * (n - 1) / denom)


def cluster_purity_agreement(y_true: pd.Series | np.ndarray, cluster_labels: np.ndarray) -> float:
    ct = pd.crosstab(pd.Series(y_true).reset_index(drop=True), pd.Series(cluster_labels))
    return float(ct.max(axis=0).sum() / len(cluster_labels))


def get_ecg_feature_columns() -> list[str]:
    base = [
        "hr_bpm",
        "sdnn_ms",
        "spec_centroid_ii",
        "spec_centroid_v5",
        "qrs_band_ratio_ii",
        "sokolow_mv",
        "ptp_mean_12",
        "rectified_impulse_ii",
    ]
    per_lead = [f"{prefix}_{ln}" for prefix in ["rms", "ptp", "slope", "st", "p99", "p01"] for ln in LEAD_NAMES]
    return base + per_lead


def run_classification(features_path: str, out_csv: str, fig_dir: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    df = pd.read_csv(features_path)
    ecg_cols = get_ecg_feature_columns()
    results: list[dict] = []

    def add_res(
        section: str,
        task: str,
        model: str,
        param: str,
        split: str,
        acc_or_r2: float,
        f1_or_rmse: float,
        extra_a: float = np.nan,
        extra_b: float = np.nan,
        notes: str = "",
    ) -> None:
        results.append(
            {
                "section": section,
                "task": task,
                "model": model,
                "param": param,
                "split": split,
                "primary_metric": float(acc_or_r2),
                "secondary_metric": float(f1_or_rmse),
                "extra_a": float(extra_a) if not np.isnan(extra_a) else np.nan,
                "extra_b": float(extra_b) if not np.isnan(extra_b) else np.nan,
                "notes": notes,
            }
        )


    reg_cols = [
        "hr_bpm",
        "sdnn_ms",
        "spec_centroid_ii",
        "qrs_band_ratio_ii",
        "sokolow_mv",
        "slope_II",
        "st_V5",
        "rms_II",
        "rms_V5",
    ]
    tr_all = df["strat_fold"] <= 8
    te_all = df["strat_fold"] >= 9
    Xr_tr, Xr_te = df.loc[tr_all, reg_cols], df.loc[te_all, reg_cols]
    yr_tr, yr_te = df.loc[tr_all, "age"], df.loc[te_all, "age"]

    for deg in [1, 2, 3]:
        if deg == 1:
            reg_pipe = make_pipeline(StandardScaler(), LinearRegression())
            reg_pipe.fit(Xr_tr, yr_tr)
            p_feats = Xr_tr.shape[1]
        else:
            reg_pipe = make_pipeline(
                PolynomialFeatures(degree=deg, include_bias=False), StandardScaler(), LinearRegression()
            )
            reg_pipe.fit(Xr_tr, yr_tr)
            p_feats = int(reg_pipe[0].n_output_features_)

        pred_tr = reg_pipe.predict(Xr_tr)
        pred_te = reg_pipe.predict(Xr_te)
        rmse_tr = float(np.sqrt(mean_squared_error(yr_tr, pred_tr)))
        rmse_te = float(np.sqrt(mean_squared_error(yr_te, pred_te)))
        mae_te = float(mean_absolute_error(yr_te, pred_te))
        r2_tr = float(r2_score(yr_tr, pred_tr))
        r2_te = float(r2_score(yr_te, pred_te))
        adj_r2_tr = compute_adjusted_r2(r2_tr, len(Xr_tr), p_feats)
        add_res(
            "regression",
            "predict_age_from_ecg",
            f"PolyLinear(deg={deg})",
            f"p={p_feats}",
            "test_folds_9_10",
            r2_te,
            rmse_te,
            r2_tr,
            adj_r2_tr,
            f"train_rmse={rmse_tr:.2f};test_mae={mae_te:.2f}",
        )


    mi_norm = df[df["superclass"].isin(["NORM", "MI"])].copy().reset_index(drop=True)
    tr_bin = mi_norm["strat_fold"] <= 8
    te_bin = mi_norm["strat_fold"] >= 9
    Xb_tr = mi_norm.loc[tr_bin, ecg_cols]
    Xb_te = mi_norm.loc[te_bin, ecg_cols]
    yb_tr = (mi_norm.loc[tr_bin, "superclass"] == "MI").astype(int)
    yb_te = (mi_norm.loc[te_bin, "superclass"] == "MI").astype(int)


    k_values = [1, 3, 5, 7, 15, 25, 51]
    knn_train_acc, knn_test_acc, knn_test_f1 = [], [], []
    for k in k_values:
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        pipe.fit(Xb_tr, yb_tr)
        tr_acc = float(pipe.score(Xb_tr, yb_tr))
        y_pred = pipe.predict(Xb_te)
        te_acc = float(accuracy_score(yb_te, y_pred))
        te_f1 = float(f1_score(yb_te, y_pred))
        knn_train_acc.append(tr_acc)
        knn_test_acc.append(te_acc)
        knn_test_f1.append(te_f1)
        add_res("knn_sweep", "NORM_vs_MI_ecg_only", "KNN_scaled", f"K={k}", "test", te_acc, te_f1, tr_acc)

    best_k_idx = int(np.argmax(knn_test_f1))
    best_k = k_values[best_k_idx]


    unscaled_knn = KNeighborsClassifier(n_neighbors=best_k).fit(Xb_tr, yb_tr)
    unscaled_acc = float(unscaled_knn.score(Xb_te, yb_te))
    add_res(
        "knn_scaling",
        "NORM_vs_MI_ecg_only",
        "KNN_unscaled",
        f"K={best_k}",
        "test",
        unscaled_acc,
        float(f1_score(yb_te, unscaled_knn.predict(Xb_te))),
    )


    seed_accs = []
    for seed in range(5):
        Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
            mi_norm[ecg_cols], (mi_norm["superclass"] == "MI").astype(int), test_size=0.2, random_state=seed, stratify=mi_norm["superclass"]
        )
        m_seed = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(Xs_tr, ys_tr)
        seed_accs.append(float(m_seed.score(Xs_te, ys_te)))
    add_res(
        "split_stability",
        "NORM_vs_MI_ecg_only",
        "KNN_5seed_cv",
        f"K={best_k}",
        "5x20pct",
        float(np.mean(seed_accs)),
        float(np.std(seed_accs, ddof=1)),
        notes=str([round(s, 3) for s in seed_accs]),
    )


    depths = [1, 2, 3, 4, 5, 6, 8, None]
    dt_train_acc, dt_test_acc, dt_leaves = [], [], []
    for depth in depths:
        tree = DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=42)
        tree.fit(Xb_tr, yb_tr)
        tr_acc = float(tree.score(Xb_tr, yb_tr))
        y_pred = tree.predict(Xb_te)
        te_acc = float(accuracy_score(yb_te, y_pred))
        te_f1 = float(f1_score(yb_te, y_pred))
        n_leaves = int(tree.get_n_leaves())
        dt_train_acc.append(tr_acc)
        dt_test_acc.append(te_acc)
        dt_leaves.append(n_leaves)
        add_res("tree_sweep", "NORM_vs_MI_ecg_only", "DecisionTree_entropy", f"depth={depth}", "test", te_acc, te_f1, tr_acc, float(n_leaves))

    best_d_idx = int(np.argmax(dt_test_acc))
    best_depth = depths[best_d_idx]
    best_tree = DecisionTreeClassifier(criterion="entropy", max_depth=best_depth, random_state=42).fit(Xb_tr, yb_tr)
    best_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(Xb_tr, yb_tr)
    best_logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)).fit(Xb_tr, yb_tr)


    for model_name, model_obj in [
        (f"DecisionTree(depth={best_depth})", best_tree),
        (f"KNN(K={best_k})", best_knn),
        ("LogisticRegression", best_logreg),
    ]:
        yp = model_obj.predict(Xb_te)
        tn, fp, fn, tp = confusion_matrix(yb_te, yp).ravel()
        add_res(
            "binary_metrics",
            "NORM_vs_MI_ecg_only",
            model_name,
            "thresh=0.5",
            "test",
            float(accuracy_score(yb_te, yp)),
            float(f1_score(yb_te, yp)),
            float(precision_score(yb_te, yp)),
            float(recall_score(yb_te, yp)),
            notes=f"TP={tp},FP={fp},FN={fn},TN={tn}",
        )


    ablation_cols = ecg_cols + ["age", "sex"]
    tree_age = DecisionTreeClassifier(criterion="entropy", max_depth=best_depth, random_state=42).fit(mi_norm.loc[tr_bin, ablation_cols], yb_tr)
    yp_age = tree_age.predict(mi_norm.loc[te_bin, ablation_cols])
    add_res(
        "ablation_age",
        "NORM_vs_MI_ecg_plus_age",
        f"DecisionTree(depth={best_depth})",
        "with_age_sex",
        "test",
        float(accuracy_score(yb_te, yp_age)),
        float(f1_score(yb_te, yp_age)),
    )


    probs_mi = best_logreg.predict_proba(Xb_te)[:, 1]
    thresh_rows = []
    for thr in [0.3, 0.5, 0.7, 0.9]:
        yp_t = (probs_mi >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yb_te, yp_t).ravel()
        prec = float(precision_score(yb_te, yp_t, zero_division=0))
        rec = float(recall_score(yb_te, yp_t, zero_division=0))
        f1v = float(f1_score(yb_te, yp_t, zero_division=0))
        accv = float(accuracy_score(yb_te, yp_t))
        thresh_rows.append((thr, accv, prec, rec, f1v, tp, fp, fn, tn))
        add_res("threshold_sweep", "NORM_vs_MI_ecg_only", "LogisticRegression", f"t={thr}", "test", accv, f1v, prec, rec, f"TP={tp},FP={fp},FN={fn},TN={tn}")


    X5_tr, X5_te = df.loc[tr_all, ecg_cols], df.loc[te_all, ecg_cols]
    y5_tr, y5_te = df.loc[tr_all, "superclass"], df.loc[te_all, "superclass"]
    knn5 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(X5_tr, y5_tr)
    y5_pred_knn = knn5.predict(X5_te)
    add_res(
        "multiclass",
        "5class_ecg_only",
        "KNN_scaled",
        "K=5",
        "test",
        float(accuracy_score(y5_te, y5_pred_knn)),
        float(f1_score(y5_te, y5_pred_knn, average="macro")),
    )
    tree5 = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=42).fit(X5_tr, y5_tr)
    y5_pred_tree = tree5.predict(X5_te)
    add_res(
        "multiclass",
        "5class_ecg_only",
        "DecisionTree_entropy",
        "depth=5",
        "test",
        float(accuracy_score(y5_te, y5_pred_tree)),
        float(f1_score(y5_te, y5_pred_tree, average="macro")),
    )
    logreg5 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=42)).fit(X5_tr, y5_tr)
    y5_pred_lr = logreg5.predict(X5_te)
    add_res(
        "multiclass",
        "5class_ecg_only",
        "LogisticRegression",
        "C=1.0",
        "test",
        float(accuracy_score(y5_te, y5_pred_lr)),
        float(f1_score(y5_te, y5_pred_lr, average="macro")),
    )

    knn5_age = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(df.loc[tr_all, ablation_cols], y5_tr)
    add_res(
        "multiclass_age",
        "5class_ecg_plus_age",
        "KNN_scaled",
        "K=5",
        "test",
        float(knn5_age.score(df.loc[te_all, ablation_cols], y5_te)),
        float(f1_score(y5_te, knn5_age.predict(df.loc[te_all, ablation_cols]), average="macro")),
    )
    logreg5_age = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=42)).fit(
        df.loc[tr_all, ablation_cols], y5_tr
    )
    y5_pred_lr_age = logreg5_age.predict(df.loc[te_all, ablation_cols])
    add_res(
        "multiclass_age",
        "5class_ecg_plus_age",
        "LogisticRegression",
        "C=1.0",
        "test",
        float(accuracy_score(y5_te, y5_pred_lr_age)),
        float(f1_score(y5_te, y5_pred_lr_age, average="macro")),
    )


    log_coef_abs = pd.Series(np.abs(best_logreg[-1].coef_[0]), index=ecg_cols)
    tree_imp = pd.Series(best_tree.feature_importances_, index=ecg_cols)
    perm_res = permutation_importance(best_tree, Xb_te, yb_te, scoring="f1", n_repeats=20, random_state=42)
    perm_imp = pd.Series(perm_res.importances_mean, index=ecg_cols)
    perm_std = pd.Series(perm_res.importances_std, index=ecg_cols)

    top_feats = perm_imp.abs().sort_values(ascending=False).head(10).index.tolist()
    for fname in top_feats:
        add_res(
            "feature_importance",
            "NORM_vs_MI_ecg_only",
            "tree_vs_perm_vs_coef",
            fname,
            "test",
            float(perm_imp[fname]),
            float(tree_imp[fname]),
            float(log_coef_abs[fname]),
            float(perm_std[fname]),
        )


    X_full = df[ecg_cols].to_numpy()
    scaler_full = StandardScaler()
    Z_full = scaler_full.fit_transform(X_full)

    pca_raw = PCA().fit(X_full)
    pca_scaled = PCA().fit(Z_full)
    scores_full = pca_scaled.transform(Z_full)
    cumvar_raw = np.cumsum(pca_raw.explained_variance_ratio_)
    cumvar_scaled = np.cumsum(pca_scaled.explained_variance_ratio_)
    n_pcs_90 = int(np.argmax(cumvar_scaled >= 0.90) + 1)

    add_res("pca", "all_600_ecg_only", "PCA_raw", "PC1_var", "unsupervised", float(pca_raw.explained_variance_ratio_[0]), float(cumvar_raw[1]))
    add_res("pca", "all_600_ecg_only", "PCA_scaled", "PC1_2_var", "unsupervised", float(cumvar_scaled[1]), float(pca_scaled.explained_variance_ratio_[0]), float(n_pcs_90))


    inertias_k = []
    for k in range(1, 11):
        km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z_full)
        inertias_k.append(float(km_k.inertia_))
        add_res("kmeans_elbow", "all_600_ecg_only", "KMeans_scaled", f"k={k}", "unsupervised", float(km_k.inertia_), float(k))

    init_inertias = [float(KMeans(n_clusters=2, init="k-means++", n_init=1, random_state=s).fit(Z_full).inertia_) for s in range(8)]
    add_res("kmeans_init_variance", "all_600_k2", "KMeans_n_init_1", "seeds_0_7", "unsupervised", float(np.std(init_inertias)), float(np.min(init_inertias)))


    hyp_norm = df[df["superclass"].isin(["NORM", "HYP"])].copy().reset_index(drop=True)
    X_hn = hyp_norm[ecg_cols].to_numpy()
    Z_hn = StandardScaler().fit_transform(X_hn)
    PC_hn = PCA(n_components=2).fit_transform(Z_hn)
    y_hn = hyp_norm["superclass"]

    for grp_name, X_raw_g, Z_g, PC_g, y_g, k_c in [
        ("NORM_vs_HYP", X_hn, Z_hn, PC_hn, y_hn, 2),
        ("All_5_Classes", X_full, Z_full, scores_full[:, :2], df["superclass"], 5),
    ]:
        km_raw = KMeans(n_clusters=k_c, init="k-means++", n_init=10, random_state=0).fit(X_raw_g)
        km_sc = KMeans(n_clusters=k_c, init="k-means++", n_init=10, random_state=0).fit(Z_g)
        km_pc = KMeans(n_clusters=k_c, init="k-means++", n_init=10, random_state=0).fit(PC_g)
        ag_raw = cluster_purity_agreement(y_g, km_raw.labels_)
        ag_sc = cluster_purity_agreement(y_g, km_sc.labels_)
        ag_pc = cluster_purity_agreement(y_g, km_pc.labels_)
        add_res("kmeans_reveal", grp_name, "KMeans_raw", f"k={k_c}", "unsupervised", ag_raw, float(k_c))
        add_res("kmeans_reveal", grp_name, "KMeans_scaled", f"k={k_c}", "unsupervised", ag_sc, float(k_c))
        add_res("kmeans_reveal", grp_name, "KMeans_PC1_2", f"k={k_c}", "unsupervised", ag_pc, float(k_c))


    fig, (ax_k, ax_d) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax_k.semilogx(k_values, knn_train_acc, "o--", color="#4c72b0", label="Train accuracy")
    ax_k.semilogx(k_values, knn_test_acc, "s-", color="#d95f02", lw=2.0, label="Test accuracy (scaled)")
    ax_k.scatter([best_k], [unscaled_acc], color="#e7298a", s=75, marker="X", zorder=5, label=f"Unscaled KNN (K={best_k}: {unscaled_acc:.3f})")
    ax_k.set_xticks(k_values)
    ax_k.set_xticklabels([str(k) for k in k_values])
    ax_k.set_xlabel("Number of Neighbors K (log scale)")
    ax_k.set_ylabel("Accuracy")
    ax_k.set_title("NORM vs. MI KNN Sweep (Scaled vs. Unscaled)")
    ax_k.legend(fontsize=8)

    depth_labels = [str(d) if d is not None else "None" for d in depths]
    x_pos = np.arange(len(depths))
    ax_d.plot(x_pos, dt_train_acc, "o--", color="#4c72b0", label="Train accuracy")
    ax_d.plot(x_pos, dt_test_acc, "s-", color="#1b9e77", lw=2.0, label="Test accuracy")
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(depth_labels)
    ax_d.set_xlabel("Decision Tree max_depth (criterion = entropy)")
    ax_d.set_ylabel("Accuracy")
    ax_d.set_title("Decision Tree Bias–Variance Curve (NORM vs. MI)")
    ax_d.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig10_knn_tree_sweeps.png"), dpi=300)
    plt.close(fig)


    fig, (ax_cm, ax_thr) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    cm5 = confusion_matrix(y5_te, y5_pred_knn, labels=CLASS_ORDER)
    cm5_norm = cm5.astype(float) / np.maximum(cm5.sum(axis=1, keepdims=True), 1)
    im = ax_cm.imshow(cm5_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax_cm.set_xticks(range(len(CLASS_ORDER)))
    ax_cm.set_xticklabels(CLASS_ORDER)
    ax_cm.set_yticks(range(len(CLASS_ORDER)))
    ax_cm.set_yticklabels(CLASS_ORDER)
    ax_cm.set_xlabel("Predicted Superclass")
    ax_cm.set_ylabel("True Superclass")
    ax_cm.set_title(f"5-Class Test Confusion Matrix (KNN K=5, Acc={accuracy_score(y5_te, y5_pred_knn):.3f})")
    for i in range(len(CLASS_ORDER)):
        for j in range(len(CLASS_ORDER)):
            txt_color = "white" if cm5_norm[i, j] > 0.55 else "black"
            ax_cm.text(j, i, f"{cm5[i, j]}\n({cm5_norm[i, j]:.0%})", ha="center", va="center", fontsize=7.8, color=txt_color)
    fig.colorbar(im, ax=ax_cm, shrink=0.82)

    thrs = [r[0] for r in thresh_rows]
    ax_thr.plot(thrs, [r[2] for r in thresh_rows], "o-", color="#1f77b4", lw=2.0, label="Precision")
    ax_thr.plot(thrs, [r[3] for r in thresh_rows], "s-", color="#d95f02", lw=2.0, label="Recall (MI Sensitivity)")
    ax_thr.plot(thrs, [r[4] for r in thresh_rows], "^--", color="#1b9e77", lw=1.8, label="F1 Score")
    ax_thr.set_xlabel("Decision Probability Threshold t (MI vs. NORM)")
    ax_thr.set_ylabel("Score")
    ax_thr.set_ylim(0, 1.05)
    ax_thr.set_title("Clinical Precision–Recall Trade-off Across Thresholds")
    ax_thr.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig11_confusion_threshold.png"), dpi=300)
    plt.close(fig)


    top_df = pd.DataFrame(
        {
            "perm": perm_imp[top_feats],
            "perm_std": perm_std[top_feats],
            "tree": tree_imp[top_feats],
            "coef": log_coef_abs[top_feats] / (log_coef_abs.max() + 1e-12),
        }
    ).iloc[::-1]
    y_pos = np.arange(len(top_df))
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharey=True)
    axes[0].barh(y_pos, top_df["perm"], xerr=top_df["perm_std"], color="#d95f02", alpha=0.85, capsize=3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_df.index, fontsize=8.5)
    axes[0].set_xlabel("F1 Drop on Test Shuffle")
    axes[0].set_title("Permutation Importance (Tree)")

    axes[1].barh(y_pos, top_df["tree"], color="#1b9e77", alpha=0.85)
    axes[1].set_xlabel("Entropy Information Gain Share")
    axes[1].set_title("Decision Tree Importances")

    axes[2].barh(y_pos, top_df["coef"], color="#7570b3", alpha=0.85)
    axes[2].set_xlabel("Normalized |Standardized β|")
    axes[2].set_title("Standardized Logistic Weights")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig12_feature_importance.png"), dpi=300)
    plt.close(fig)


    fig, (ax_sc, ax_pc) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    n_show = 15
    pcs = np.arange(1, n_show + 1)
    ax_sc.bar(pcs, pca_scaled.explained_variance_ratio_[:n_show], color="#4c72b0", alpha=0.7, label="Scaled per-PC variance")
    ax_sc.plot(pcs, cumvar_scaled[:n_show], "o-", color="#d95f02", lw=2.0, label=f"Scaled cumulative (90% at {n_pcs_90} PCs)")
    ax_sc.plot(pcs, cumvar_raw[:n_show], "s--", color="#888888", lw=1.6, label=f"Raw cumulative (PC1={pca_raw.explained_variance_ratio_[0]:.2f})")
    ax_sc.axhline(0.90, color="#d62728", ls=":", lw=1.2)
    ax_sc.set_xlabel("Principal Component")
    ax_sc.set_ylabel("Explained Variance Ratio")
    ax_sc.set_title("PCA Scree Plot: Effect of Standardization (80 ECG Features)")
    ax_sc.legend(fontsize=8)

    for cls_name in ["NORM", "MI", "HYP", "CD", "STTC"]:
        mask = df["superclass"] == cls_name
        ax_pc.scatter(scores_full[mask, 0], scores_full[mask, 1], s=18, alpha=0.55, color=CLASS_COLORS[cls_name], label=cls_name)
    ax_pc.set_xlabel(f"PC1 ({pca_scaled.explained_variance_ratio_[0]*100:.1f}% var — overall voltage/amplitude)")
    ax_pc.set_ylabel(f"PC2 ({pca_scaled.explained_variance_ratio_[1]*100:.1f}% var — ST/repolarization contrast)")
    ax_pc.set_title("PC1–PC2 Projection Colored by Diagnosis")
    ax_pc.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig13_pca_scree_loadings.png"), dpi=300)
    plt.close(fig)


    fig, (ax_el, ax_rev) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    ax_el.plot(range(1, 11), inertias_k, "o-", color="#1f77b4", lw=2.0)
    ax_el.set_xticks(range(1, 11))
    ax_el.set_xlabel("Number of Clusters k")
    ax_el.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax_el.set_title("K-Means Elbow Curve (Standardized ECG Space, N = 600)")

    labels_grp = ["NORM vs. HYP (k=2)", "All 5 Classes (k=5)"]
    raw_vals = [
        [r["primary_metric"] for r in results if r["section"] == "kmeans_reveal" and r["task"] == "NORM_vs_HYP" and r["model"] == "KMeans_raw"][0],
        [r["primary_metric"] for r in results if r["section"] == "kmeans_reveal" and r["task"] == "All_5_Classes" and r["model"] == "KMeans_raw"][0],
    ]
    sc_vals = [
        [r["primary_metric"] for r in results if r["section"] == "kmeans_reveal" and r["task"] == "NORM_vs_HYP" and r["model"] == "KMeans_scaled"][0],
        [r["primary_metric"] for r in results if r["section"] == "kmeans_reveal" and r["task"] == "All_5_Classes" and r["model"] == "KMeans_scaled"][0],
    ]
    pc_vals = [
        [r["primary_metric"] for r in results if r["section"] == "kmeans_reveal" and r["task"] == "NORM_vs_HYP" and r["model"] == "KMeans_PC1_2"][0],
        [r["primary_metric"] for r in results if r["section"] == "kmeans_reveal" and r["task"] == "All_5_Classes" and r["model"] == "KMeans_PC1_2"][0],
    ]
    x_g = np.arange(len(labels_grp))
    w = 0.24
    b1 = ax_rev.bar(x_g - w, raw_vals, w, color="#999999", label="Raw unscaled")
    b2 = ax_rev.bar(x_g, sc_vals, w, color="#1b9e77", label="Standardized Z")
    b3 = ax_rev.bar(x_g + w, pc_vals, w, color="#7570b3", label="PC1–PC2 only")
    for bars_grp in (b1, b2, b3):
        for rect in bars_grp:
            ax_rev.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.015, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax_rev.set_xticks(x_g)
    ax_rev.set_xticklabels(labels_grp)
    ax_rev.set_ylim(0, 1.0)
    ax_rev.set_ylabel("Cluster Purity Agreement")
    ax_rev.set_title("The Reveal: K-Means Agreement With True Diagnosis")
    ax_rev.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig14_kmeans_reveal.png"), dpi=300)
    plt.close(fig)


    meta_out = {
        "best_knn_k": int(best_k),
        "best_tree_depth": str(best_depth),
        "tree_text": export_text(best_tree, feature_names=ecg_cols, max_depth=2),
        "top_pc1_loadings": {k: float(v) for k, v in pd.Series(pca_scaled.components_[0], index=ecg_cols).abs().sort_values(ascending=False).head(5).items()},
        "top_pc2_loadings": {k: float(v) for k, v in pd.Series(pca_scaled.components_[1], index=ecg_cols).abs().sort_values(ascending=False).head(5).items()},
    }
    with open(os.path.join(os.path.dirname(out_csv), "ml_metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta_out, fh, indent=2)

    out_df = pd.DataFrame(results)
    out_df.to_csv(out_csv, index=False)
    print(f"[classify] Wrote {len(out_df)} ML evaluation rows -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run L4 supervised and unsupervised ML analysis.")
    parser.add_argument("--features", default=os.path.join(REPO_ROOT, "results", "features.csv"))
    parser.add_argument("--out-csv", default=os.path.join(REPO_ROOT, "results", "classification.csv"))
    parser.add_argument("--fig-dir", default=os.path.join(REPO_ROOT, "results", "figures"))
    args = parser.parse_args()
    run_classification(args.features, args.out_csv, args.fig_dir)


if __name__ == "__main__":
    main()
