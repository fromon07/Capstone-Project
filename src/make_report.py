from __future__ import annotations

import argparse
import json
import os
import shutil

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile results/summary_report.txt and sync paper/figures.")
    parser.add_argument("--summary-json", default=os.path.join(REPO_ROOT, "data", "dataset_summary.json"))
    parser.add_argument("--stats-csv", default=os.path.join(REPO_ROOT, "results", "statistics.csv"))
    parser.add_argument("--ml-csv", default=os.path.join(REPO_ROOT, "results", "classification.csv"))
    parser.add_argument("--ml-json", default=os.path.join(REPO_ROOT, "results", "ml_metadata.json"))
    parser.add_argument("--fig-dir", default=os.path.join(REPO_ROOT, "results", "figures"))
    parser.add_argument("--paper-fig-dir", default=os.path.join(REPO_ROOT, "paper", "figures"))
    parser.add_argument("--out-txt", default=os.path.join(REPO_ROOT, "results", "summary_report.txt"))
    args = parser.parse_args()

    with open(args.summary_json, "r", encoding="utf-8") as fh:
        db = json.load(fh)
    with open(args.ml_json, "r", encoding="utf-8") as fh:
        ml_meta = json.load(fh)
    stats_df = pd.read_csv(args.stats_csv)
    ml_df = pd.read_csv(args.ml_csv)

    os.makedirs(args.paper_fig_dir, exist_ok=True)
    for fname in os.listdir(args.fig_dir):
        if fname.endswith(".png"):
            shutil.copy2(os.path.join(args.fig_dir, fname), os.path.join(args.paper_fig_dir, fname))

    lines = [
        "=== PTB-XL 12-Lead ECG Capstone Summary Report ===",
        f"Full PTB-XL records: {db['total_ptbxl_records']} ({db['total_ptbxl_patients']} unique patients)",
        f"HIPAA-masked age (>=120) records excluded: {db['hipaa_masked_age_records']}",
        f"Single-superclass records: {db['single_superclass_records']} (entropy={db['single_superclass_entropy_bits']:.3f} bits)",
        f"Analysis cohort: {db['cohort_size']} unique patients (train folds 1-8={db['train_fold_count']}, test folds 9-10={db['test_fold_count']}, entropy={db['cohort_entropy_bits']:.3f} bits)",
        f"Cohort counts: {db['cohort_counts']}",
        "",
        "--- 5-Class Omnibus Tests (Demographics & Basic ECG) ---",
    ]
    omni = stats_df[stats_df["section"] == "omnibus_5class"]
    for _, r in omni.iterrows():
        lines.append(f"  {r['metric']:18s} | {r['statistic']:18s} = {r['value']:8.4f} | p = {r['p_value']:.2e}")

    lines.append("\n--- Demographics by Superclass (Age Mean & Sex % Female) ---")
    for cls_name in ["NORM", "MI", "STTC", "CD", "HYP"]:
        age_row = stats_df[(stats_df["section"] == "descriptive_mean") & (stats_df["comparison"] == cls_name) & (stats_df["metric"] == "age")].iloc[0]
        sex_row = stats_df[(stats_df["section"] == "demographics_sex") & (stats_df["comparison"] == cls_name) & (stats_df["metric"] == "female_prop")].iloc[0]
        m_cnt = int(stats_df[(stats_df["section"] == "demographics_sex") & (stats_df["comparison"] == cls_name) & (stats_df["metric"] == "male_count")].iloc[0]["value"])
        f_cnt = int(stats_df[(stats_df["section"] == "demographics_sex") & (stats_df["comparison"] == cls_name) & (stats_df["metric"] == "female_count")].iloc[0]["value"])
        lines.append(
            f"  {cls_name:6s} | age={age_row['value']:5.1f} [{age_row['ci_low']:.1f}, {age_row['ci_high']:.1f}] | "
            f"female={100*sex_row['value']:4.1f}% (M={m_cnt}, F={f_cnt})"
        )

    lines.append("\n--- Key Group Hypothesis Tests (MI vs NORM) ---")
    gt = stats_df[(stats_df["section"] == "group_test") & (stats_df["comparison"] == "MI_vs_NORM")]
    for _, r in gt.iterrows():
        lines.append(f"  {r['metric']:18s} | {r['statistic']:22s} = {r['value']:+8.4f} | p = {r['p_value']:.2e}")

    lines.append("\n--- Age & Sex Confounding Checks ---")
    cf = stats_df[stats_df["section"].isin(["correlation_all", "correlation_by_class", "age_stratified_test", "sex_stratified_test"])]
    for _, r in cf[cf["metric"].isin(["age_vs_hr_bpm", "st_V5", "sokolow_mv"])].iterrows():
        lines.append(f"  {r['section']:21s} | {r['comparison']:22s} | {r['metric']:14s} = {r['value']:+7.4f} (p={r['p_value']:.2e}, n={int(r['n_samples'])})")

    lines.append("\n--- Key Machine Learning Results (Held-out Folds 9-10) ---")
    for _, r in ml_df[ml_df["section"].isin(["regression", "binary_metrics", "ablation_age", "multiclass", "multiclass_age", "kmeans_reveal"])].iterrows():
        lines.append(
            f"  {r['section']:16s} | {r['task']:22s} | {r['model']:24s} ({r['param']:12s}) -> "
            f"primary={r['primary_metric']:.3f}, secondary={r['secondary_metric']:.3f} {r['notes'] if pd.notna(r['notes']) else ''}"
        )

    lines.append("\n--- Top Decision Tree Rules ---")
    lines.append(ml_meta["tree_text"])

    os.makedirs(os.path.dirname(args.out_txt), exist_ok=True)
    with open(args.out_txt, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[report] Wrote {args.out_txt} and synced {len(os.listdir(args.paper_fig_dir))} figures -> {args.paper_fig_dir}")


if __name__ == "__main__":
    main()
