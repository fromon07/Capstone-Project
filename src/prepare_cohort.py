from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import (
    CLASS_TARGETS,
    PHYSIONET_BASE,
    SEED,
    resolve_ptbxl_dir,
)
from src.signal_processing import compute_shannon_entropy


def download_file(url: str, dest_path: str, retries: int = 3, timeout: int = 30) -> bool:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return True
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = f"{dest_path}.part"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cspc-ptbxl-capstone/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
                out.write(resp.read())
            os.replace(tmp_path, dest_path)
            return True
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if attempt < retries:
                time.sleep(0.5 * attempt)
    return False


def build_cohort(db_path: str, scp_path: str, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(db_path)
    scp_df = pd.read_csv(scp_path, index_col=0)
    diag_scp = scp_df[scp_df["diagnostic"] == 1.0]

    def parse_superclasses(scp_str: str) -> list[str]:
        codes = ast.literal_eval(scp_str)
        return sorted(
            {
                str(diag_scp.loc[code, "diagnostic_class"])
                for code, likelihood in codes.items()
                if code in diag_scp.index and likelihood > 0
            }
        )

    df = raw_df.copy()
    df["superclasses"] = df["scp_codes"].apply(parse_superclasses)
    n_hipaa_age = int((df["age"] >= 120).sum())
    n_missing_age = int(df["age"].isna().sum())

    single = df[df["superclasses"].apply(len) == 1].copy()
    single["superclass"] = single["superclasses"].apply(lambda x: x[0])
    full_single_counts = single["superclass"].value_counts().to_dict()


    valid = single[(single["age"].notna()) & (single["age"] >= 18) & (single["age"] < 120)].copy()
    dedup = valid.sort_values("ecg_id").drop_duplicates("patient_id", keep="first").reset_index(drop=True)

    rng = np.random.default_rng(seed)
    sampled_frames = []
    for cls_name, count in CLASS_TARGETS.items():
        pool = dedup[dedup["superclass"] == cls_name].sort_values("ecg_id")
        if len(pool) < count:
            raise RuntimeError(f"Insufficient records for {cls_name}: need {count}, found {len(pool)}.")
        chosen_idx = rng.choice(pool.index.to_numpy(), size=count, replace=False)
        sampled_frames.append(dedup.loc[np.sort(chosen_idx)])

    cohort = pd.concat(sampled_frames, axis=0).sort_values("ecg_id").reset_index(drop=True)
    keep_cols = [
        "ecg_id",
        "patient_id",
        "age",
        "sex",
        "superclass",
        "strat_fold",
        "filename_lr",
        "baseline_drift",
        "static_noise",
        "burst_noise",
        "validated_by_human",
    ]
    cohort = cohort[keep_cols]

    cohort_counts = cohort["superclass"].value_counts().to_dict()
    sex_counts = cohort["sex"].value_counts().to_dict()
    summary = {
        "total_ptbxl_records": int(len(raw_df)),
        "total_ptbxl_patients": int(raw_df["patient_id"].nunique()),
        "hipaa_masked_age_records": n_hipaa_age,
        "missing_age_records": n_missing_age,
        "single_superclass_records": int(len(single)),
        "single_superclass_counts": {k: int(v) for k, v in full_single_counts.items()},
        "single_superclass_entropy_bits": compute_shannon_entropy(list(full_single_counts.values())),
        "cohort_size": int(len(cohort)),
        "cohort_unique_patients": int(cohort["patient_id"].nunique()),
        "cohort_counts": {k: int(v) for k, v in cohort_counts.items()},
        "cohort_entropy_bits": compute_shannon_entropy(list(cohort_counts.values())),
        "cohort_sex_counts": {"male_0": int(sex_counts.get(0, 0)), "female_1": int(sex_counts.get(1, 0))},
        "cohort_sex_entropy_bits": compute_shannon_entropy([sex_counts.get(0, 0), sex_counts.get(1, 0)]),
        "train_fold_count": int((cohort["strat_fold"] <= 8).sum()),
        "test_fold_count": int((cohort["strat_fold"] >= 9).sum()),
    }
    return cohort, summary


def ensure_waveforms(cohort: pd.DataFrame, data_dir: str, workers: int = 12) -> None:
    tasks = []
    for rel_base in cohort["filename_lr"]:
        for ext in (".hea", ".dat"):
            rel_file = f"{rel_base}{ext}"
            dest = os.path.join(data_dir, rel_file)
            if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
                tasks.append((f"{PHYSIONET_BASE}{rel_file}", dest))

    if not tasks:
        print(f"[prepare] All {len(cohort)} cohort ECG waveform files present in {data_dir}.")
        return

    print(f"[prepare] Downloading {len(tasks)} missing waveform files from PhysioNet -> {data_dir}...")
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(download_file, url, dest): dest for url, dest in tasks}
        for fut in as_completed(future_map):
            if not fut.result():
                failures.append(future_map[fut])
    if failures:
        raise RuntimeError(f"Failed to download {len(failures)} files (first: {failures[0]}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 600-patient PTB-XL cohort (local or PhysioNet).")
    parser.add_argument("--data-dir", default=None, help="Optional PTB-XL root folder.")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    src_dir = args.data_dir or resolve_ptbxl_dir()
    os.makedirs(src_dir, exist_ok=True)
    db_path = os.path.join(src_dir, "ptbxl_database.csv")
    scp_path = os.path.join(src_dir, "scp_statements.csv")

    if not os.path.exists(db_path):
        print(f"[prepare] Local metadata not found in {src_dir}; fetching from PhysioNet...")
        if not download_file(f"{PHYSIONET_BASE}ptbxl_database.csv", db_path, timeout=60):
            raise RuntimeError("Failed to download ptbxl_database.csv from PhysioNet.")
    if not os.path.exists(scp_path):
        if not download_file(f"{PHYSIONET_BASE}scp_statements.csv", scp_path, timeout=30):
            raise RuntimeError("Failed to download scp_statements.csv from PhysioNet.")

    cohort, summary = build_cohort(db_path, scp_path, seed=SEED)
    summary["source_data_dir"] = os.path.relpath(src_dir, REPO_ROOT)
    ensure_waveforms(cohort, src_dir, workers=args.workers)

    out_data_dir = os.path.join(REPO_ROOT, "data")
    os.makedirs(out_data_dir, exist_ok=True)
    cohort_path = os.path.join(out_data_dir, "cohort.csv")
    summary_path = os.path.join(out_data_dir, "dataset_summary.json")

    cohort.to_csv(cohort_path, index=False)
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[prepare] Built cohort ({len(cohort)} unique patients) from '{src_dir}' -> {cohort_path}")


if __name__ == "__main__":
    main()
