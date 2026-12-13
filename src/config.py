from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_ROOT = os.path.dirname(REPO_ROOT)


TARGET_COL = "superclass"
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_TARGETS = {"NORM": 150, "MI": 150, "STTC": 100, "CD": 100, "HYP": 100}
SEED = 42

GROUP_A = "NORM"
GROUP_B = "MI"


DEMOGRAPHIC_COLS = ["age", "sex"]
BASIC_ECG_COLS = [
    "hr_bpm",
    "sdnn_ms",
    "rms_II",
    "ptp_II",
    "slope_II",
    "st_V5",
    "sokolow_mv",
    "spec_centroid_ii",
]
FEATURE_COLS = DEMOGRAPHIC_COLS + BASIC_ECG_COLS


X_VAR = "age"
Y_VAR = "slope_II"
CONFOUNDER_COLS = ["age", "sex"]

PHYSIONET_BASE = "https://physionet.org/files/ptb-xl/1.0.3/"


def resolve_ptbxl_dir() -> str:
    candidates = [
        os.environ.get("PTBXL_DIR", ""),
        os.path.join(REPO_ROOT, "data"),
        os.path.join(PARENT_ROOT, "data"),
        os.path.join(PARENT_ROOT, "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"),
    ]
    for path in candidates:
        if path and os.path.exists(os.path.join(path, "ptbxl_database.csv")):
            return path
    return os.path.join(REPO_ROOT, "data")


def validate_dataset_dir(data_dir: str | None = None) -> str:
    target = data_dir or resolve_ptbxl_dir()
    db_csv = os.path.join(target, "ptbxl_database.csv")
    scp_csv = os.path.join(target, "scp_statements.csv")
    if not os.path.exists(db_csv) or not os.path.exists(scp_csv):
        raise RuntimeError(
            f"Expected ptbxl_database.csv and scp_statements.csv in '{target}'."
        )
    return target
