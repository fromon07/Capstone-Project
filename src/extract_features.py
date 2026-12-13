from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
import wfdb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import resolve_ptbxl_dir
from src.signal_processing import (
    LEAD_NAMES,
    butter_bandpass_filter,
    compute_derivatives,
    compute_fft_spectrum,
    compute_heart_rate_metrics,
    compute_running_integral,
    compute_spectrogram_map,
    compute_st_integral,
    detect_r_peaks,
    fft_bandpass_filter,
)

CLASS_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_COLORS = {
    "NORM": "#1b9e77",
    "MI": "#d95f02",
    "STTC": "#7570b3",
    "CD": "#e7298a",
    "HYP": "#e6ab02",
}


def extract_single_record(sig: np.ndarray, fs: float) -> dict[str, float]:
    clean = butter_bandpass_filter(sig, fs=fs, low=0.5, high=40.0, order=4)
    peaks, _ = detect_r_peaks(sig, fs=fs)
    hr_bpm, sdnn_ms = compute_heart_rate_metrics(peaks, fs=fs)


    raw_d1, raw_d2 = compute_derivatives(sig, fs=fs)
    cln_d1, cln_d2 = compute_derivatives(clean, fs=fs)


    st_mean = compute_st_integral(clean, peaks, fs=fs, st_start_sec=0.08, st_end_sec=0.32)


    rms = np.sqrt(np.mean(clean**2, axis=0))
    ptp = np.ptp(clean, axis=0)
    slope_max = np.max(np.abs(cln_d1), axis=0)
    p99 = np.percentile(clean, 99, axis=0)
    p01 = np.percentile(clean, 1, axis=0)


    freqs_ii, amp_ii = compute_fft_spectrum(clean[:, 1], fs=fs)
    in_band = (freqs_ii >= 0.5) & (freqs_ii <= 40.0)
    f_band = freqs_ii[in_band]
    p_band = amp_ii[in_band] ** 2
    total_pow = float(np.sum(p_band)) + 1e-12
    spec_centroid_ii = float(np.sum(f_band * p_band) / total_pow)
    qrs_band_ratio_ii = float(np.sum(p_band[(f_band >= 5.0) & (f_band <= 25.0)]) / total_pow)
    low_band_ratio_ii = float(np.sum(p_band[(f_band >= 0.5) & (f_band < 5.0)]) / total_pow)

    freqs_v5, amp_v5 = compute_fft_spectrum(clean[:, 10], fs=fs)
    in_v5 = (freqs_v5 >= 0.5) & (freqs_v5 <= 40.0)
    p_v5 = amp_v5[in_v5] ** 2
    spec_centroid_v5 = float(np.sum(freqs_v5[in_v5] * p_v5) / (float(np.sum(p_v5)) + 1e-12))

    row: dict[str, float] = {
        "n_beats": float(len(peaks)),
        "hr_bpm": hr_bpm,
        "sdnn_ms": sdnn_ms,
        "spec_centroid_ii": spec_centroid_ii,
        "spec_centroid_v5": spec_centroid_v5,
        "qrs_band_ratio_ii": qrs_band_ratio_ii,
        "low_band_ratio_ii": low_band_ratio_ii,
        "sokolow_mv": float(p99[10] + np.abs(p01[6])),
        "ptp_mean_12": float(np.mean(ptp)),
        "raw_d1_std_ii": float(np.std(raw_d1[:, 1])),
        "raw_d2_std_ii": float(np.std(raw_d2[:, 1])),
        "cln_d1_std_ii": float(np.std(cln_d1[:, 1])),
        "cln_d2_std_ii": float(np.std(cln_d2[:, 1])),
        "rectified_impulse_ii": float(trapezoid(np.abs(clean[:, 1]), dx=1.0 / fs)),
    }
    for i, lead in enumerate(LEAD_NAMES):
        row[f"rms_{lead}"] = float(rms[i])
        row[f"ptp_{lead}"] = float(ptp[i])
        row[f"slope_{lead}"] = float(slope_max[i])
        row[f"st_{lead}"] = float(st_mean[i])
        row[f"p99_{lead}"] = float(p99[i])
        row[f"p01_{lead}"] = float(p01[i])
    return row


def _pick_representative(features_df: pd.DataFrame, superclass: str, metric: str, high: bool = True) -> pd.Series:
    sub = features_df[features_df["superclass"] == superclass].copy()
    if "baseline_drift" in sub.columns:
        clean_sub = sub[sub["baseline_drift"].isna() & sub["burst_noise"].isna()]
        if len(clean_sub) >= 10:
            sub = clean_sub
    target = sub[metric].quantile(0.75 if high else 0.25)
    idx = (sub[metric] - target).abs().idxmin()
    return sub.loc[idx]


def make_dsp_figures(
    cohort_df: pd.DataFrame, features_df: pd.DataFrame, data_dir: str, fig_dir: str
) -> None:
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


    noisy_candidates = cohort_df[cohort_df["baseline_drift"].notna()]
    drift_rec_meta = noisy_candidates.iloc[0] if len(noisy_candidates) > 0 else cohort_df.iloc[0]
    norm_meta = _pick_representative(features_df, "NORM", "st_V5", high=True)
    mi_meta = _pick_representative(features_df, "MI", "st_V5", high=False)
    cd_meta = _pick_representative(features_df, "CD", "spec_centroid_ii", high=False)

    rec_drift = wfdb.rdrecord(os.path.join(data_dir, drift_rec_meta["filename_lr"]))
    rec_norm = wfdb.rdrecord(os.path.join(data_dir, norm_meta["filename_lr"]))
    rec_mi = wfdb.rdrecord(os.path.join(data_dir, mi_meta["filename_lr"]))
    rec_cd = wfdb.rdrecord(os.path.join(data_dir, cd_meta["filename_lr"]))

    fs = float(rec_drift.fs)
    t = np.arange(rec_drift.p_signal.shape[0]) / fs


    raw_lead2 = rec_drift.p_signal[:, 1]
    clean_butter = butter_bandpass_filter(raw_lead2, fs=fs, low=0.5, high=40.0)
    removed = raw_lead2 - clean_butter
    d1_cln, d2_cln = compute_derivatives(clean_butter, fs=fs)

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.2), sharex=True)
    axes[0].plot(t, raw_lead2, color="#666666", lw=1.0, label="Raw Lead II")
    axes[0].plot(t, clean_butter, color="#1f77b4", lw=1.2, label="Filtered (Butterworth 0.5–40 Hz)")
    axes[0].set_ylabel("Potential (mV)")
    axes[0].set_title(
        f"ECG Baseline-Drift Removal (Record {int(drift_rec_meta['ecg_id'])}, {drift_rec_meta['superclass']})"
    )
    axes[0].legend(loc="upper right", fontsize=9)

    axes[1].plot(t, removed, color="#d62728", lw=1.1, label="Removed noise & drift (raw − filtered)")
    axes[1].set_ylabel("Removed (mV)")
    axes[1].legend(loc="upper right", fontsize=9)

    axes[2].plot(t, d1_cln, color="#2ca02c", lw=1.0, label=f"1st deriv dV/dt (std={np.std(d1_cln):.1f} mV/s)")
    ax2_twin = axes[2].twinx()
    ax2_twin.plot(
        t, d2_cln, color="#9467bd", lw=0.7, alpha=0.65, label=f"2nd deriv d²V/dt² (std={np.std(d2_cln):.1f} mV/s²)"
    )
    axes[2].set_ylabel("dV/dt (mV/s)", color="#2ca02c")
    ax2_twin.set_ylabel("d²V/dt² (mV/s²)", color="#9467bd")
    ax2_twin.grid(False)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Lecture 2 Derivative Scaling: Numerical Differentiation Amplifies High-Freq Slope Components")
    lines1, labels1 = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    axes[2].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig01_ecg_filtering.png"), dpi=300)
    plt.close(fig)


    sig_norm = rec_norm.p_signal
    clean_norm = butter_bandpass_filter(sig_norm, fs=fs, low=0.5, high=40.0)
    fft_norm = fft_bandpass_filter(sig_norm[:, 1], fs=fs, low=0.5, high=40.0)
    f_raw, a_raw = compute_fft_spectrum(sig_norm[:, 1], fs=fs)
    f_cln, a_cln = compute_fft_spectrum(clean_norm[:, 1], fs=fs)
    peaks, env = detect_r_peaks(sig_norm, fs=fs)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax_l.semilogy(f_raw[f_raw > 0], a_raw[f_raw > 0] + 1e-6, color="#888888", lw=1.0, label="Raw Lead II FFT")
    ax_l.semilogy(f_cln[f_cln > 0], a_cln[f_cln > 0] + 1e-6, color="#1f77b4", lw=1.2, label="Filtered (0.5–40 Hz)")
    ax_l.axvspan(5.0, 25.0, color="#1b9e77", alpha=0.12, label="QRS band (5–25 Hz)")
    ax_l.axvline(0.5, color="#d62728", ls="--", lw=1.0, label="Cutoffs (0.5, 40 Hz)")
    ax_l.axvline(40.0, color="#d62728", ls="--", lw=1.0)
    ax_l.set_xlim(0, 50)
    ax_l.set_ylim(1e-4, max(a_raw) * 2)
    ax_l.set_xlabel("Frequency (Hz)")
    ax_l.set_ylabel("Amplitude (mV, log scale)")
    ax_l.set_title("Single-Sided FFT Spectrum (fs = 100 Hz)")
    ax_l.legend(fontsize=8, loc="upper right")

    zoom = t <= 5.0
    env_scaled = env / (np.max(env) + 1e-12) * np.max(clean_norm[:, 1])
    ax_r.plot(t[zoom], clean_norm[zoom, 1], color="#1f77b4", lw=1.2, label="Clean Lead II")
    ax_r.plot(t[zoom], fft_norm[zoom], color="#ff7f0e", ls=":", lw=1.0, alpha=0.85, label="Manual FFT Bandpass")
    ax_r.plot(t[zoom], env_scaled[zoom], color="#2ca02c", lw=1.3, label="Moving-Avg Spatial Envelope")
    peaks_z = peaks[t[peaks] <= 5.0]
    ax_r.scatter(t[peaks_z], clean_norm[peaks_z, 1], color="#d62728", s=45, zorder=5, label="Detected R-peaks")
    ax_r.set_xlabel("Time (s)")
    ax_r.set_ylabel("Amplitude (mV)")
    ax_r.set_title(
        f"Envelope + find_peaks (NORM #{int(norm_meta['ecg_id'])}, HR={norm_meta['hr_bpm']:.1f} bpm)"
    )
    ax_r.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig02_fft_and_peaks.png"), dpi=300)
    plt.close(fig)


    cln_norm_ii = butter_bandpass_filter(rec_norm.p_signal[:, 1], fs=fs, low=0.5, high=40.0)
    cln_cd_ii = butter_bandpass_filter(rec_cd.p_signal[:, 1], fs=fs, low=0.5, high=40.0)
    f_n, ts_n, S_n = compute_spectrogram_map(cln_norm_ii, fs=fs, nperseg=64, noverlap=56)
    f_c, ts_c, S_c = compute_spectrogram_map(cln_cd_ii, fs=fs, nperseg=64, noverlap=56)

    vmin = -85
    vmax = -20
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    im0 = axes[0].pcolormesh(ts_n, f_n, 10 * np.log10(S_n + 1e-12), shading="gouraud", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_ylim(0, 42)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    axes[0].set_title(
        f"NORM Lead II (Centroid = {norm_meta['spec_centroid_ii']:.1f} Hz)"
    )

    axes[1].pcolormesh(ts_c, f_c, 10 * np.log10(S_c + 1e-12), shading="gouraud", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title(
        f"CD Lead II (Centroid = {cd_meta['spec_centroid_ii']:.1f} Hz)"
    )
    cbar = fig.colorbar(im0, ax=axes, shrink=0.9, pad=0.02)
    cbar.set_label("Power (dB)")
    fig.savefig(os.path.join(fig_dir, "fig03_spectrogram_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for meta, rec, color, lbl in [
        (norm_meta, rec_norm, CLASS_COLORS["NORM"], f"NORM #{int(norm_meta['ecg_id'])} (ST-V5 = {norm_meta['st_V5']:+.3f} mV·s)"),
        (mi_meta, rec_mi, CLASS_COLORS["MI"], f"MI #{int(mi_meta['ecg_id'])} (ST-V5 = {mi_meta['st_V5']:+.3f} mV·s)"),
    ]:
        cln = butter_bandpass_filter(rec.p_signal, fs=fs, low=0.5, high=40.0)
        r_pks, _ = detect_r_peaks(rec.p_signal, fs=fs)
        valid_pks = [p for p in r_pks if 12 <= p < len(cln) - 36]
        beats = []
        for p in valid_pks:
            base = np.median(cln[p - 10 : p - 5, 10])
            beats.append(cln[p - 10 : p + 35, 10] - base)
        mean_beat = np.mean(beats, axis=0)
        rel_t = (np.arange(len(mean_beat)) - 10) / fs
        ax1.plot(rel_t, mean_beat, color=color, lw=2.0, label=lbl)

        st_mask = (rel_t >= 0.08) & (rel_t <= 0.32)
        ax1.fill_between(rel_t[st_mask], 0, mean_beat[st_mask], color=color, alpha=0.18)

        t_st, cum_st = compute_running_integral(mean_beat[st_mask], fs=fs)
        ax2.plot(t_st + 0.08, cum_st, color=color, lw=2.0, label=lbl.split(" (")[0])

    ax1.axvline(0.08, color="#333333", ls="--", lw=0.9)
    ax1.axvline(0.32, color="#333333", ls="--", lw=0.9)
    ax1.axhline(0.0, color="#000000", lw=0.7)
    ax1.set_xlabel("Time Relative to R-Peak (s)")
    ax1.set_ylabel("Lead V5 Potential (mV)")
    ax1.set_title("Ensemble-Averaged Beat & ST–T Window (0.08–0.32 s)")
    ax1.legend(fontsize=8)

    ax2.axhline(0.0, color="#000000", lw=0.7)
    ax2.set_xlabel("Time Relative to R-Peak (s)")
    ax2.set_ylabel("Cumulative Integral (mV·s)")
    ax2.set_title("Running ST–T Integral via cumulative_trapezoid")
    ax2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig04_st_integral_calculus.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract L2/L5 features from cohort ECG waveforms.")
    parser.add_argument("--cohort", default=os.path.join(REPO_ROOT, "data", "cohort.csv"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-csv", default=os.path.join(REPO_ROOT, "results", "features.csv"))
    parser.add_argument("--fig-dir", default=os.path.join(REPO_ROOT, "results", "figures"))
    args = parser.parse_args()

    data_dir = args.data_dir or resolve_ptbxl_dir()
    cohort_df = pd.read_csv(args.cohort)
    records_out = []
    for _, meta in cohort_df.iterrows():
        rec_path = os.path.join(data_dir, str(meta["filename_lr"]))
        rec = wfdb.rdrecord(rec_path)
        feats = extract_single_record(rec.p_signal, float(rec.fs))
        feats["ecg_id"] = int(meta["ecg_id"])
        records_out.append(feats)

    feat_df = pd.DataFrame(records_out)
    merged = cohort_df.merge(feat_df, on="ecg_id", how="inner")
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    merged.to_csv(args.out_csv, index=False)

    make_dsp_figures(cohort_df, merged, data_dir, args.fig_dir)
    print(f"[extract] Extracted {merged.shape[1]} columns for {len(merged)} records -> {args.out_csv}")


if __name__ == "__main__":
    main()
