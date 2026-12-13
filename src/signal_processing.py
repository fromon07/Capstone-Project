from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import butter, filtfilt, find_peaks, spectrogram

LEAD_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _validate_signal_and_rate(signal: np.ndarray, fs: float) -> np.ndarray:
    arr = np.asarray(signal, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D signal array, got shape {arr.shape}.")
    if arr.shape[0] < 16:
        raise ValueError(f"Signal too short ({arr.shape[0]} samples); expected at least 16.")
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}.")
    return arr


def butter_bandpass_filter(
    signal: np.ndarray,
    fs: float = 100.0,
    low: float = 0.5,
    high: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    arr = _validate_signal_and_rate(signal, fs)
    nyquist = 0.5 * fs
    if not (0.0 < low < high < nyquist):
        raise ValueError(
            f"Cutoff frequencies must satisfy 0 < low ({low}) < high ({high}) < Nyquist ({nyquist})."
        )
    if order < 1:
        raise ValueError(f"Filter order must be >= 1, got {order}.")
    b, a = butter(order, [low, high], btype="band", fs=fs)
    return filtfilt(b, a, arr, axis=0)


def compute_fft_spectrum(
    signal: np.ndarray, fs: float = 100.0
) -> tuple[np.ndarray, np.ndarray]:
    arr = _validate_signal_and_rate(signal, fs)
    if arr.ndim != 1:
        raise ValueError("compute_fft_spectrum expects a 1D signal.")
    n = len(arr)
    spectrum = np.fft.fft(arr)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    amplitudes = np.abs(spectrum) / n * 2.0
    keep = freqs >= 0.0
    return freqs[keep], amplitudes[keep]


def fft_bandpass_filter(
    signal: np.ndarray,
    fs: float = 100.0,
    low: float = 0.5,
    high: float = 40.0,
) -> np.ndarray:
    arr = _validate_signal_and_rate(signal, fs)
    nyquist = 0.5 * fs
    if not (0.0 < low < high <= nyquist):
        raise ValueError(
            f"Cutoff frequencies must satisfy 0 < low ({low}) < high ({high}) <= Nyquist ({nyquist})."
        )
    n = arr.shape[0]
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    mask = (np.abs(freqs) < low) | (np.abs(freqs) > high)
    spectrum = np.fft.fft(arr, axis=0)
    spectrum[mask] = 0.0
    return np.fft.ifft(spectrum, axis=0).real


def moving_average_envelope(
    signal: np.ndarray, fs: float = 100.0, window_sec: float = 0.12
) -> np.ndarray:
    arr = _validate_signal_and_rate(signal, fs)
    if arr.ndim != 1:
        raise ValueError("moving_average_envelope expects a 1D signal.")
    if window_sec <= 0:
        raise ValueError(f"window_sec must be positive, got {window_sec}.")
    width = max(1, int(round(window_sec * fs)))
    kernel = np.ones(width, dtype=float) / width
    return np.convolve(np.abs(arr), kernel, mode="same")


def compute_derivatives(
    signal: np.ndarray, fs: float = 100.0
) -> tuple[np.ndarray, np.ndarray]:
    arr = _validate_signal_and_rate(signal, fs)
    dt = 1.0 / fs
    d1 = np.gradient(arr, dt, axis=0)
    d2 = np.gradient(d1, dt, axis=0)
    return d1, d2


def detect_r_peaks(
    signal_12lead: np.ndarray, fs: float = 100.0
) -> tuple[np.ndarray, np.ndarray]:
    arr = _validate_signal_and_rate(signal_12lead, fs)
    if arr.ndim != 2:
        raise ValueError(f"detect_r_peaks expects a 2D (samples, leads) array, got shape {arr.shape}.")

    dt = 1.0 / fs
    qrs_band = butter_bandpass_filter(arr, fs=fs, low=5.0, high=min(25.0, 0.45 * fs))
    qrs_grad = np.gradient(qrs_band, dt, axis=0)

    spatial_vel = np.sqrt(np.median(qrs_grad**2, axis=1))

    width = max(1, int(round(0.12 * fs)))
    envelope = np.convolve(spatial_vel, np.ones(width, dtype=float) / width, mode="same")
    ref_scale = float(np.percentile(envelope, 95))
    if ref_scale <= 0.0:
        ref_scale = float(np.max(envelope))
    if ref_scale <= 0.0:
        return np.array([], dtype=int), envelope

    min_distance = max(1, int(round(0.35 * fs)))
    coarse_peaks, _ = find_peaks(envelope, distance=min_distance, prominence=0.35 * ref_scale)
    if len(coarse_peaks) == 0:
        return coarse_peaks, envelope

    clean = butter_bandpass_filter(arr, fs=fs, low=0.5, high=min(40.0, 0.49 * fs))
    vec_mag = np.sqrt(np.median(clean**2, axis=1))
    half_win = max(1, int(round(0.08 * fs)))

    refined = []
    for peak in coarse_peaks:
        lo = max(0, int(peak) - half_win)
        hi = min(arr.shape[0], int(peak) + half_win + 1)
        refined_idx = lo + int(np.argmax(vec_mag[lo:hi]))
        if not refined or refined_idx - refined[-1] >= min_distance // 2:
            refined.append(refined_idx)

    return np.asarray(refined, dtype=int), envelope


def compute_heart_rate_metrics(r_peaks: np.ndarray, fs: float = 100.0) -> tuple[float, float]:
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}.")
    peaks = np.asarray(r_peaks, dtype=int)
    if len(peaks) < 2:
        return float("nan"), float("nan")
    rr_sec = np.diff(peaks) / fs
    hr_bpm = float(60.0 / np.median(rr_sec))
    sdnn_ms = float(np.std(rr_sec, ddof=1) * 1000.0) if len(rr_sec) > 1 else 0.0
    return hr_bpm, sdnn_ms


def compute_st_integral(
    clean_signal: np.ndarray,
    r_peaks: np.ndarray,
    fs: float = 100.0,
    st_start_sec: float = 0.08,
    st_end_sec: float = 0.32,
) -> np.ndarray:
    arr = _validate_signal_and_rate(clean_signal, fs)
    peaks = np.asarray(r_peaks, dtype=int)
    dt = 1.0 / fs
    pre_a = max(2, int(round(0.10 * fs)))
    pre_b = max(1, int(round(0.05 * fs)))
    post_a = int(round(st_start_sec * fs))
    post_b = int(round(st_end_sec * fs))

    beat_integrals = []
    for idx in peaks:
        if idx - pre_a >= 0 and idx + post_b < arr.shape[0]:
            baseline = np.median(arr[idx - pre_a : idx - pre_b], axis=0)
            segment = arr[idx + post_a : idx + post_b] - baseline
            beat_integrals.append(trapezoid(segment, dx=dt, axis=0))

    if not beat_integrals:
        n_cols = 1 if arr.ndim == 1 else arr.shape[1]
        return np.zeros(n_cols, dtype=float) if arr.ndim == 2 else 0.0
    return np.mean(beat_integrals, axis=0)


def compute_running_integral(
    signal_1d: np.ndarray, fs: float = 100.0
) -> tuple[np.ndarray, np.ndarray]:
    arr = _validate_signal_and_rate(signal_1d, fs)
    if arr.ndim != 1:
        raise ValueError("compute_running_integral expects a 1D signal.")
    t = np.arange(len(arr), dtype=float) / fs
    running = cumulative_trapezoid(arr, t, initial=0.0)
    return t, running


def compute_spectrogram_map(
    signal_1d: np.ndarray,
    fs: float = 100.0,
    nperseg: int = 64,
    noverlap: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = _validate_signal_and_rate(signal_1d, fs)
    if arr.ndim != 1:
        raise ValueError("compute_spectrogram_map expects a 1D signal.")
    return spectrogram(arr, fs=fs, nperseg=min(nperseg, len(arr)), noverlap=min(noverlap, len(arr) - 1))


def compute_shannon_entropy(counts: np.ndarray | list[int] | list[float]) -> float:
    c = np.asarray(counts, dtype=float)
    if c.ndim != 1 or len(c) == 0:
        raise ValueError("counts must be a non-empty 1D sequence.")
    if np.any(c < 0):
        raise ValueError("counts cannot contain negative values.")
    total = float(np.sum(c))
    if total <= 0.0:
        raise ValueError("Sum of counts must be strictly positive.")
    probs = c[c > 0] / total
    return float(-np.sum(probs * np.log2(probs)))
