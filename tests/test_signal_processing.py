import numpy as np
import pytest

from src.signal_processing import (
    butter_bandpass_filter,
    compute_derivatives,
    compute_fft_spectrum,
    compute_heart_rate_metrics,
    compute_shannon_entropy,
    compute_st_integral,
    detect_r_peaks,
    fft_bandpass_filter,
    moving_average_envelope,
)


def test_fft_recovers_known_frequencies_and_amplitudes():
    fs = 100.0
    t = np.arange(200) / fs
    sig = np.sin(2.0 * np.pi * 5.0 * t) + 0.5 * np.sin(2.0 * np.pi * 12.0 * t)
    freqs, amp = compute_fft_spectrum(sig, fs=fs)
    idx_5 = int(np.argmin(np.abs(freqs - 5.0)))
    idx_12 = int(np.argmin(np.abs(freqs - 12.0)))
    assert freqs[idx_5] == pytest.approx(5.0)
    assert amp[idx_5] == pytest.approx(1.0, rel=1e-2)
    assert amp[idx_12] == pytest.approx(0.5, rel=1e-2)


def test_fft_and_butter_bandpass_preserve_shape_and_strip_drift():
    fs = 100.0
    t = np.arange(1000) / fs
    drift = 2.0 * np.sin(2.0 * np.pi * 0.1 * t)
    cardiac = 1.0 * np.sin(2.0 * np.pi * 10.0 * t)
    noisy = drift + cardiac

    clean_butter = butter_bandpass_filter(noisy, fs=fs, low=0.5, high=40.0)
    clean_fft = fft_bandpass_filter(noisy, fs=fs, low=0.5, high=40.0)

    assert clean_butter.shape == noisy.shape
    assert clean_fft.shape == noisy.shape
    assert np.std(clean_butter - cardiac) < 0.15
    assert np.std(clean_fft - cardiac) < 0.05


def test_invalid_sampling_rate_and_cutoffs_raise_value_error():
    sig = np.zeros(100)
    with pytest.raises(ValueError):
        butter_bandpass_filter(sig, fs=-100.0)
    with pytest.raises(ValueError):
        butter_bandpass_filter(sig, fs=100.0, low=30.0, high=10.0)
    with pytest.raises(ValueError):
        butter_bandpass_filter(sig, fs=100.0, low=0.5, high=60.0)
    with pytest.raises(ValueError):
        fft_bandpass_filter(sig, fs=0.0)
    with pytest.raises(ValueError):
        moving_average_envelope(sig, fs=100.0, window_sec=-0.1)


def test_detect_r_peaks_recovers_synthetic_heart_rate():
    fs = 100.0
    n_samples = 1000
    t = np.arange(n_samples) / fs
    beat_times = np.arange(0.5, 9.8, 60.0 / 72.0)

    lead = np.zeros(n_samples)
    for bt in beat_times:
        lead += 1.5 * np.exp(-0.5 * ((t - bt) / 0.015) ** 2)

    lead += 0.4 * np.sin(2.0 * np.pi * 0.15 * t)
    sig_12 = np.column_stack([lead] * 12)

    peaks, env = detect_r_peaks(sig_12, fs=fs)
    hr_bpm, sdnn_ms = compute_heart_rate_metrics(peaks, fs=fs)
    assert len(peaks) >= 10
    assert env.shape == (n_samples,)
    assert hr_bpm == pytest.approx(72.0, abs=1.5)
    assert sdnn_ms < 25.0


def test_numerical_derivatives_and_st_trapezoid_integral():
    fs = 100.0
    t = np.arange(200) / fs
    wave = np.sin(2.0 * np.pi * 2.0 * t)
    d1, d2 = compute_derivatives(wave, fs=fs)

    assert np.max(np.abs(d1[5:-5])) == pytest.approx(4.0 * np.pi, rel=2e-2)
    assert np.max(np.abs(d2[5:-5])) == pytest.approx((4.0 * np.pi) ** 2, rel=3e-2)


    st_sig = np.zeros((200, 12))
    r_idx = 50
    st_sig[r_idx + 8 : r_idx + 32, :] = 0.5

    st_vals = compute_st_integral(st_sig, np.array([r_idx]), fs=fs, st_start_sec=0.08, st_end_sec=0.32)
    assert st_vals.shape == (12,)
    assert st_vals[0] == pytest.approx(0.5 * 0.23, rel=1e-6)


def test_shannon_entropy_properties():
    assert compute_shannon_entropy([25, 25, 25, 25]) == pytest.approx(2.0, rel=1e-6)
    assert compute_shannon_entropy([100, 0, 0]) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        compute_shannon_entropy([-1, 5])
    with pytest.raises(ValueError):
        compute_shannon_entropy([0, 0])
