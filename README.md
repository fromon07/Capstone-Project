# Patient Demographics & ECG Signal Characteristics Across PTB-XL Diagnostic Superclasses

> **CSPC Capstone Group Project — UFAZ (Azerbaijan)**  
> End-to-end reproducible computational study of 12-lead ECGs combining **Software Foundations / `pytest` / Snakemake (L1)**, **Numerical Calculus & Constrained Optimization (L2)**, **Statistical Inference & Confounding Analysis (L3)**, **Supervised & Unsupervised Machine Learning (L4)**, and **Signal Processing (L5)**.

**Public GitHub Repository:** https://github.com/fromon07/Capstone-Project  
**Dataset Source (PhysioNet PTB-XL v1.0.3):** https://physionet.org/content/ptb-xl/1.0.3/

---

## 1. Research Question

> **How do patient demographics (age and sex) and basic ECG signal characteristics differ across major diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`) in PTB-XL?**

Specifically, we investigate:
1. **Demographic Differences:** Do age distributions and male/female proportions differ significantly across the five major diagnostic superclasses?
2. **Basic & Derived ECG Signal Characteristics:** How do resting heart rate (`hr_bpm`), HRV (`sdnn_ms`), Lead II RMS energy (`rms_II`), peak-to-peak amplitude (`ptp_II`), ventricular depolarization slew rate (`slope_II`), beat-aligned ST–T integral (`st_V5`), Sokolow–Lyon voltage (`sokolow_mv`), and FFT spectral centroid (`spec_centroid_ii`) separate healthy sinus rhythm (`NORM`) from `MI`, `STTC`, `CD`, and `HYP`?
3. **Confounding & Generalization:** Because `MI`, `STTC`, `CD`, and `HYP` patients are older and have different sex ratios than `NORM` subjects, do observed ECG differences reflect genuine cardiac electrophysiology or demographic confounding? And how well do waveform features generalize on patient-disjoint held-out test folds (`strat_fold` 9–10) with and without age/sex?

---

## 2. Course Methods Mapping (Lectures 1–5)

| Course Unit | Methods & Python APIs Applied | Module / File | Key Output |
| :--- | :--- | :--- | :--- |
| **L1: Foundations** | Conda `environment.yml`, `.gitignore`, `pytest` (`approx`, `raises`), 6-rule `Snakefile`, modular `src/` + `tests/` | `environment.yml`, `Snakefile`, `tests/*.py` | `11 passed`, reproducible DAG |
| **L2: Calculus & Optimization** | `np.gradient` ($dV/dt$ & $d^2V/dt^2$ noise scaling), `trapezoid` & `cumulative_trapezoid` (ST–T integral), `curve_fit` (linear vs. exponential aging), `minimize(..., method="SLSQP")` ($\sum w_i = 1, w_i \ge 0$) | `src/signal_processing.py`, `src/extract_features.py`, `src/analyze.py` | `fig01`, `fig04`, `fig08`, `results/statistics.csv` |
| **L3: Statistics & Confounding** | `probplot` Q–Q plots, Shapiro–Wilk normality routing, Welch $t$-test / Mann–Whitney $U$, 5-class Kruskal–Wallis & $\chi^2$ (`chi2_contingency`), $\pm 2\,\text{SE}$ & $N=2000$ bootstrap CIs, Pearson $r$ & Spearman $\rho$, age- & sex-stratified confounding checks, Shannon entropy ($H = -\sum p_i \log_2 p_i$) | `src/analyze.py`, `src/signal_processing.py` | `fig05`–`fig07`, `fig09`, `fig15`, `results/statistics.csv` |
| **L4: Machine Learning** | Patient-disjoint split (`strat_fold` 1–8 train / 9–10 test), `LinearRegression` + `PolynomialFeatures` (`deg=1..3`), scaled vs. unscaled `KNeighborsClassifier` ($K$ sweep), `DecisionTreeClassifier(criterion="entropy")` (`max_depth` sweep + `export_text`), `LogisticRegression` threshold sweep, `permutation_importance`, raw vs. scaled `PCA` & `KMeans` (`pd.crosstab` purity) | `src/classify.py` | `fig10`–`fig14`, `results/classification.csv` |
| **L5: Signal Processing** | Zero-phase 4th-order Butterworth bandpass (`butter`, `filtfilt`, 0.5–40 Hz) vs. manual `np.fft` bandpass, `np.fft.fft`/`fftfreq` spectra, 120 ms moving-average envelope (`np.convolve`) on channel-median spatial velocity, `find_peaks`, STFT `spectrogram` | `src/signal_processing.py`, `src/extract_features.py` | `fig01`–`fig03`, `results/features.csv` |

---

## 3. Dataset & Cleaning Protocol

- **Source:** **PTB-XL v1.0.3** (`https://physionet.org/content/ptb-xl/1.0.3/`), 21,799 clinical 10 s 12-lead ECGs (`I, II, III, AVR, AVL, AVF, V1–V6`, `mV`, `100 Hz`) from 18,869 patients (Wagner et al., *Scientific Data*, 2020).
- **HIPAA & Age Cleaning:** Excluded **293** records with HIPAA-masked ages ($\ge 90$ encoded as `300`), retaining adults aged $18 \le \text{age} < 120$ (`0` missing ages).
- **Single-Superclass Unique-Patient Cohort:** Selected **16,307** single-superclass recordings (`NORM=9097, MI=2548, STTC=2387, CD=1729, HYP=546`, Shannon entropy `1.801` bits), deduplicated by `patient_id` to prevent train/test leakage, and sampled a deterministic (`seed=42`) stratified cohort of **600 unique patients**:
  - `NORM`: 150 | `MI`: 150 | `STTC`: 100 | `CD`: 100 | `HYP`: 100 (Shannon entropy `2.292` bits vs. uniform $\log_2 5 = 2.322$ bits)
  - Official benchmark split (`strat_fold`): **475** training patients (folds 1–8) and **125** held-out test patients (folds 9–10).
- **Local + Clean-Checkout Data Resolution:** `src/config.py` and `src/prepare_cohort.py` automatically use a local PTB-XL directory (`../data`, `./data`, or `$PTBXL_DIR`) if present, or download the metadata and 600 cohort `.hea`/`.dat` records directly from PhysioNet when cloned fresh from GitHub.

---

## 4. Repository Structure

```text
.
├── .gitignore                  # Excludes caches, local raw waveforms, and LaTeX build junk
├── LICENSE                     # MIT License
├── README.md                   # Project documentation & verified results
├── Snakefile                   # End-to-end 6-rule reproducible DAG
├── environment.yml             # Pinned Conda + pip dependencies
├── data/
│   └── .gitkeep                # Populated automatically with cohort.csv & dataset_summary.json
├── src/
│   ├── __init__.py
│   ├── config.py               # Research variables, cohort targets, local/remote data path resolution
│   ├── prepare_cohort.py       # Audits PTB-XL (local or PhysioNet fallback) & builds 600-patient cohort
│   ├── signal_processing.py    # Reusable L2/L3/L5 functions (unit-tested by pytest)
│   ├── extract_features.py     # Extracts 12-lead ECG features -> results/features.csv + fig01–fig04
│   ├── analyze.py              # L2 curve_fit/SLSQP + L3 5-class/demographic/confounding stats + fig05–09,15
│   ├── classify.py             # L4 regression/KNN/tree/logreg/PCA/KMeans -> fig10–fig14
│   └── make_report.py          # Compiles results/summary_report.txt & syncs paper/figures/
├── tests/
│   ├── conftest.py
│   ├── test_signal_processing.py   # 6 pytest unit tests (FFT, filtering, R-peaks, calculus, entropy)
│   └── test_statistics.py          # 5 pytest unit tests (bootstrap, test routing, 5-class/chi2, SLSQP, purity)
└── results/
    ├── features.csv
    ├── statistics.csv
    ├── classification.csv
    ├── ml_metadata.json
    ├── summary_report.txt
    └── figures/                # 15 high-resolution (300 DPI) PNG figures
```

---

## 5. How to Reproduce Everything

### Step 1 — Clone & Create Conda Environment

```bash
git clone https://github.com/fromon07/Capstone-Project.git
cd Capstone-Project
conda env create -f environment.yml
conda activate cspc-ptbxl
```

### Step 2 — Run Automated Unit Tests (`pytest`)

```bash
pytest -v
```

Expected output: `11 passed` verifying FFT amplitude scaling, zero-phase Butterworth and manual FFT filtering, error handling (`pytest.raises(ValueError)`), 72 bpm synthetic R-peak detection (`pytest.approx`), numerical derivatives and trapezoidal ST integrals, Shannon entropy, statistical test routing, 5-class Kruskal/Chi-square tests, SLSQP weight constraints ($\sum w_i = 1$), and cluster purity.

### Step 3 — Run the Full Pipeline via Snakemake

```bash
# Preview the execution DAG
snakemake -n

# Execute end-to-end from raw PTB-XL data to all CSV tables, summary report, and 15 figures
snakemake --cores 1
```

Running `snakemake --cores 1` a second time immediately prints `Nothing to be done`. Editing any script or parameter automatically reruns only downstream rules in the DAG.

---

## 6. Key Verified Results

### Demographics & Basic ECG Characteristics Across All 5 Superclasses ($N = 600$)

| Superclass ($n$) | Age (yr, Mean [95% Boot CI]) | Female Share (M / F) | HR (bpm) | Lead II RMS (mV) | Lead II $\|dV/dt\|_{\max}$ (mV/s) | ST–T Integral V5 ($\text{mV}\cdot\text{s}$) | Sokolow–Lyon (mV) | FFT Centroid (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NORM` (150) | 53.8 [51.2, 56.4] | 60.0% (60 / 90) | 72.0 | 0.128 | 44.5 | +0.0308 | 1.81 | 9.32 |
| `MI` (150) | 65.4 [63.3, 67.3] | 38.7% (92 / 58) | 75.3 | 0.100 | 31.7 | +0.0146 | 1.64 | 8.70 |
| `STTC` (100) | 67.1 [64.6, 69.7] | 61.0% (39 / 61) | 78.2 | 0.121 | 41.7 | +0.0009 | 1.86 | 9.77 |
| `CD` (100) | 67.3 [63.9, 70.5] | 49.0% (51 / 49) | 76.7 | 0.140 | 40.3 | +0.0181 | 1.78 | 7.33 |
| `HYP` (100) | 63.3 [60.4, 66.2] | 44.0% (56 / 44) | 75.5 | 0.173 | 57.9 | +0.0311 | 2.85 | 9.22 |
| **5-Class Omnibus** | Kruskal $p=1.0\times 10^{-13}$ | $\chi^2=20.0, p=5.0\times 10^{-4}$ | $p=0.035$ | $p=1.1\times 10^{-20}$ | $p=9.3\times 10^{-26}$ | $p=3.3\times 10^{-33}$ | $p=6.9\times 10^{-24}$ | $p=1.1\times 10^{-13}$ |

- **Age & Sex Confounding Checks (L3):**
  - Pooled across $N=600$, `age` correlates positively with `hr_bpm` ($r=+0.153, p=1.7\times 10^{-4}$), yet inside healthy `NORM` ($n=150$) that link disappears ($r=-0.101, p=0.22$). Meanwhile, `MI` vs. `NORM` `st_V5` suppression remains significant inside fixed age brackets (`50–65` yr: $p=3.7\times 10^{-9}$; `>65` yr: $p=1.9\times 10^{-5}$).
  - Within healthy `NORM`, females show lower `sokolow_mv` ($-0.207$ mV, $p=0.045$) and `st_V5` ($-0.0084$ mV·s, $p=5.3\times 10^{-3}$). Stratifying by sex confirms the core pathology signals are real rather than sex-composition artifacts: `MI` vs. `NORM` `st_V5` suppression holds in both males ($p=1.2\times 10^{-9}$) and females ($p=1.0\times 10^{-7}$), and `HYP` vs. `NORM` `sokolow_mv` elevation holds in both males ($p=3.2\times 10^{-10}$) and females ($p=1.3\times 10^{-7}$).
- **L2 Calculus & Optimization:** `curve_fit` on healthy `NORM` shows QRS slope decays with age (`linear_slope = -0.242` mV/s/yr, $R^2=0.060$; exponential $k=0.068\text{ yr}^{-1}$, $R^2=0.089$), verified by `SLSQP`. Constrained `SLSQP` ($\sum w_i=1, w_i\ge 0$) maximizes `NORM` vs. `MI` ST Fisher separation at $J=0.695$, focusing on `AVL` (`0.348`), `AVF` (`0.340`), `AVR` (`0.268`), and `V6` (`0.038`).

### Machine Learning Benchmarks (Held-out Folds 9–10, ECG Features Only vs. +Age/Sex)

| Task | Model / Setup | Key Metric | Finding |
| :--- | :--- | :---: | :--- |
| Age Regression ($N=125$) | `LinearRegression` ($p=9$) vs. `Poly(deg=3)` ($p=219$) | $R^2 = 0.132$ vs. $-12.09$ | Severe degree-3 polynomial overfitting |
| `MI` vs. `NORM` ($N=64$) | Unscaled vs. Scaled KNN ($K=7$) | Acc `0.641` $\to$ **`0.781`** | `+14.0 pp` gain from `StandardScaler` |
| `MI` vs. `NORM` ($N=64$) | Entropy Decision Tree (`depth=4` vs. `None`) | Acc **`0.766`** ($F_1=0.746$) vs. `0.688` | Depth 4 prevents depth-22 overfitting |
| `MI` vs. `NORM` ($N=64$) | Logistic Regression ($t=0.5$) | Acc `0.766`, $F_1=$ **`0.762`** | Highest MI recall (`0.828`, `FN=5`) |
| 5-Class (`ecg_only`, $N=125$) | Logistic Reg. / Scaled KNN ($K=5$) / Tree | Acc **`0.528`** / `0.456` / `0.448` | Adding `age+sex` boosts KNN `0.456` $\to$ `0.512` |
| Unsupervised `NORM` vs. `HYP` | Raw vs. Scaled vs. PC1–2 `KMeans` ($k=2$) | Purity `0.732` / **`0.796`** / `0.792` | Discovers hypertrophy morphology without labels |
| Unsupervised 5-Class | Raw vs. Scaled vs. PC1–2 `KMeans` ($k=5$) | Purity `0.353` / `0.387` / **`0.427`** | PC1–2 denoising improves multi-class clustering |

---

## 7. Team Members & Contributions

| Name | Major | Email | Contributions |
| :--- | :---: | :--- | :--- |
| **Eltun Abbasov** | PE | `e.abbasov@ufaz.az` | L2 numerical calculus ($dV/dt$, ST trapezoidal integral), constrained `SLSQP` optimization, figure layout |
| **Reyhan Yusifli** | CS | `r.yusifli@ufaz.az` | Repository architecture, `environment.yml`, `Snakefile`, `pytest` unit suite, Git/GitHub setup |
| **Ruslan Loghmanov** | Chem | `r.loghmanov@ufaz.az` | PTB-XL metadata ingestion, HIPAA age-300 cleaning, patient deduplication, `curve_fit` age kinetics |
| **Aydan Mashadibayova** | CS | `a.mashadibayova@ufaz.az` | L5 DSP implementation (`butter`/`filtfilt`, FFT spectra, channel-median QRS envelope, spectrograms) |
| **Zarifa Babayeva** | CS | `z.babayeva@ufaz.az` | L3 normality diagnostics, 5-class Kruskal & $\chi^2$ tests, bootstrap CIs, age- & sex-confounding checks |
| **Murad Khalilov** | CS | `m.khalilov1@ufaz.az` | L4 supervised/unsupervised pipelines (regression, KNN, Entropy Tree, Logistic Regression, PCA, `KMeans`) |

---

## 8. AI Usage Disclosure

AI assistance (Google DeepMind's Antigravity assistant) was used as a limited development aid to:
- Organize the modular L1–L5 Python scripts, `Snakefile`, and `pytest` unit test suite;
- Diagnose and resolve the localized `v2-3` burst-noise R-peak detection edge case (record `18046`);
- Structure `README.md` documentation and verify data-path fallback logic for clean GitHub reproduction.

All analytical decisions, PTB-XL data auditing, execution of `pytest` and `snakemake`, statistical/clinical interpretations, and repository verification were performed and reviewed by the team.

---

## 9. License

This codebase is released under the [MIT License](LICENSE). PhysioNet PTB-XL waveform data remains governed by the PhysioNet Open Database License (Wagner et al., 2020).
