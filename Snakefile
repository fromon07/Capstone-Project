# CSPC Capstone — Full L1-L5 Snakemake Workflow
# Reproduce from a clean checkout or with a local PTB-XL folder:
#   conda env create -f environment.yml
#   conda activate cspc-ptbxl
#   snakemake --cores 1

FIGURES = [
    "results/figures/fig01_ecg_filtering.png",
    "results/figures/fig02_fft_and_peaks.png",
    "results/figures/fig03_spectrogram_comparison.png",
    "results/figures/fig04_st_integral_calculus.png",
    "results/figures/fig05_normality_qq.png",
    "results/figures/fig06_class_comparisons.png",
    "results/figures/fig07_correlation_confounding.png",
    "results/figures/fig08_l2_curve_fit_slsqp.png",
    "results/figures/fig09_bootstrap_entropy.png",
    "results/figures/fig10_knn_tree_sweeps.png",
    "results/figures/fig11_confusion_threshold.png",
    "results/figures/fig12_feature_importance.png",
    "results/figures/fig13_pca_scree_loadings.png",
    "results/figures/fig14_kmeans_reveal.png",
    "results/figures/fig15_demographics_ecg_overview.png",
]


rule all:
    input:
        "results/features.csv",
        "results/statistics.csv",
        "results/classification.csv",
        "results/summary_report.txt",
        FIGURES,


rule prepare:
    input:
        script="src/prepare_cohort.py",
        config="src/config.py",
        module="src/signal_processing.py",
    output:
        cohort="data/cohort.csv",
        summary="data/dataset_summary.json",
    shell:
        "python {input.script}"


rule extract:
    input:
        script="src/extract_features.py",
        config="src/config.py",
        module="src/signal_processing.py",
        cohort="data/cohort.csv",
    output:
        features="results/features.csv",
        figs=FIGURES[0:4],
    shell:
        "python {input.script}"


rule analyze:
    input:
        script="src/analyze.py",
        module="src/signal_processing.py",
        features="results/features.csv",
        summary="data/dataset_summary.json",
    output:
        stats="results/statistics.csv",
        figs=FIGURES[4:9] + [FIGURES[14]],
    shell:
        "python {input.script}"


rule classify:
    input:
        script="src/classify.py",
        module="src/signal_processing.py",
        features="results/features.csv",
    output:
        ml="results/classification.csv",
        meta="results/ml_metadata.json",
        figs=FIGURES[9:14],
    shell:
        "python {input.script}"


rule report:
    input:
        script="src/make_report.py",
        summary="data/dataset_summary.json",
        stats="results/statistics.csv",
        ml="results/classification.csv",
        meta="results/ml_metadata.json",
        figs=FIGURES,
    output:
        report="results/summary_report.txt",
    shell:
        "python {input.script}"
