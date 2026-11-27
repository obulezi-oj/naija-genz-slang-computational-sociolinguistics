# Artificial Intelligence, Nigerian Youth Discourse, and Generation Z Slang Evolution

[![R](https://img.shields.io/badge/R-%3E%3D4.2.0-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This repository contains the reproducible R computational sociolinguistics, Structural Topic Modeling (STM), explainable tree boosting (SHAP), and Machine Learning / Deep Learning (ML–DL) ensemble pipeline accompanying the study:

> **Artificial Intelligence, Nigerian Youth Discourse, and Generation Z Slang Evolution: A Mixed-Methods Sociolinguistic and Computational Ensemble Analysis**  
> *Chinaecherem Esther Nkwuda & Adaobi Ifeoma Ik-Iloanusi* (Department of Linguistics, Nnamdi Azikiwe University, Awka, Nigeria)

Anchored on **Labov’s Theory of Language Variation and Change** and **Grice’s Cooperative Principle**, the pipeline evaluates empirical Nigerian Pidgin and Gen Z digital discourse ($N = 12,335$ utterances) across four thematic slang domains (**Boldness**, **Attire**, **Relationships**, and **Technology**) alongside **Naija Pidgin General** and **Standard Register** baselines.

---

## Key Analytical Components

1. **Automated Corpus Ingestion (`load_real_corpus`)**
   - Supports authenticated Hugging Face Parquet retrieval (`ahmadabdulnasir/naijaPidgin` via `HF_TOKEN`) or automatic fallback to open-access human-annotated Nigerian Pidgin social media discourse (**NaijaSenti**) merged with AI-mediated Gen Z slang lexicon records (`MLBtrio/genz-slang-dataset`).
   - Caches consolidated corpora locally as Apache Parquet files (`open_naija_genz_corpus.parquet`) for fast, deterministic re-execution (`set.seed(2026)`).

2. **Sociolinguistic, Morphological & Pragmatic Feature Engineering**
   - Computes utterance character/word counts, average word length, Type-Token Ratio (TTR) lexical diversity, expressive orthographic elongation (e.g., *ooo*), reduplication, emoji frequency, and Syuzhet pragmatic sentiment polarity.
   - Measures **Nigerian Pidgin Core Density**, **Gen Z Slang Density** across thematic lexicons, and **Shannon Code-Switching Entropy** ($H = -\sum_{i=1}^{3} p_i \log_2 p_i$).
   - Applies target-token masking (`SLANGMASK`) prior to TF-IDF and character $n$-gram extraction to eliminate lexical target leakage.

3. **Inferential Statistics & Structural Topic Modeling (STM)**
   - Conducts non-parametric Kruskal–Wallis tests across thematic domains for code-switching entropy, Nigerian Pidgin density, and pragmatic sentiment polarity.
   - Estimates a 6-topic Structural Topic Model (`K = 6`) via spectral initialization and variational EM conditioned on prevalence covariates (`~ pidgin_density + code_switch_entropy`).

4. **Leak-Free ML, Pure-R Deep Neural Network & Stacked Ensembles**
   - Trains and evaluates eight classifiers using 5-fold stratified cross-validation and an 80/20 stratified train–test split:
     - **ElasticNet** (`glmnet`)
     - **Random Forest** (`ranger`)
     - **XGBoost** (`xgboost`)
     - **LightGBM** (`lightgbm`)
     - **Shallow Multilayer Perceptron (MLP)** (`nnet`)
     - **Regularized Stacked ML Ensemble** (`stacks`)
     - **Deep 3-Layer Neural Network (128–64–32 ReLU)** implemented natively in R with Adam optimization, dropout ($0.30$), and $L_2$ regularization ($5 \times 10^{-4}$)
     - **ML–DL Super Ensemble** ($0.40 \cdot \text{Stacked ML} + 0.30 \cdot \text{LightGBM} + 0.30 \cdot \text{Deep DNN}$)
   - Audits model performance using pairwise **DeLong ROC-AUC tests**, **McNemar’s paired contingency tests**, **TreeSHAP directional feature attributions**, decile probability calibration curves, inter-model prediction correlations, and a top-50 qualitative error audit.

---

## Repository Structure

```text
├── R script.R                     # End-to-end reproducible R analysis & visualization script
├── tables_csv_q1/                 # Auto-generated publication tables (Tables 01–15)
│   ├── 01_real_corpus_overview_summary.csv
│   ├── 02_thematic_domain_sociolinguistic_profile.csv
│   ├── 03_kruskal_wallis_domain_significance_tests.csv
│   ├── 04_empirical_lexicon_and_pidgin_frequencies.csv
│   ├── 05_structural_topic_model_frex_terms.csv
│   ├── 06_masked_context_tfidf_by_domain.csv
│   ├── 07_5fold_cv_base_learners.csv
│   ├── 08_stacking_meta_learner_weights.csv
│   ├── 09_deep_3layer_dnn_learning_curve.csv
│   ├── 10_test_benchmarks_with_95ci.csv
│   ├── 11_delong_and_mcnemar_significance_tests.csv
│   ├── 12_lightgbm_shap_directional_importance.csv
│   ├── 13_super_ensemble_calibration.csv
│   ├── 14_ensemble_prediction_correlations.csv
│   └── 15_top50_qualitative_error_audit.csv
└── plots_png_q1/                  # Auto-generated 300-DPI publication figures (Plots 01–15)
    ├── 01_utterance_length_by_domain.png
    ├── 02_code_switch_entropy_by_domain.png
    ├── 03_pidgin_density_vs_sentiment.png
    ├── 04_empirical_lexicon_frequencies.png
    ├── 05_masked_context_tfidf_facets.png
    ├── 06_cv_base_learners.png
    ├── 07_stacking_weights.png
    ├── 08_deep_dnn_learning_curves.png
    ├── 09_multi_model_roc_curves.png
    ├── 10_auc_forest_plot_with_95ci.png
    ├── 11_shap_directional_feature_importance.png
    ├── 12_super_ensemble_confusion_matrix.png
    ├── 13_calibration_reliability_curve.png
    ├── 14_predicted_probability_separation.png
    └── 15_ensemble_diversity_heatmap.png
