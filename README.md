# Twitter Bot Detection through Feature Fusion

Official implementation and reproducible experimental pipeline for the research paper:

> **Mahsa Bahrami, Mohsen Elahifard, and Alireza Bagheri**  
> *"Twitter Bot Detection through the Fusion of Numerical, Categorical, and TF-IDF Features"*  
> Department of Computer Engineering, Amirkabir University of Technology (Tehran Polytechnic), Tehran, Iran

**Note on Authorship:**  
This repository presents a collaborative research effort by **Mahsa Bahrami**, **Mohsen Elahifard**, and **Dr. Alireza Bagheri**. It provides the unified experimental notebook, feature-selection workflow, and aggregated evaluation outputs (tables and figures) reported in the manuscript.

---

## Project Overview 🧠

Social bots undermine the integrity of online social networks by amplifying spam, spreading disinformation, and distorting public discourse. Effective detection requires integrating multiple complementary views of an account rather than relying on a single signal.

This project implements a unified, account-level machine-learning framework that fuses **numerical and behavioral attributes**, **categorical profile metadata** (such as language, posting client, profile colors, and image URLs), and **TF-IDF text representations** from sampled tweets. The framework compares three feature-selection strategies (**AdaBoost**, **Random Forest**, and **ANOVA**) across **seven classical classifiers** on two widely used benchmarks (**Cresci-2017** and **Cresci-2015**) under both hold-out and stratified 10-fold cross-validation protocols.

---

## Key Features & Pipeline 🚀

### 1. Multi-Modal Feature Fusion
- **Numerical & Behavioral Features**: 46 account- and tweet-level features on Cresci-2017 (content, writing style, temporal patterns, and profile statistics) and 18 behavioral/profile features on Cresci-2015.
- **Categorical Profile Metadata**: One-hot encoded profile fields (`lang`, `source`, profile colors, and image URLs) with unknown-category handling.
- **TF-IDF Text Representation**: Up to 5,000 English-filtered terms computed from single-tweet and multi-tweet user histories (1, 5, 20, 50, and 100 tweets per account).

### 2. Two-Stage Feature Selection
- **Stage 1 (Numerical Filtering)**: Evaluates AdaBoost, Random Forest, and ANOVA ($k = 20$) selectors on numerical attributes.
- **Stage 2 (Fused Selection)**: Applies a Random Forest selector (`SelectFromModel`, mean threshold) to the concatenated numerical, categorical, and TF-IDF matrix.
- **Strict Training-Partition Fitting**: Every stateful step (imputation, scaling, one-hot encoding, TF-IDF vocabulary building, and supervised feature selection) is fitted strictly inside the training partition or training fold before transforming held-out test accounts.

### 3. Comprehensive Classifier Evaluation
Evaluates seven classical machine-learning classifiers using Accuracy, Precision, Recall, F1-score, and probability-based AUC-ROC:
- `AdaBoost`
- `Gradient Boosting`
- `LightGBM`
- `Random Forest`
- `Support Vector Machine (SVM)`
- `XGBoost`
- `k-Nearest Neighbors (k-NN)`

### 4. Benchmark Comparison & Visualization
- Includes a same-data 10-fold cross-validation re-run of the top-8 Random Forest protocol from Lopez-Joya et al. (2026) on the four-collection Cresci-2017 subset.
- Automatically exports all paper tables (`.csv`) and publication-ready 300-DPI figures (`.png`) to the `outputs/` directory.

---

## Repository Structure 📂

```text
twitter-bot-detection-feature-fusion/
├── README.md
├── twitter_bot_detection.ipynb   # Unified interactive notebook (13 cells)
└── outputs/                      # Aggregated CSV tables and 300-DPI figures
    ├── Figure2_Holdout_FeatureSettings.png
    ├── Figure3_MultiTweet_Holdout.png
    ├── Figure4_10Fold_Accuracy.png
    └── Table*.csv / Section*.csv
```

---

## Datasets & Preparation 🗂️

Due to file size limits and Twitter/X content redistribution policies, raw tweet archives are **not** hosted in this repository. To reproduce all experiments from scratch:

1. Download **Cresci-2017** (`cresci-2017.csv.zip`) and **Cresci-2015** (`cresci-2015.csv.tar.gz`) from the official [Botometer Bot Repository](https://botometer.osome.iu.edu/bot-repository/datasets.html).
2. Create a `data/` folder in the repository root and place the following files inside it (no manual extraction required):
   - `data/cresio (1).csv` — preprocessed 8,386-account Cresci-2017 feature table (46 numerical + 9 categorical fields)
   - `data/cresci-2017.csv.zip` — raw Cresci-2017 archive (used to stream-sample up to 100 tweets per user)
   - `data/cresci-2015.csv.tar.gz` — raw Cresci-2015 (Fake Project) archive (5,301 accounts across `E13`, `TFP`, `FSF`, `INT`, and `TWT`)

---

## Requirements & Usage 🔧

The notebook automatically installs the required Python 3 packages (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, and `matplotlib`) in its first cell.

1. Clone the repository and navigate to the project directory:

   ```bash
   git clone https://github.com/bahrami00938/twitter-bot-detection-feature-fusion.git
   cd twitter-bot-detection-feature-fusion
   ```

2. Place the dataset files inside the `data/` directory as described above.

3. Open and run the Jupyter Notebook sequentially:

   ```bash
   jupyter notebook twitter_bot_detection.ipynb
   ```

   Executing all 13 cells reproduces every table and figure inside `outputs/`.

---

## Key Results 📊

### Single-Tweet Hold-Out Performance on Cresci-2017 (72.4% / 27.6% Split)

| Feature Setting | Best Classifier | Accuracy (%) | F1-score (%) | AUC-ROC (%) |
| :--- | :--- | :---: | :---: | :---: |
| Numerical only (46 features) | Random Forest | 99.22 | 99.33 | 99.80 |
| Numerical + Categorical | Random Forest | 99.44 | 99.52 | 99.81 |
| Numerical + Categorical + TF-IDF | Random Forest | **99.57** | **99.63** | 99.87 *(LightGBM: **99.91**)* |

### Multi-Tweet Hold-Out Best Accuracy (%)

| Max Tweets / User | Cresci-2017 (Best Model) | Cresci-2015 (Best Model) |
| :---: | :---: | :---: |
| 1 | 99.57 (RF) | 98.98 (GB) |
| 5 | 99.48 (XGB / RF) | 99.18 (AB) |
| 20 | 99.44 (LGB) | 99.25 (AB / RF / XGB) |
| 50 | 99.57 (AB / LGB) | 99.39 (AB / LGB) |
| 100 | **99.65** (LGB / RF) | **99.45** (AB / RF) |

### Stratified 10-Fold Cross-Validation (Mean ± SD, %)

| Dataset | Tweets / User | Classifier | Accuracy (%) | F1-score (%) |
| :--- | :---: | :--- | :---: | :---: |
| Cresci-2017 (8,386 accounts) | 1 | LightGBM | 99.25 ± 0.23 | 99.36 ± 0.19 |
| Cresci-2017 (8,386 accounts) | 50 | Random Forest | **99.39 ± 0.16** | **99.48 ± 0.14** |
| Cresci-2015 (5,301 accounts) | 20 | LightGBM | **99.64 ± 0.19** | **99.72 ± 0.15** |
| Cresci-2015 (5,301 accounts) | 100 | XGBoost | 99.60 ± 0.29 | 99.69 ± 0.23 |

- **Same-Data Baseline Reference (Cresci-2017, 10-fold CV)**: Re-running the top-8 Random Forest protocol of Lopez-Joya et al. (2026) on the identical four-collection subset achieved **98.72 ± 0.46%** accuracy (default) and **98.69 ± 0.49%** (tuned).
- Full per-classifier and per-fold outputs are archived under `outputs/`.

---

## Authors & Acknowledgements ✨

This work is a joint research collaboration at the **Department of Computer Engineering, Amirkabir University of Technology (Tehran Polytechnic)**:

- **Mahsa Bahrami** — `mahsa938@aut.ac.ir`
- **Mohsen Elahifard** — `mohsenelahifard@aut.ac.ir`
- **Dr. Alireza Bagheri** *(Corresponding Author)* — `ar_bagheri@aut.ac.ir`

We thank Stefano Cresci et al. and the Indiana University Observatory on Social Media (Bot Repository) for making the Cresci-2015 and Cresci-2017 benchmarks publicly available for academic research.

Feel free to open an issue or reach out to the authors for questions regarding reproducibility! 🎉
