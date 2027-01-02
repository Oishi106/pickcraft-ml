# PickCraft ML

**A Game-Agnostic Machine Learning Framework for Next-Pick Draft Prediction in Esports**

CSE 3812: Artificial Intelligence Laboratory — Fall 2026 (Section F)  
Course Instructor: Md. Tamim Iqbal  
Repository: https://github.com/Oishi106/pickcraft-ml  
Live Web Demo (24/7): https://pickcraft-ml.streamlit.app

---

## 1. Problem Description

In competitive MOBA/esports drafting (e.g., *Honor of Kings*, *League of Legends*, *Dota 2*, *Mobile Legends*), teams take turns banning and picking heroes before a match begins. Predicting the **most likely next hero pick** from the current draft state (allied picks, enemy picks, banned heroes, side, and pick step) is a high-dimensional **multi-class classification and Top-K recommendation** problem.

**PickCraft ML** implements a **game-agnostic ML pipeline** configured via `configs/default.yaml` so any MOBA ban/pick dataset can be plugged in. For this study, we train and evaluate on real-world **Honor of Kings** professional match draft data.

---

## 2. Team Members & Branch Ownership

Following the course rule (`modelname_studentID`), each member owns a dedicated branch and submits work through Pull Requests into `main`:

| Member | Student ID | GitHub | Branch | Assigned Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| Mahamuda Afroz | `0112330106` | `@Oishi106` | `logreg_0112330106` | Preprocessing, Legal-Pick Masking, **Logistic Regression** |
| Md. Rejwan (Team Lead) | `0112330133` | `@AEGON34` | `mlp_0112330133` | **Neural Network (MLP)**, Evaluation Suite, Streamlit Demo UI |
| Nusrat Ahmed Meem | `0112330259` | `@nmeem2330259-maker` | `randomforest_0112330259` | **Random Forest**, Hyperparameter Tuning & Feature Analysis |
| Md. Nizam Uddin Sakil | `011221099` | `@nizam70-ns` | `knn_011221099` | **K-Nearest Neighbors (KNN)**, EDA & Error Analysis |

---

## 3. Methodology

- **Category:** Type B — Machine Learning-Based Project (Multi-class Classification)
- **Feature Representation (`3N + 2` vector):**
  - Allied picks (binary multi-hot vector of length `N`)
  - Enemy picks (binary multi-hot vector of length `N`)
  - Banned heroes (binary multi-hot vector of length `N`)
  - Context features: `side` (Blue = `0`, Red = `1`) and `pick_step` (`1..10`)
- **Leak-Free Split:** Train/Test split (80/20) grouped strictly by `match_id` so states from the same match never appear in both sets.
- **Legal-Pick Masking:** Already picked or banned heroes are masked to probability `0.0` before renormalizing and computing Top-1, Top-3, and Top-5 predictions.
- **Models Compared:** Logistic Regression, Random Forest, KNN, and MLP Neural Network.
- **Evaluation Metrics:** Top-1 Accuracy, Top-3/Top-5 Accuracy, Macro & Weighted Precision, Recall, F1-score, and Confusion Matrix (top meta heroes).

---

## 4. Repository Structure

```text
pickcraft-ml/
├── .streamlit/
│   └── config.toml           # Warm Alabaster theme & Streamlit settings
├── configs/
│   └── default.yaml          # Game-agnostic pipeline configuration
├── data/
│   ├── raw/                  # Real public esports draft CSV datasets
│   └── processed/            # Leak-free train/test splits & hero_map.json
├── models/
│   ├── cloud_ensemble.joblib # 10.18 MB cloud bundle (LogReg + 3×MLP for 24/7 demo)
│   └── *.joblib              # Full local model binaries (gitignored; v1.0 Release)
├── results/                  # Comparison CSVs, plots, confusion matrices
├── src/
│   ├── utils.py              # Shared data loader, metrics, config helpers
│   ├── preprocess.py         # Raw CSV → (3N+2) matrices & match-grouped split
│   ├── masking.py            # Legal-Pick Masking & Top-K prediction helper
│   ├── models/
│   │   ├── logreg.py         # Logistic Regression
│   │   ├── random_forest.py  # Random Forest
│   │   ├── knn.py            # K-Nearest Neighbors
│   │   └── mlp.py            # MLP Neural Network
│   ├── evaluate.py           # Unified comparison, plots & confusion matrices
│   └── app.py                # Interactive Streamlit draft predictor UI
├── tests/
│   └── test_pipeline.py      # Automated pipeline integrity tests
├── requirements.txt
└── README.md
```

---

## 5. Setup & How to Run

```bash
pip install -r requirements.txt
python src/audit_data.py
python src/preprocess.py
python src/run_baselines.py
python src/tune_models.py
python src/evaluate.py
python src/improve_models.py
python src/role_prediction.py
python src/role_prediction_boost.py
```

Run automated pipeline integrity tests:

```bash
python tests/test_pipeline.py
```

Launch the interactive **Streamlit Live Draft Predictor** locally (uses full `213 MB` V2 Soft Ensemble including 200-tree Random Forest):

```bash
streamlit run src/app.py
```

Or try the **24/7 Cloud Demo** directly in your browser (no setup required): https://pickcraft-ml.streamlit.app  
*(Note: To stay comfortably within Streamlit Community Cloud's 1 GB free-tier RAM limit, the hosted app loads `models/cloud_ensemble.joblib` — a `10.18 MB` `LogReg + 3×MLP` ensemble. Running locally automatically uses the full `213 MB` bundle with the 200-tree Random Forest.)*

---

## 6. Dataset Source & Citations

1. **KPL BP Dataset (2019–2026)** — *Fire-Phoenixs (Liu Haoyang)*, License: `CC-BY-NC-4.0`  
   Source: https://github.com/Fire-Phoenixs/kpl-bp-dataset  
   Used files: `draft-actions.csv` (184,441 rows, 0 duplicates), `battles.csv` (11,141 battles, 2,887 `match_id` series), `heroes.json` (133 unique heroes).
2. **IKL Honor of Kings Pro Draft Pick Dataset (2025–2026)** — *AdiyatmaAdmaja (HoK-Virtual-Coach)*  
   GitHub: https://github.com/AdiyatmaAdmaja/HoK-Virtual-Coach  
   Kaggle: https://www.kaggle.com/datasets/adiyatmaadmaja/ikl-honor-of-kings-draft-pick-dataset-2025-2026  
   Used file: `hero_list.csv` (113 heroes; **111** matched KPL directly by `hero_id`, with 22 KPL-only heroes preserved using romanized display names).

**Preprocessed Dataset Summary (Leak-Free Split):**
- Complete 10-pick battles: **9,817** (**98,170** draft-pick snapshots)
- Base feature vector: **`3 × 133 + 2 = 401`** | Enriched context vector: **`435`** *(+step one-hot, verified role counts, year one-hot, ban context)*
- Train split: **78,730** samples (**2,056** unique `match_id` series)
- Test split: **19,440** samples (**514** unique `match_id` series)
- **`match_id` overlap:** **0** (zero data leakage)

---

## 7. Results & Comparative Analysis

### 7.1 Baseline Models (401 Features, Masked Legal Picks)

| Model | Top-1 Acc | Top-3 Acc | Top-5 Acc | Macro F1 | Weighted F1 | Raw Illegal Top-1 | Train (s) | Infer (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Neural Network** | **0.2074** | **0.4265** | **0.5651** | 0.1465 | **0.1955** | 1.66% | 26.14 | 0.11 |
| **Logistic Regression** | 0.2040 | 0.4198 | 0.5562 | **0.1491** | 0.1914 | **0.32%** | 56.66 | **0.06** |
| **Random Forest** | 0.1744 | 0.3496 | 0.4611 | 0.1005 | 0.1487 | 12.21% | 24.54 | 1.81 |
| **KNN (Cosine)** | 0.1386 | 0.2872 | 0.3823 | 0.0922 | 0.1288 | 17.43% | **0.04** | 26.93 |

### 7.2 Full Progression — Feature Engineering & Ensemble (Exact Same 19,440 Test Samples)

| Stage / Model | Top-1 | Top-3 | Top-5 | Top-10 | Top-15 | Top-20 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Uniform Baseline | 0.75% | 2.26% | 3.76% | 7.52% | 11.28% | 15.04% | — |
| Most-Frequent Baseline (Masked) | 4.55% | 11.16% | 17.39% | 29.10% | 38.43% | 47.79% | 0.0021 |
| Best Single Baseline (`401` feat MLP) | 20.74% | 42.65% | 56.51% | 75.62% | 85.32% | 90.61% | 0.1465 |
| Enriched LogReg (`435` feat, `alpha=1.0`) | 21.90% | 45.25% | 59.23% | 78.27% | 87.76% | 92.60% | 0.1684 |
| Enriched Random Forest (`435` feat) | 20.83% | 42.37% | 55.56% | 73.73% | 83.33% | 88.76% | 0.1373 |
| **🏆 V2 Soft Ensemble (`435` feat) — Champion** | **23.49%** | **47.88%** | **62.24%** | **81.28%** | **89.70%** | 93.88% | **0.1731** |
| V3 Super Ensemble (`+DraftRec` Prior) | 23.20% | 47.84% | 62.00% | 81.26% | 89.57% | **93.92%** | 0.1728 |

### 7.3 Bonus Experiment — 5-Class Next-Role Prediction (Verified IKL Roles)

| Model | Overall Top-1 | Late Pick (Steps 8–10) Top-1 | Overall Top-2 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest (`440` feat) | 56.04% | 72.58% | 80.10% | 0.5451 |
| Logistic Regression (`440` feat) | 54.46% | 74.93% | 79.41% | 0.5357 |
| MLP (`256, 128`) | 57.17% | 75.77% | 81.36% | 0.5616 |
| **🏆 5-Role Soft Ensemble** | **57.96%** | **76.56%** | **82.01%** | **0.5702** |

### 7.4 Key Findings
- **Legal-Pick Masking is critical:** Raw KNN picks illegal (already banned/picked) heroes **17.43%–19.48%** of the time and Random Forest **11.56%–12.21%**; masking reduces violations to **0.00%** across all models.
- **Context features drive major gains:** Adding `pick_step` one-hot, verified role counts, and tournament era jumped Random Forest Top-5 by **+9.45%** (`46.11% → 55.56%`) and lifted our champion V2 Soft Ensemble to **62.24% Top-5** and **89.70% Top-15**.
- **2024 meta shift captured empirically:** Model accuracy dips cleanly in **2024** (8-ban → 10-ban format change) and rebounds in 2025–2026 (`results/eval_year_accuracy.png`).
- **Confusion matrices & error analysis:** Synergy-dependent supports like **Master Luban** reach **84%–91% recall** (`results/confusion_matrices/cm_all_4_models.png`), while role-equivalent supports (e.g., *Taiyi Zhenren* vs *Zhang Fei*) account for natural substitution errors.

---

## 8. Links

- **Live Web Demo (24/7 Streamlit Cloud):** https://pickcraft-ml.streamlit.app
- **Full Model Bundle Release (`v1.0`, `213 MB`):** https://github.com/Oishi106/pickcraft-ml/releases/tag/v1.0
- **Project Report (PDF):** *Pending*
- **Demonstration Video (3–5 min):** *Pending*
