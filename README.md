# PickCraft ML

**A Game-Agnostic Machine Learning Framework for Next-Pick Draft Prediction in Esports**

CSE 3812: Artificial Intelligence Laboratory — Fall 2026 (Section F)  
Course Instructor: Md. Tamim Iqbal  
Repository: https://github.com/Oishi106/pickcraft-ml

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
├── configs/
│   └── default.yaml          # Game-agnostic pipeline configuration
├── data/
│   ├── raw/                  # Real public esports draft CSV datasets
│   └── processed/            # Leak-free train/test splits & hero_map.json
├── models/                   # Saved trained model binaries (gitignored)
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
```

Run an individual model standalone:

```bash
python src/models/logreg.py
python src/models/random_forest.py
python src/models/knn.py
python src/models/mlp.py
```

---

## 6. Dataset Source & Citations

1. **KPL BP Dataset (2019–2026)** — *Fire-Phoenixs (Liu Haoyang)*, License: `CC-BY-NC-4.0`  
   Source: https://github.com/Fire-Phoenixs/kpl-bp-dataset  
   Used files: `draft-actions.csv` (184,441 rows, 0 duplicates), `battles.csv` (11,141 battles, 2,887 `match_id` series), `heroes.json` (133 unique heroes).
2. **IKL Honor of Kings Pro Draft Pick Dataset (2025–2026)** — *AdiyatmaAdmaja (HoK-Virtual-Coach)*  
   Source: https://github.com/AdiyatmaAdmaja/HoK-Virtual-Coach  
   Used file: `hero_list.csv` (113 heroes; **111** matched KPL directly by `hero_id`, with the remaining 22 KPL-only heroes given romanized display labels).

**Preprocessed Dataset Summary (Leak-Free Split):**
- Complete 10-pick battles: **9,817** (**98,170** draft-pick snapshots)
- Feature vector dimension: **`3 × 133 + 2 = 401`**
- Train split: **78,730** samples (**2,056** unique `match_id` series)
- Test split: **19,440** samples (**514** unique `match_id` series)
- **`match_id` overlap:** **0** (zero data leakage)

---

## 7. Results & Analysis (Baseline — 40% Milestone)

All 4 models were evaluated on the exact same match-grouped test set (`19,440` states, `133` hero classes) using **Legal-Pick Masking**:

| Model | Top-1 Acc | Top-3 Acc | Top-5 Acc | Macro F1 | Weighted F1 | Raw Illegal Top-1 | Train (s) | Infer (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Neural Network** | **0.2074** | **0.4265** | **0.5651** | 0.1465 | **0.1955** | 1.66% | 31.42 | 0.15 |
| **Logistic Regression** | 0.2040 | 0.4198 | 0.5562 | **0.1491** | 0.1914 | **0.32%** | 56.20 | **0.08** |
| **Random Forest** | 0.1744 | 0.3496 | 0.4611 | 0.1005 | 0.1487 | 12.21% | 22.37 | 3.16 |
| **KNN (Cosine)** | 0.1386 | 0.2872 | 0.3823 | 0.0922 | 0.1288 | 17.43% | **0.03** | 31.92 |

Key initial takeaways (random Top-5 baseline across 133 heroes ≈ 3.76%):
- **Legal-Pick Masking is essential:** Without masking, KNN proposes an already banned/picked hero **17.43%** of the time and Random Forest **12.21%** of the time; masking reduces illegal predictions to **0.00%** across all models.
- **MLP & Logistic Regression dominate high-dimensional sparse draft vectors**, capturing multi-hero context simultaneously while running inference in **< 0.2 seconds** for 19,440 test states.
- Full hyperparameter tuning, confusion matrices, pick-step (1–10) error analysis, and interactive Streamlit demo are scheduled in Steps 6–8.

---

## 8. Links

- **Project Report (PDF):** *Pending*
- **Demonstration Video (3–5 min):** *Pending*
