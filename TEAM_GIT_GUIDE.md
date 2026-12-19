# Team Git Workflow Guide — PickCraft ML

CSE 3812 rule: **Every member must work on their own branch (`modelname_studentID`), make meaningful commits, and merge via Pull Request (PR) into `main`.**

Repository: `https://github.com/Oishi106/pickcraft-ml`

---

## 1. Accept Collaborator Invitation First

If clicking **"View invitation"** in Gmail shows **404 Page not found**:
1. You are either **signed out** of GitHub in that browser window, OR signed in to a **different** GitHub account.
2. Click **Sign in** in the top-right corner and sign in to your exact invited GitHub account (`AEGON34`, `nmeem2330259-maker`, or `nizam70-ns`).
3. Re-open the invitation email link (or visit `https://github.com/Oishi106/pickcraft-ml/invitations`) and click **Accept invitation**.

---

## 2. Branch & File Ownership

| Member | Student ID | GitHub | Branch Name | Owned Files |
| :--- | :--- | :--- | :--- | :--- |
| Mahamuda Afroz | `0112330106` | `Oishi106` | `logreg_0112330106` | `configs/default.yaml`, `src/utils.py`, `src/audit_data.py`, `src/preprocess.py`, `src/masking.py`, `src/models/logreg.py` |
| Md. Rejwan | `0112330133` | `AEGON34` | `mlp_0112330133` | `src/models/mlp.py`, `src/evaluate.py`, `src/app.py` |
| Nusrat Ahmed Meem | `0112330259` | `nmeem2330259-maker` | `randomforest_0112330259` | `src/models/random_forest.py` (+ tuning & feature importance) |
| Md. Nizam Uddin Sakil | `011221099` | `nizam70-ns` | `knn_011221099` | `src/models/knn.py` (+ EDA & error analysis) |

---

## 3. Commands for Each Member

Clone once:
```bash
git clone https://github.com/Oishi106/pickcraft-ml.git
cd pickcraft-ml
```

### Mahamuda Afroz (`logreg_0112330106`)
```bash
git checkout -b logreg_0112330106
git add src/preprocess.py src/masking.py src/models/logreg.py
git commit -m "Add leak-free preprocessing, legal-pick masking, and Logistic Regression baseline"
git push -u origin logreg_0112330106
```

### Nusrat Ahmed Meem (`randomforest_0112330259`)
```bash
git checkout -b randomforest_0112330259
git add src/models/random_forest.py
git commit -m "Add Random Forest baseline classifier for next-pick draft prediction"
git push -u origin randomforest_0112330259
```

### Md. Nizam Uddin Sakil (`knn_011221099`)
```bash
git checkout -b knn_011221099
git add src/models/knn.py
git commit -m "Add cosine-distance KNN baseline classifier for next-pick draft prediction"
git push -u origin knn_011221099
```

### Md. Rejwan (`mlp_0112330133`)
```bash
git checkout -b mlp_0112330133
git add src/models/mlp.py
git commit -m "Add MLP neural network baseline classifier for next-pick draft prediction"
git push -u origin mlp_0112330133
```

---

## 4. Merge via Pull Request (PR)

1. Go to `https://github.com/Oishi106/pickcraft-ml`
2. Click **Compare & pull request** for your pushed branch
3. Write a brief summary of what you added/changed
4. Review and click **Merge pull request** into `main`
5. Before your viva, make sure you can explain every line of the code in your assigned files!
