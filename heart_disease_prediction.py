"""
Heart Disease Prediction using Machine Learning
Course : Machine Learning (CS3002)
Models : Logistic Regression and Random Forest (both from the course handout)

HOW TO RUN
    pip install pandas numpy scikit-learn matplotlib
    python heart_disease_prediction.py
Keep 'cleaned_merged_heart_dataset.csv' in the same folder as this file.
All graphs and the results table are saved in the 'outputs' folder.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures to files (works on any system)
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)
SEED = 42

# ---------------------------------------------------------------- 1. LOAD DATA
df = pd.read_csv(os.path.join(BASE, "cleaned_merged_heart_dataset.csv"))
print("=" * 60)
print("1. DATASET")
print("=" * 60)
print("Original shape        :", df.shape)
print("Missing values        :", int(df.isna().sum().sum()))
dups = int(df.duplicated().sum())
print("Duplicate rows        :", dups)

# The file is a merge of several sources, so many rows are exact copies.
# If copies land in both train and test sets, the test score is inflated
# (data leakage). So we remove duplicates before splitting.
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after de-dup    :", df.shape)
print("Class counts (0=no disease, 1=disease):")
print(df["target"].value_counts().to_string())

X = df.drop(columns="target")
y = df["target"]

# ------------------------------------------------------------ 2. EDA GRAPHS
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
y.value_counts().sort_index().plot(kind="bar", ax=ax[0], color=["#4c9be8", "#e8604c"])
ax[0].set_xticklabels(["No disease (0)", "Disease (1)"], rotation=0)
ax[0].set_title("Class distribution"); ax[0].set_ylabel("Patients")
df.boxplot(column="age", by="target", ax=ax[1])
ax[1].set_title("Age vs target"); ax[1].set_xlabel("target"); ax[1].set_ylabel("age")
plt.suptitle(""); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_eda.png"), dpi=150); plt.close()

plt.figure(figsize=(7, 6))
corr = df.corr()
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.colorbar(); plt.title("Correlation heatmap"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_correlation.png"), dpi=150); plt.close()

# ------------------------------------------------------- 3. TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
print("\nTrain size:", len(X_train), "| Test size:", len(X_test))

# ------------------------------------------------------------- 4. THE MODELS
models = {
    # scaling is needed for Logistic Regression, so it is inside a pipeline
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=SEED),
}

# ----------------------------------- 5. 5-FOLD CROSS VALIDATION (on train set)
print("\n" + "=" * 60)
print("2. 5-FOLD CROSS-VALIDATION (training data)")
print("=" * 60)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    cv_results[name] = scores
    print(f"{name:20s} mean = {scores.mean():.4f}  std = {scores.std():.4f}")

# ------------------------------------------------- 6. TRAIN + TEST EVALUATION
print("\n" + "=" * 60)
print("3. TEST SET RESULTS")
print("=" * 60)
rows, roc_data, cms = [], {}, {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "CV Accuracy": round(cv_results[name].mean(), 4),
        "Test Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1-score": round(f1_score(y_test, pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, prob), 4)})
    roc_data[name] = roc_curve(y_test, prob)
    cms[name] = confusion_matrix(y_test, pred)
    print(f"\n{name}\nConfusion matrix [[TN FP],[FN TP]]:\n{cms[name]}")

results = pd.DataFrame(rows)
print("\n" + results.to_string(index=False))
results.to_csv(os.path.join(OUT, "results_table.csv"), index=False)

# --------------------------------------------------------------- 7. FIGURES
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (name, cm) in zip(ax, cms.items()):
    a.imshow(cm, cmap="Blues")
    a.set_title(name); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
    a.set_xticks([0, 1]); a.set_yticks([0, 1])
    for i in range(2):
        for j in range(2):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_confusion_matrices.png"), dpi=150); plt.close()

plt.figure(figsize=(6, 5))
for name, (fpr, tpr, _) in roc_data.items():
    auc = results.loc[results.Model == name, "ROC-AUC"].values[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC curves"); plt.legend(loc="lower right"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_roc.png"), dpi=150); plt.close()

# Feature importance: Random Forest importance and Logistic Regression coefficients
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
lr_coef = pd.Series(models["Logistic Regression"].named_steps["clf"].coef_[0],
                    index=X.columns).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
imp.plot(kind="barh", ax=ax[0], color="#4c9be8"); ax[0].set_title("Random Forest importance")
lr_coef.plot(kind="barh", ax=ax[1], color="#e8604c"); ax[1].set_title("Logistic Regression coefficients")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig5_feature_importance.png"), dpi=150); plt.close()

print("\nTop 5 features (Random Forest):")
print(imp.sort_values(ascending=False).head(5).round(4).to_string())

# ------------------------------------------------ 8. PREDICT FOR ONE NEW PATIENT
print("\n" + "=" * 60)
print("4. SAMPLE PREDICTION")
print("=" * 60)
# Take one real patient of each class from the test set and show what the models say
for label in (1, 0):
    patient = X_test[y_test == label].iloc[[0]]
    print("\nPatient details:", patient.iloc[0].to_dict())
    print("Actual label    :", "HEART DISEASE" if label == 1 else "NO DISEASE")
    for name, model in models.items():
        p = model.predict_proba(patient)[0, 1]
        print(f"  {name:20s}: risk = {p*100:.1f}%  ->",
              "HEART DISEASE LIKELY" if p >= 0.5 else "LOW RISK")

print("\nDone. Graphs saved in:", OUT)