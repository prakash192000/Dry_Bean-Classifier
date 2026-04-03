"""
train_model.py
Run this script ONCE before launching the Streamlit app.
It trains the Random Forest model and saves all required files.

Usage:
    python train_model.py
"""

import pandas as pd
import numpy as np
import pickle, json, warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score,
                              classification_report, confusion_matrix)

print("=" * 55)
print("  Dry Bean Classifier — Model Training")
print("=" * 55)

# ── 1. Load Data ─────────────────────────────────────────────────
print("\n[1/6] Loading dataset...")
df = pd.read_excel("Beans_Multiclass_Classification.xlsx")
print(f"      Shape: {df.shape} | Classes: {df['Class'].nunique()}")

# ── 2. Outlier Capping (IQR Winsorisation) ───────────────────────
print("[2/6] Treating outliers (IQR capping)...")
numeric_cols = df.drop("Class", axis=1).columns
df_clean = df.copy()
for col in numeric_cols:
    Q1, Q3 = df_clean[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    df_clean[col] = df_clean[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

# ── 3. Log Transform Skewed Features ────────────────────────────
print("[3/6] Transforming skewed features...")
skew = df_clean[numeric_cols].skew()
high_skew = skew[abs(skew) > 1].index.tolist()
print(f"      High-skew features (|skew|>1): {high_skew}")
for col in high_skew:
    df_clean[col] = np.log1p(df_clean[col])

# ── 4. Encode & Split ────────────────────────────────────────────
print("[4/6] Encoding target & splitting data...")
le = LabelEncoder()
df_clean["Class_enc"] = le.fit_transform(df_clean["Class"])

X = df_clean.drop(["Class", "Class_enc"], axis=1)
y = df_clean["Class_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"      Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── 5. Scale ─────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 6. Train Model ───────────────────────────────────────────────
print("[5/6] Training Random Forest (200 trees)...")
model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_s, y_train)

train_acc = accuracy_score(y_train, model.predict(X_train_s))
test_acc  = accuracy_score(y_test,  model.predict(X_test_s))
test_f1   = f1_score(y_test, model.predict(X_test_s), average="weighted")
print(f"      Train Accuracy : {train_acc*100:.2f}%")
print(f"      Test  Accuracy : {test_acc*100:.2f}%")
print(f"      Weighted F1    : {test_f1:.4f}")

report = classification_report(
    y_test, model.predict(X_test_s),
    target_names=le.classes_, output_dict=True
)
cm = confusion_matrix(y_test, model.predict(X_test_s))
feat_imp = pd.Series(model.feature_importances_,
                     index=X.columns).sort_values(ascending=False)

# ── 7. Save Artifacts ────────────────────────────────────────────
print("[6/6] Saving model artifacts...")

with open("best_rf_model.pkl",  "wb") as f: pickle.dump(model,  f)
with open("scaler.pkl",         "wb") as f: pickle.dump(scaler, f)
with open("label_encoder.pkl",  "wb") as f: pickle.dump(le,     f)

json.dump(list(X.columns),   open("feature_names.json",      "w"))
json.dump(high_skew,          open("high_skew_features.json", "w"))

metrics = {
    "train_acc": train_acc,
    "test_acc" : test_acc,
    "test_f1"  : test_f1,
    "report"   : report,
    "cm"       : cm.tolist(),
    "feat_imp" : feat_imp.to_dict(),
    "classes"  : list(le.classes_)
}
json.dump(metrics, open("model_metrics.json", "w"))

print("\n  Files saved:")
print("    ✅  best_rf_model.pkl")
print("    ✅  scaler.pkl")
print("    ✅  label_encoder.pkl")
print("    ✅  feature_names.json")
print("    ✅  high_skew_features.json")
print("    ✅  model_metrics.json")

print("\n" + "=" * 55)
print("  Done! Now run:  streamlit run app.py")
print("=" * 55)
