# 🫘 Dry Bean Multiclass Classification — Streamlit App

## 📁 Files You Need (All in Same Folder)

```
your-folder/
├── app.py                                   ← Streamlit app
├── train_model.py                           ← Run once to generate model files
├── Beans_Multiclass_Classification.xlsx     ← Dataset
├── requirements.txt                         ← Python dependencies
├── README.md
│
│   (generated after running train_model.py)
├── best_rf_model.pkl
├── scaler.pkl
├── label_encoder.pkl
├── feature_names.json
├── high_skew_features.json
└── model_metrics.json
```

---

## 🚀 Local Setup (Step by Step)

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train & save the model (run once)
```bash
python train_model.py
```
This creates the 6 model files (`.pkl` and `.json`). You only need to do this once.

### Step 3 — Launch the app
```bash
streamlit run app.py
```
Opens at: `http://localhost:8501`

---

## ☁️ Deploy on Streamlit Community Cloud (Free)

### Step 1 — Push ALL files to GitHub
```bash
git init
git add .
git commit -m "Dry Bean Classifier"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

> ⚠️ Make sure the 6 generated files (`best_rf_model.pkl`, `scaler.pkl`, etc.)
> are committed too — Streamlit Cloud cannot run `train_model.py` for you.

### Step 2 — Deploy
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repo → Main file: `app.py`
5. Click **"Deploy!"**

---

## 📦 requirements.txt
```
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
imbalanced-learn>=0.11.0
openpyxl>=3.1.0
scipy>=1.10.0
```

---

## 🖥️ App Pages

| Page | What it shows |
|------|---------------|
| 🏠 Predict | Enter bean measurements → get predicted bean type + probabilities |
| 📊 Explore Data | Class distribution, histograms, boxplots, correlation heatmap |
| 📈 Model Results | Accuracy, F1, confusion matrix, feature importance |
| ℹ️ About | Dataset info, attribute descriptions, business context |

---

## 🤖 Model Details

| Item | Value |
|------|-------|
| Algorithm | Random Forest |
| n_estimators | 200 |
| Train Accuracy | ~100% |
| Test Accuracy | ~92% |
| Weighted F1 | ~0.92 |
| Preprocessing | IQR capping → Log1p → StandardScaler |
| Classes | 7 (SEKER, BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SIRA) |

---

## ❗ Troubleshooting

| Problem | Fix |
|---------|-----|
| "Missing required files" error | Run `python train_model.py` first |
| Excel file not found | Make sure `.xlsx` is in same folder as `app.py` |
| Slow startup | First load caches the model — subsequent interactions are fast |
| Port in use | `streamlit run app.py --server.port 8502` |
