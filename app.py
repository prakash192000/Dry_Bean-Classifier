"""
Dry Bean Type Classifier — Streamlit App
Uses pre-trained model files (no re-training on startup).
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle, json, os, warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🫘 Dry Bean Classifier",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(90deg, #2e7d32, #66bb6a);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .pred-box {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border: 2px solid #2e7d32; border-radius: 14px;
        padding: 24px; text-align: center; margin-top: 10px;
    }
    .pred-label { font-size: 2.2rem; font-weight: 900; color: #1b5e20; }
    .conf-text  { font-size: 1rem; color: #388e3c; margin-top: 6px; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────
# Load pre-trained artifacts
# ──────────────────────────────────────────────────────────────────
REQUIRED_FILES = [
    "best_rf_model.pkl", "scaler.pkl", "label_encoder.pkl",
    "feature_names.json", "high_skew_features.json",
    "model_metrics.json", "Beans_Multiclass_Classification.xlsx"
]

missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
if missing:
    st.error(f"❌ Missing required files: {missing}")
    st.info("Make sure all files are in the same folder as app.py. Run `python train_model.py` first if model files are missing.")
    st.stop()

@st.cache_resource
def load_artifacts():
    with open("best_rf_model.pkl",   "rb") as f: model  = pickle.load(f)
    with open("scaler.pkl",          "rb") as f: scaler = pickle.load(f)
    with open("label_encoder.pkl",   "rb") as f: le     = pickle.load(f)
    features   = json.load(open("feature_names.json"))
    high_skew  = json.load(open("high_skew_features.json"))
    metrics    = json.load(open("model_metrics.json"))
    df         = pd.read_excel("Beans_Multiclass_Classification.xlsx")
    return model, scaler, le, features, high_skew, metrics, df

model, scaler, le, features, high_skew, metrics, df_raw = load_artifacts()

BEAN_INFO = {
    "SEKER"   : "Small, oval-shaped white bean. Common in Turkish cuisine.",
    "BARBUNYA": "Speckled kidney bean with red/pink markings. Rich, creamy flavour.",
    "BOMBAY"  : "Large, black bean with thick skin. Popular in Indian dishes.",
    "CALI"    : "Medium-sized white/cream bean. Slightly flattened and firm.",
    "DERMASON": "Small white bean. Very common in Turkish & Mediterranean cooking.",
    "HOROZ"   : "Medium-sized, slightly curved bean with light-coloured seed coat.",
    "SIRA"    : "Yellowish-white bean. Used widely in stews and salads."
}

BEAN_EMOJI = {
    "SEKER":"🤍","BARBUNYA":"🔴","BOMBAY":"⚫",
    "CALI":"🫘","DERMASON":"⚪","HOROZ":"🟤","SIRA":"🟡"
}

# ──────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────
st.sidebar.title("🫘 Dry Bean Classifier")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to",
    ["🏠 Predict", "📊 Explore Data", "📈 Model Results", "ℹ️ About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Model:** Random Forest  \n"
    f"**Test Accuracy:** {metrics['test_acc']*100:.2f}%  \n"
    f"**F1 Score:** {metrics['test_f1']:.4f}"
)

# ──────────────────────────────────────────────────────────────────
# PAGE 1 – Predict
# ──────────────────────────────────────────────────────────────────
if page == "🏠 Predict":
    st.markdown('<p class="main-title">🫘 Dry Bean Type Classifier</p>', unsafe_allow_html=True)
    st.markdown("Enter the **physical measurements** of a bean below and click **Predict**.")
    st.markdown("---")

    defaults = {col: float(df_raw[col].median()) for col in features}
    ranges   = {col: (float(df_raw[col].min()), float(df_raw[col].max())) for col in features}

    feature_labels = {
        "Area"           : "Area (pixels)",
        "Perimeter"      : "Perimeter",
        "MajorAxisLength": "Major Axis Length",
        "MinorAxisLength": "Minor Axis Length",
        "AspectRation"   : "Aspect Ratio",
        "Eccentricity"   : "Eccentricity",
        "ConvexArea"     : "Convex Area",
        "EquivDiameter"  : "Equivalent Diameter",
        "Extent"         : "Extent",
        "Solidity"       : "Solidity",
        "roundness"      : "Roundness",
        "Compactness"    : "Compactness",
        "ShapeFactor1"   : "Shape Factor 1",
        "ShapeFactor2"   : "Shape Factor 2",
        "ShapeFactor3"   : "Shape Factor 3",
        "ShapeFactor4"   : "Shape Factor 4",
    }

    cols = st.columns(4)
    inputs = {}
    for i, feat in enumerate(features):
        lo, hi = ranges[feat]
        label  = feature_labels.get(feat, feat)
        inputs[feat] = cols[i % 4].number_input(
            label,
            min_value=lo,
            max_value=hi,
            value=defaults[feat],
            format="%.5f",
            key=feat
        )

    st.markdown("")
    predict_btn = st.button("🔍  Predict Bean Type", type="primary", use_container_width=True)

    if predict_btn:
        sample = pd.DataFrame([[inputs[f] for f in features]], columns=features)
        for col in high_skew:
            if col in sample.columns:
                sample[col] = np.log1p(sample[col])

        scaled    = scaler.transform(sample)
        pred_enc  = model.predict(scaled)[0]
        pred_name = le.inverse_transform([pred_enc])[0]
        proba     = model.predict_proba(scaled)[0]
        confidence = max(proba) * 100

        st.markdown("---")
        left, right = st.columns([1, 1])

        with left:
            emoji = BEAN_EMOJI.get(pred_name, "🫘")
            st.markdown(f"""
            <div class="pred-box">
                <div style="font-size:3rem;">{emoji}</div>
                <div style="font-size:0.9rem;color:#555;margin-top:6px;">Predicted Bean Type</div>
                <div class="pred-label">{pred_name}</div>
                <div class="conf-text">Confidence: {confidence:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("")
            if pred_name in BEAN_INFO:
                st.success(f"**About {pred_name}:** {BEAN_INFO[pred_name]}")

        with right:
            st.markdown("#### Class Probabilities")
            prob_df = pd.DataFrame({
                "Bean"       : le.classes_,
                "Probability": proba
            }).sort_values("Probability", ascending=True)

            fig, ax = plt.subplots(figsize=(6, 4))
            bar_colors = ["#2e7d32" if c == pred_name else "#b0bec5"
                          for c in prob_df["Bean"]]
            bars = ax.barh(prob_df["Bean"], prob_df["Probability"],
                           color=bar_colors, height=0.6)
            ax.set_xlim(0, 1.05)
            ax.set_xlabel("Probability", fontsize=10)
            ax.set_title("Prediction Probabilities", fontweight="bold", fontsize=11)
            ax.spines[['top','right']].set_visible(False)
            for bar, val in zip(bars, prob_df["Probability"]):
                ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                        f"{val:.3f}", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

# ──────────────────────────────────────────────────────────────────
# PAGE 2 – Explore Data
# ──────────────────────────────────────────────────────────────────
elif page == "📊 Explore Data":
    st.title("📊 Dataset Explorer")
    st.markdown(f"**{df_raw.shape[0]:,} samples** | **{df_raw.shape[1]-1} features** | **7 bean classes**")
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Class Distribution", "Feature Distributions",
        "Boxplots by Class", "Correlation Heatmap"
    ])

    with tab1:
        cc = df_raw["Class"].value_counts()
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        palette = sns.color_palette("Set2", len(cc))
        axes[0].bar(cc.index, cc.values, color=palette, edgecolor="white")
        axes[0].set_title("Bean Class Count", fontweight="bold")
        axes[0].set_ylabel("Count")
        for i, v in enumerate(cc.values):
            axes[0].text(i, v+30, str(v), ha="center", fontweight="bold", fontsize=9)
        plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=30, ha="right")
        axes[1].pie(cc.values, labels=cc.index, autopct="%1.1f%%",
                    colors=palette, startangle=140)
        axes[1].set_title("Class Share (%)", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig); plt.close()
        st.dataframe(cc.rename("Count").reset_index().rename(columns={"index":"Class"}),
                     use_container_width=True)

    with tab2:
        feat_sel = st.selectbox("Select feature", features, key="hist_feat")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].hist(df_raw[feat_sel], bins=45, color="steelblue",
                     edgecolor="white", alpha=0.85)
        axes[0].set_title(f"{feat_sel} — Histogram", fontweight="bold")
        axes[0].set_xlabel(feat_sel); axes[0].set_ylabel("Frequency")
        axes[0].axvline(df_raw[feat_sel].mean(),   color="red",    linestyle="--", label="Mean")
        axes[0].axvline(df_raw[feat_sel].median(), color="orange", linestyle="--", label="Median")
        axes[0].legend()
        axes[1].boxplot(df_raw[feat_sel].dropna(), vert=True, patch_artist=True,
                        boxprops=dict(facecolor="#b2dfdb"))
        axes[1].set_title(f"{feat_sel} — Boxplot", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig); plt.close()
        st.markdown(
            f"**Mean:** {df_raw[feat_sel].mean():.4f} | "
            f"**Std:** {df_raw[feat_sel].std():.4f} | "
            f"**Skewness:** {df_raw[feat_sel].skew():.4f}"
        )

    with tab3:
        feat_box = st.selectbox("Select feature", features, key="box_feat")
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.boxplot(data=df_raw, x="Class", y=feat_box, palette="Set2", ax=ax)
        ax.set_title(f"{feat_box} by Bean Class", fontweight="bold")
        ax.set_xlabel("Bean Class")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab4:
        corr = df_raw.drop("Class", axis=1).corr()
        fig, ax = plt.subplots(figsize=(13, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                    cmap="coolwarm", linewidths=0.4,
                    vmin=-1, vmax=1, annot_kws={"size": 7}, ax=ax)
        ax.set_title("Feature Correlation Heatmap", fontweight="bold", fontsize=13)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ──────────────────────────────────────────────────────────────────
# PAGE 3 – Model Results
# ──────────────────────────────────────────────────────────────────
elif page == "📈 Model Results":
    st.title("📈 Model Performance")
    st.markdown("**Algorithm:** Random Forest Classifier  |  **Train/Test Split:** 80/20 stratified")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    c1.metric("🎯 Train Accuracy", f"{metrics['train_acc']*100:.2f}%")
    c2.metric("✅ Test Accuracy",  f"{metrics['test_acc']*100:.2f}%")
    c3.metric("📊 Weighted F1",    f"{metrics['test_f1']:.4f}")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs([
        "Classification Report", "Confusion Matrix", "Feature Importance"
    ])

    with tab1:
        report = metrics["report"]
        rows = []
        for cls in metrics["classes"]:
            r = report[cls]
            rows.append({
                "Class"    : cls,
                "Precision": round(r["precision"], 4),
                "Recall"   : round(r["recall"],    4),
                "F1-Score" : round(r["f1-score"],  4),
                "Support"  : int(r["support"])
            })
        rep_df = pd.DataFrame(rows)
        st.dataframe(rep_df.set_index("Class"), use_container_width=True)

        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(rows)); w = 0.25
        ax.bar(x - w, rep_df["Precision"], w, label="Precision", color="#42a5f5")
        ax.bar(x,     rep_df["Recall"],    w, label="Recall",    color="#66bb6a")
        ax.bar(x + w, rep_df["F1-Score"],  w, label="F1-Score",  color="#ffa726")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics["classes"], rotation=30, ha="right")
        ax.set_ylim(0.7, 1.02); ax.legend()
        ax.set_title("Precision / Recall / F1 per Class", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab2:
        cm = np.array(metrics["cm"])
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=metrics["classes"],
                    yticklabels=metrics["classes"], ax=ax)
        ax.set_title("Confusion Matrix — Random Forest", fontsize=13, fontweight="bold")
        ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab3:
        fi = pd.Series(metrics["feat_imp"]).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = sns.color_palette("viridis", len(fi))
        ax.barh(fi.index, fi.values, color=colors)
        ax.set_title("Feature Importance — Random Forest", fontweight="bold")
        ax.set_xlabel("Importance Score")
        ax.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        top3 = list(pd.Series(metrics["feat_imp"]).sort_values(ascending=False).head(3).index)
        st.info(f"**Top 3 most important features:** `{top3[0]}` › `{top3[1]}` › `{top3[2]}`")

# ──────────────────────────────────────────────────────────────────
# PAGE 4 – About
# ──────────────────────────────────────────────────────────────────
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    st.markdown("""
## 🎯 Objective
An agriculture company wants to **automate dry bean classification** using AI,
to reduce labour costs and improve consistency.

## 📊 Dataset
- **Samples:** 13,611 beans
- **Features:** 16 numerical physical measurements
- **Target:** 7 bean varieties: SEKER, BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SIRA
- **Source:** Computer vision / camera-based quality control systems

## 🗂️ Attribute Information
| Feature | Description |
|---------|-------------|
| Area | Pixels within bean boundary |
| Perimeter | Length of the bean border |
| MajorAxisLength | Longest line through the bean |
| MinorAxisLength | Perpendicular to major axis |
| AspectRation | Ratio of Major to Minor axis |
| Eccentricity | Ellipse eccentricity |
| ConvexArea | Pixels in smallest convex polygon |
| EquivDiameter | Diameter of circle with same area |
| Extent | Bean pixels / bounding box |
| Solidity | Convex hull ratio |
| roundness | (4π·Area) / Perimeter² |
| Compactness | EquivDiameter / MajorAxisLength |
| ShapeFactor1–4 | Shape descriptors |
| **Class** | **Target variable** |

## 🤖 Model Pipeline
1. IQR outlier capping
2. Log1p transform on skewed features
3. StandardScaler normalisation
4. Random Forest (200 trees)
""")
    for name, desc in BEAN_INFO.items():
        emoji = BEAN_EMOJI.get(name, "")
        st.markdown(f"**{emoji} {name}** — {desc}")

# ──────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("Dry Bean Multiclass Classification\nMini Project | Random Forest")
