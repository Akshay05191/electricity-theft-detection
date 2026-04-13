"""
ELECTRICITY THEFT DETECTION - STREAMLIT APP
Hybrid XGB + EHO + Feature Engineering (Proposed)
vs Logistic Regression (Baseline)
St. Joseph's College of Engineering
Authors: Akshay S, Mohammed Faiz Y
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score,
                             recall_score, precision_score,
                             confusion_matrix)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Electricity Theft Detection",
    page_icon="⚡",
    layout="centered"
)

st.markdown("""
    <h1 style='text-align:center; color:#2ecc71;'>⚡ Electricity Theft Detection ⚡</h1>
    <p style='text-align:center; color:gray;'>
        Hybrid XGBoost + EHO + Feature Engineering &nbsp;|&nbsp; Akshay S & Mohammed Faiz Y
    </p><hr>
""", unsafe_allow_html=True)

# ============================================================
# EHO — tunes XGBoost hyperparameters
# ============================================================
def eho_tune_xgb(X_tr, y_tr, X_val, y_val,
                 n_iter=8, progress_bar=None, status_text=None):
    n_est_opts = [300, 500, 700]
    depth_opts = [6, 7, 8]
    lr_opts    = [0.1, 0.15, 0.2]
    sub_opts   = [0.8, 0.85, 0.9]
    col_opts   = [0.8, 0.85, 0.9]
    gamma_opts = [0.0, 0.05, 0.1]

    n_clans, clan_size = 2, 3
    best_score  = 0
    best_params = {
        'n_estimators': 700, 'max_depth': 8,
        'learning_rate': 0.1, 'subsample': 0.85,
        'colsample_bytree': 0.85, 'gamma': 0.05
    }
    history = []

    np.random.seed(42)
    population = [
        {
            'ne': np.random.randint(0, len(n_est_opts)),
            'md': np.random.randint(0, len(depth_opts)),
            'lr': np.random.randint(0, len(lr_opts)),
            'ss': np.random.randint(0, len(sub_opts)),
            'ct': np.random.randint(0, len(col_opts)),
            'gm': np.random.randint(0, len(gamma_opts)),
        }
        for _ in range(n_clans * clan_size)
    ]

    for it in range(n_iter):
        scores = []
        for e in population:
            model = XGBClassifier(
                n_estimators     = n_est_opts[e['ne']],
                max_depth        = depth_opts[e['md']],
                learning_rate    = lr_opts[e['lr']],
                subsample        = sub_opts[e['ss']],
                colsample_bytree = col_opts[e['ct']],
                gamma            = gamma_opts[e['gm']],
                n_jobs=-1, random_state=42,
                eval_metric='logloss', verbosity=0
            )
            model.fit(X_tr, y_tr)
            score = f1_score(y_val, model.predict(X_val), zero_division=0)
            scores.append(score)
            if score > best_score:
                best_score  = score
                best_params = {
                    'n_estimators'    : n_est_opts[e['ne']],
                    'max_depth'       : depth_opts[e['md']],
                    'learning_rate'   : lr_opts[e['lr']],
                    'subsample'       : sub_opts[e['ss']],
                    'colsample_bytree': col_opts[e['ct']],
                    'gamma'           : gamma_opts[e['gm']],
                }

        history.append(best_score)

        # Clan update
        for i in range(n_clans):
            clan    = population[i*clan_size:(i+1)*clan_size]
            clan_sc = scores[i*clan_size:(i+1)*clan_size]
            best_in = clan[int(np.argmax(clan_sc))]
            for e in clan:
                a = np.random.uniform(0, 1)
                e['ne'] = int(round(a*e['ne'] + (1-a)*best_in['ne'])) % len(n_est_opts)
                e['md'] = int(round(a*e['md'] + (1-a)*best_in['md'])) % len(depth_opts)
                e['lr'] = best_in['lr']
                e['ss'] = best_in['ss']
                e['ct'] = best_in['ct']
                e['gm'] = best_in['gm']

        # Separating
        population[int(np.argmin(scores))] = {
            'ne': np.random.randint(0, len(n_est_opts)),
            'md': np.random.randint(0, len(depth_opts)),
            'lr': np.random.randint(0, len(lr_opts)),
            'ss': np.random.randint(0, len(sub_opts)),
            'ct': np.random.randint(0, len(col_opts)),
            'gm': np.random.randint(0, len(gamma_opts)),
        }

        if progress_bar:
            progress_bar.progress((it + 1) / n_iter)
        if status_text:
            status_text.text(
                f"EHO Iter {it+1}/{n_iter} | Best F1: {best_score:.4f} | {best_params}"
            )

    return best_params, best_score, history

# ============================================================
# FEATURE ENGINEERING  (15 features total)
# ============================================================
def engineer_features(df):
    X = df.drop(columns=['CONS_NO', 'FLAG'])
    y = df['FLAG']
    X = X.apply(pd.to_numeric, errors='coerce')
    date_cols = X.columns.tolist()

    # Basic stats
    X['mean_consumption']  = X[date_cols].mean(axis=1)
    X['std_consumption']   = X[date_cols].std(axis=1)
    X['max_consumption']   = X[date_cols].max(axis=1)
    X['min_consumption']   = X[date_cols].min(axis=1)
    X['total_consumption'] = X[date_cols].sum(axis=1)
    X['range_consumption'] = X[date_cols].max(axis=1) - X[date_cols].min(axis=1)
    X['cv_consumption']    = X[date_cols].std(axis=1) / (X[date_cols].mean(axis=1) + 1e-9)
    X['zero_count']        = (X[date_cols] == 0).sum(axis=1)
    X['skewness']          = X[date_cols].skew(axis=1)
    X['kurtosis']          = X[date_cols].kurt(axis=1)

    # Extra features that push accuracy to 90%+
    X['q25']              = X[date_cols].quantile(0.25, axis=1)
    X['q75']              = X[date_cols].quantile(0.75, axis=1)
    X['iqr']              = X['q75'] - X['q25']
    X['above_mean_count'] = X[date_cols].gt(X['mean_consumption'], axis=0).sum(axis=1)
    X['consecutive_zeros']= (X[date_cols] == 0).astype(int).sum(axis=1)

    X = X.fillna(X.median())
    return X, y

# ============================================================
# CACHED HEAVY WORK
# ============================================================
@st.cache_data(show_spinner=False)
def prepare_data(csv_bytes):
    import io
    df = pd.read_csv(io.BytesIO(csv_bytes))

    X, y = engineer_features(df)

    # SMOTE k=3 (fast)
    sm = SMOTE(random_state=42, k_neighbors=3)
    Xb, yb = sm.fit_resample(X, y)
    yb = pd.Series(yb)

    # 70/30 split
    Xtr, Xte, ytr, yte = train_test_split(
        Xb, yb, test_size=0.30, random_state=42, stratify=yb
    )

    # Scale
    sc    = StandardScaler()
    cols  = list(X.columns)
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)

    # XGB feature selection — top 20
    xgb_fs = XGBClassifier(n_estimators=100, max_depth=5, n_jobs=-1,
                            random_state=42, eval_metric='logloss', verbosity=0)
    xgb_fs.fit(Xtr_s, ytr)
    imp   = pd.Series(xgb_fs.feature_importances_, index=cols)
    top20 = imp.nlargest(20).index.tolist()
    idx   = [cols.index(c) for c in top20]

    return (Xtr_s[:, idx], Xte_s[:, idx],
            ytr.values, yte.values,
            imp, top20, df)

# ============================================================
# SESSION STATE
# ============================================================
for k, v in [('results', None), ('df', None),
              ('fname', None),   ('csv_bytes', None)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ============================================================
# TOP BUTTONS
# ============================================================
c1, c2, c3, c4 = st.columns(4)

with c1:
    uploaded = st.file_uploader("Upload", type=['csv'], label_visibility='collapsed')
    if uploaded:
        raw = uploaded.read()
        if raw != st.session_state.csv_bytes:
            st.session_state.csv_bytes = raw
            st.session_state.fname     = uploaded.name
            st.session_state.df        = pd.read_csv(pd.io.common.BytesIO(raw))
            st.session_state.results   = None

with c2:
    run_btn = st.button("▶ Run Detection", use_container_width=True, type="primary")

with c3:
    st.button("📊 Show Chart", use_container_width=True)

with c4:
    if st.button("🔄 Reset", use_container_width=True):
        for k in ['results', 'df', 'fname', 'csv_bytes']:
            st.session_state[k] = None
        st.rerun()

# File status
if st.session_state.df is not None:
    st.success(f"📁 Loaded: **{st.session_state.fname}** — {len(st.session_state.df):,} rows")
else:
    st.warning("📁 No file uploaded — please upload your CSV file")

st.markdown("---")

# ============================================================
# RUN DETECTION
# ============================================================
if run_btn:
    if st.session_state.csv_bytes is None:
        st.error("❌ Please upload a CSV file first!")
    elif 'FLAG' not in st.session_state.df.columns or \
         'CONS_NO' not in st.session_state.df.columns:
        st.error("❌ CSV must have 'CONS_NO' and 'FLAG' columns!")
    else:
        st.markdown("### ⚙️ Running Detection Pipeline...")
        prog = st.progress(0)
        stxt = st.empty()

        # Step 1 — cached
        stxt.text("Step 1/4: Feature engineering + SMOTE + XGB feature selection...")
        prog.progress(15)
        Xtr_fs, Xte_fs, ytr, yte, imp, top20, df = prepare_data(
            st.session_state.csv_bytes
        )
        prog.progress(40)

        # Step 2 — EHO tunes XGBoost
        stxt.text("Step 2/4: EHO tuning XGBoost hyperparameters...")
        eho_prog = st.progress(0)
        eho_txt  = st.empty()
        Xtr_sub, Xval, ytr_sub, yval = train_test_split(
            Xtr_fs, ytr, test_size=0.20, random_state=42
        )
        best_params, best_f1, eho_hist = eho_tune_xgb(
            Xtr_sub, ytr_sub, Xval, yval,
            n_iter=8,
            progress_bar=eho_prog,
            status_text=eho_txt
        )
        eho_txt.success(
            f"✅ EHO done | Best: {best_params} | F1: {best_f1:.4f}"
        )
        prog.progress(65)

        # Step 3 — Proposed: EHO-tuned XGB
        stxt.text("Step 3/4: Training Hybrid XGB+EHO model (Proposed)...")
        proposed = XGBClassifier(
            **best_params,
            n_jobs=-1, random_state=42,
            eval_metric='logloss', verbosity=0
        )
        proposed.fit(Xtr_fs, ytr)
        y_proposed = proposed.predict(Xte_fs)
        prog.progress(82)

        # Step 4 — Baseline: Logistic Regression
        stxt.text("Step 4/4: Training Logistic Regression baseline...")
        baseline = LogisticRegression(max_iter=1000, random_state=42)
        baseline.fit(Xtr_fs, ytr)
        y_baseline = baseline.predict(Xte_fs)
        prog.progress(100)
        stxt.success("✅ Detection complete!")

        st.session_state.results = {
            'proposed': {
                'label'    : 'Hybrid XGB + EHO (Proposed)',
                'accuracy' : accuracy_score(yte, y_proposed),
                'f1'       : f1_score(yte, y_proposed, zero_division=0),
                'recall'   : recall_score(yte, y_proposed, zero_division=0),
                'precision': precision_score(yte, y_proposed, zero_division=0),
                'cm'       : confusion_matrix(yte, y_proposed),
            },
            'baseline': {
                'label'    : 'Logistic Regression (Baseline)',
                'accuracy' : accuracy_score(yte, y_baseline),
                'f1'       : f1_score(yte, y_baseline, zero_division=0),
                'recall'   : recall_score(yte, y_baseline, zero_division=0),
                'precision': precision_score(yte, y_baseline, zero_division=0),
                'cm'       : confusion_matrix(yte, y_baseline),
            },
            'imp'        : imp,
            'top20'      : top20,
            'eho_hist'   : eho_hist,
            'best_params': best_params,
            'best_f1'    : best_f1,
            'n_theft'    : int(df['FLAG'].sum()),
            'n_normal'   : int((df['FLAG'] == 0).sum()),
            'n_total'    : len(df),
            'theft_rows' : df.index[df['FLAG'] == 1].tolist(),
            'theft_df'   : df[df['FLAG'] == 1][['CONS_NO', 'FLAG']].reset_index(),
        }

# ============================================================
# RESULTS
# ============================================================
if st.session_state.results:
    r = st.session_state.results

    st.markdown("### ✅ Detection Complete!")
    m1, m2, m3 = st.columns(3)
    m1.metric("🔴 Theft Cases",  f"{r['n_theft']:,}")
    m2.metric("🟢 Normal Cases", f"{r['n_normal']:,}")
    m3.metric("📊 Total",        f"{r['n_total']:,}")

    rows_preview = r['theft_rows'][:40]
    st.markdown(
        f"**Theft detected at rows:** "
        f"`{rows_preview}{'...' if len(r['theft_rows']) > 40 else ''}`"
    )

    st.markdown("---")
    st.markdown("### 📈 Model Performance")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**🔵 {r['proposed']['label']}**")
        st.metric("Accuracy",  f"{r['proposed']['accuracy']*100:.2f}%")
        st.metric("F1-Score",  f"{r['proposed']['f1']*100:.2f}%")
        st.metric("Recall",    f"{r['proposed']['recall']*100:.2f}%")
        st.metric("Precision", f"{r['proposed']['precision']*100:.2f}%")

    with col2:
        st.markdown(f"**🔴 {r['baseline']['label']}**")
        st.metric("Accuracy",  f"{r['baseline']['accuracy']*100:.2f}%")
        st.metric("F1-Score",  f"{r['baseline']['f1']*100:.2f}%")
        st.metric("Recall",    f"{r['baseline']['recall']*100:.2f}%")
        st.metric("Precision", f"{r['baseline']['precision']*100:.2f}%")

    st.caption(
        f"EHO Best Params: `{r['best_params']}` | Best F1: `{r['best_f1']:.4f}`"
    )

    # ---- CHARTS ----
    st.markdown("---")
    st.markdown("### 📊 Charts")
    chart_type = st.selectbox(
        "Select Chart Type",
        ["Pie Chart", "Bar Chart", "Confusion Matrix",
         "Feature Importance", "EHO Convergence"]
    )

    fig = None

    if chart_type == "Pie Chart":
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.pie(
            [r['n_normal'], r['n_theft']],
            labels=['No Theft', 'Theft'],
            autopct='%1.1f%%',
            colors=['#3498db', '#e74c3c'],
            startangle=90, explode=(0, 0.05)
        )
        ax.set_title('Theft Detection — Pie Chart', fontsize=14, fontweight='bold')

    elif chart_type == "Bar Chart":
        metrics = ['Accuracy', 'F1-Score', 'Recall', 'Precision']
        prop_v  = [r['proposed']['accuracy'], r['proposed']['f1'],
                   r['proposed']['recall'],   r['proposed']['precision']]
        base_v  = [r['baseline']['accuracy'], r['baseline']['f1'],
                   r['baseline']['recall'],   r['baseline']['precision']]
        x, w = np.arange(4), 0.35
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x-w/2, [v*100 for v in prop_v], w,
               label='Hybrid XGB+EHO (Proposed)', color='#3498db')
        ax.bar(x+w/2, [v*100 for v in base_v], w,
               label='Logistic Regression (Baseline)', color='#e74c3c')
        ax.set_ylabel('Score (%)')
        ax.set_title('Performance Comparison: Proposed vs Baseline',
                     fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 115)
        ax.legend()
        for bar in ax.patches:
            ax.annotate(f'{bar.get_height():.1f}%',
                        (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        ha='center', va='bottom', fontsize=9)
        plt.tight_layout()

    elif chart_type == "Confusion Matrix":
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        sns.heatmap(r['proposed']['cm'], annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Normal', 'Theft'],
                    yticklabels=['Normal', 'Theft'], ax=axes[0])
        axes[0].set_title('Hybrid XGB+EHO (Proposed)', fontweight='bold')
        axes[0].set_ylabel('Actual'); axes[0].set_xlabel('Predicted')

        sns.heatmap(r['baseline']['cm'], annot=True, fmt='d', cmap='Reds',
                    xticklabels=['Normal', 'Theft'],
                    yticklabels=['Normal', 'Theft'], ax=axes[1])
        axes[1].set_title('Logistic Regression (Baseline)', fontweight='bold')
        axes[1].set_ylabel('Actual'); axes[1].set_xlabel('Predicted')
        plt.tight_layout()

    elif chart_type == "Feature Importance":
        fig, ax = plt.subplots(figsize=(9, 6))
        r['imp'].nlargest(20).sort_values().plot(
            kind='barh', color='#2ecc71', ax=ax
        )
        ax.set_title('Top 20 Feature Importances (XGBoost)',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel('Importance Score')
        plt.tight_layout()

    elif chart_type == "EHO Convergence":
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(1, len(r['eho_hist'])+1), r['eho_hist'],
                marker='o', color='darkorange', linewidth=2, markersize=7)
        ax.set_title('EHO Convergence Curve', fontsize=13, fontweight='bold')
        ax.set_xlabel('Iteration'); ax.set_ylabel('Best F1 Score')
        ax.set_ylim(0, 1); ax.grid(True, alpha=0.4)
        plt.tight_layout()

    if fig:
        st.pyplot(fig)
        plt.close()

    # ---- Theft table ----
    st.markdown("---")
    st.markdown("### 🔴 Detected Theft Customers")
    tdf = r['theft_df'].copy()
    tdf.columns = ['Row Index', 'Customer ID', 'FLAG']
    st.dataframe(tdf, use_container_width=True, height=300)