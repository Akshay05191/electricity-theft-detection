"""
ELECTRICITY THEFT DETECTION USING HYBRID ELM + EHO + XGBoost
St. Joseph's College of Engineering - Mini Project
Authors: Akshay S, Mohammed Faiz Y

Dataset: datasetsmall.csv
- 25,863 customers
- 26 daily consumption columns (dates)
- CONS_NO: customer ID
- FLAG: 0 = normal, 1 = theft
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             recall_score, precision_score,
                             confusion_matrix)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

print("="*60)
print("ELECTRICITY THEFT DETECTION - HYBRID ELM + EHO + XGB")
print("="*60)

def load_data():
    print("\n[1/7] Loading dataset...")
    df = pd.read_csv('datasetsmall.csv')

    # Columns: 26 date columns + CONS_NO + FLAG
    print(f"    Shape         : {df.shape}")
    print(f"    Total customers: {len(df)}")
    print(f"    Theft  (FLAG=1): {(df['FLAG']==1).sum()}")
    print(f"    Normal (FLAG=0): {(df['FLAG']==0).sum()}")
    return df

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================

def preprocess(df):
    print("\n[2/7] Preprocessing data...")

    # Features = all date columns (drop customer ID and label)
    X = df.drop(columns=['CONS_NO', 'FLAG'])
    y = df['FLAG']

    # All values are already numeric — just handle any NaN
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(X.median())

    print(f"    Feature columns : {X.shape[1]}")
    print(f"    Sample features : {X.columns.tolist()[:4]} ...")
    return X, y

# ============================================================
# STEP 3: CLASS BALANCING WITH SMOTE
# ============================================================

def balance_data(X, y):
    print("\n[3/7] Balancing dataset using SMOTE...")
    print(f"    Before — Normal: {(y==0).sum()}, Theft: {(y==1).sum()}")
    smote = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X, y)
    y_bal = pd.Series(y_bal)
    print(f"    After  — Normal: {(y_bal==0).sum()}, Theft: {(y_bal==1).sum()}")
    return X_bal, y_bal

# ============================================================
# STEP 4: FEATURE SELECTION USING XGBOOST
# ============================================================

def select_features_xgb(X_train, y_train, X_test, top_n=15):
    print(f"\n[4/7] Feature selection using XGBoost (top {top_n} features)...")

    xgb = XGBClassifier(n_estimators=100, random_state=42,
                        eval_metric='logloss', verbosity=0)
    xgb.fit(X_train, y_train)

    importances = pd.Series(xgb.feature_importances_, index=X_train.columns)
    top_features = importances.nlargest(top_n).index.tolist()

    print(f"    Top features: {top_features[:5]} ...")

    # Plot
    plt.figure(figsize=(10, 5))
    importances.nlargest(top_n).sort_values().plot(kind='barh', color='steelblue')
    plt.title('Top Feature Importances (XGBoost)')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.close()
    print("    Saved: feature_importance.png")

    return X_train[top_features], X_test[top_features]

# ============================================================
# STEP 5: EXTREME LEARNING MACHINE (ELM)
# ============================================================

class ELM:
    """
    Extreme Learning Machine:
    - Random hidden layer weights (not trained)
    - Output weights solved analytically via pseudoinverse
    - Much faster than backpropagation
    """
    def __init__(self, n_hidden=500, activation='relu', random_state=42):
        self.n_hidden     = n_hidden
        self.activation   = activation
        self.random_state = random_state

    def _activate(self, X):
        if self.activation == 'relu':
            return np.maximum(0, X)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(X, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(X)

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_features = X.shape[1]

        # Random weights (fixed)
        self.W = np.random.randn(n_features, self.n_hidden) * 0.1
        self.b = np.random.randn(self.n_hidden) * 0.1

        # Hidden layer output
        H = self._activate(X @ self.W + self.b)

        # One-hot encode labels
        n_classes = len(np.unique(y))
        y_onehot  = np.eye(n_classes)[y.astype(int)]

        # Solve output weights
        self.beta = np.linalg.pinv(H) @ y_onehot
        return self

    def predict(self, X):
        H      = self._activate(X @ self.W + self.b)
        output = H @ self.beta
        return np.argmax(output, axis=1)

# ============================================================
# STEP 6: ELEPHANT HERDING OPTIMIZATION (EHO)
# ============================================================

def eho_optimize_elm(X_train, y_train, X_val, y_val, n_iter=10):
    """
    EHO tunes ELM hyperparameters:
    - n_hidden  : number of hidden neurons
    - activation: activation function
    Mimics elephant clan behavior (exploitation + exploration)
    """
    print("\n[5/7] Optimizing ELM hyperparameters using EHO...")

    hidden_options     = [100, 200, 300, 500, 700, 1000]
    activation_options = ['relu', 'sigmoid', 'tanh']

    n_clans   = 3
    clan_size = 3
    best_score  = 0
    best_params = {'n_hidden': 500, 'activation': 'relu'}
    history     = []

    # Initialize population
    np.random.seed(42)
    population = [
        {'h_idx': np.random.randint(0, len(hidden_options)),
         'a_idx': np.random.randint(0, len(activation_options))}
        for _ in range(n_clans * clan_size)
    ]

    for iteration in range(n_iter):
        scores = []
        for elephant in population:
            h   = hidden_options[elephant['h_idx']]
            act = activation_options[elephant['a_idx']]
            elm = ELM(n_hidden=h, activation=act)
            elm.fit(X_train, y_train)
            pred  = elm.predict(X_val)
            score = f1_score(y_val, pred, zero_division=0)
            scores.append(score)

            if score > best_score:
                best_score  = score
                best_params = {'n_hidden': h, 'activation': act}

        history.append(best_score)

        # Clan update (exploitation)
        for i in range(n_clans):
            clan    = population[i*clan_size:(i+1)*clan_size]
            clan_sc = scores[i*clan_size:(i+1)*clan_size]
            best_in = clan[np.argmax(clan_sc)]
            for elephant in clan:
                alpha = np.random.uniform(0, 1)
                elephant['h_idx'] = int(round(
                    alpha * elephant['h_idx'] + (1-alpha) * best_in['h_idx']
                )) % len(hidden_options)
                elephant['a_idx'] = best_in['a_idx']

        # Separating operator (exploration)
        worst_idx = int(np.argmin(scores))
        population[worst_idx] = {
            'h_idx': np.random.randint(0, len(hidden_options)),
            'a_idx': np.random.randint(0, len(activation_options))
        }

        print(f"    Iter {iteration+1:2d}/{n_iter} | Best F1: {best_score:.4f} "
              f"| Params: n_hidden={best_params['n_hidden']}, "
              f"activation={best_params['activation']}")

    # Plot convergence
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, n_iter+1), history, marker='o', color='darkorange', linewidth=2)
    plt.title('EHO Convergence Curve')
    plt.xlabel('Iteration')
    plt.ylabel('Best F1 Score')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('eho_convergence.png', dpi=150)
    plt.close()
    print(f"\n    Best Params : {best_params}")
    print(f"    Best F1     : {best_score:.4f}")
    print("    Saved: eho_convergence.png")

    return best_params

# ============================================================
# STEP 7: EVALUATE AND COMPARE
# ============================================================

def evaluate(y_true, y_pred, label="Model"):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    print(f"\n  [{label}]")
    print(f"    Accuracy  : {acc*100:.2f}%")
    print(f"    F1-Score  : {f1*100:.2f}%")
    print(f"    Recall    : {rec*100:.2f}%")
    print(f"    Precision : {prec*100:.2f}%")
    return acc, f1, rec, prec

def plot_confusion(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Theft'],
                yticklabels=['Normal', 'Theft'])
    plt.title(f'Confusion Matrix - {title}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    fname = title.replace(' ', '_').lower() + '_cm.png'
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"    Saved: {fname}")

# ============================================================
# MAIN PIPELINE
# ============================================================

if __name__ == "__main__":

    # 1. Load
    df = load_data()

    # 2. Preprocess
    X, y = preprocess(df)

    # 3. Balance
    X_bal, y_bal = balance_data(X, y)

    # 4. Train/test split 70/30
    X_train, X_test, y_train, y_test = train_test_split(
        X_bal, y_bal, test_size=0.30, random_state=42, stratify=y_bal
    )

    # 5. Scale
    scaler  = StandardScaler()
    cols    = X_bal.columns
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=cols)
    X_test  = pd.DataFrame(scaler.transform(X_test),      columns=cols)

    # 6. Feature selection via XGB
    X_train_fs, X_test_fs = select_features_xgb(X_train, y_train, X_test, top_n=15)

    # 7. EHO optimization (use 20% of train as validation)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_fs.values, y_train.values,
        test_size=0.20, random_state=42
    )
    best_params = eho_optimize_elm(X_tr, y_tr, X_val, y_val, n_iter=10)

    # 8. Train final ELM with best params
    print("\n[6/7] Training final ELM with best hyperparameters...")
    final_elm = ELM(**best_params)
    final_elm.fit(X_train_fs.values, y_train.values)
    y_pred_elm = final_elm.predict(X_test_fs.values)

    # 9. Baseline XGBoost for comparison
    print("\n[7/7] Evaluating and comparing models...")
    xgb_base = XGBClassifier(n_estimators=100, random_state=42,
                              eval_metric='logloss', verbosity=0)
    xgb_base.fit(X_train_fs.values, y_train.values)
    y_pred_xgb = xgb_base.predict(X_test_fs.values)

    # 10. Results
    print("\n" + "="*60)
    print("FINAL RESULTS COMPARISON")
    print("="*60)

    a1, f1s1, r1, p1 = evaluate(y_test.values, y_pred_elm, "Hybrid ELM+EHO+XGB (Proposed)")
    a2, f1s2, r2, p2 = evaluate(y_test.values, y_pred_xgb, "XGBoost Baseline")

    # Confusion matrices
    plot_confusion(y_test.values, y_pred_elm, "Hybrid ELM EHO XGB")
    plot_confusion(y_test.values, y_pred_xgb, "XGBoost Baseline")

    # Bar chart comparison
    metrics  = ['Accuracy', 'F1-Score', 'Recall', 'Precision']
    proposed = [a1*100, f1s1*100, r1*100, p1*100]
    baseline = [a2*100, f1s2*100, r2*100, p2*100]

    x   = np.arange(len(metrics))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, proposed, w, label='Hybrid ELM+EHO+XGB', color='steelblue')
    ax.bar(x + w/2, baseline, w, label='XGBoost Baseline',    color='coral')
    ax.set_ylabel('Score (%)')
    ax.set_title('Performance Comparison: Proposed vs Baseline')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 115)
    for bar in ax.patches:
        ax.annotate(f'{bar.get_height():.1f}%',
                    (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig('performance_comparison.png', dpi=150)
    plt.close()

    print("\n" + "="*60)
    print("ALL DONE! Files saved in your project folder:")
    print("  - feature_importance.png")
    print("  - eho_convergence.png")
    print("  - hybrid_elm_eho_xgb_cm.png")
    print("  - xgboost_baseline_cm.png")
    print("  - performance_comparison.png")
    print("="*60)