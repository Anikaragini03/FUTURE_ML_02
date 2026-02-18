# ============================================================
# FILE: src/train.py
# PURPOSE: Train ML models to classify ticket type & priority
# HOW TO RUN: python src/train.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# LOAD DATA
# ============================================================
def load_data(path='data/processed/cleaned_tickets.csv'):
    print("\n" + "="*55)
    print("  SUPPORT TICKET CLASSIFIER — TRAINING")
    print("="*55)

    if not os.path.exists(path):
        print(f"❌ File not found: {path}")
        print("   Run first: python src/preprocess.py")
        return None

    df = pd.read_csv(path)
    print(f"\n✅ Loaded {len(df):,} cleaned tickets")
    return df


# ============================================================
# TF-IDF FEATURE EXTRACTION
# ============================================================
def extract_features(df):
    """
    Convert cleaned text into TF-IDF numbers.

    KEY IMPROVEMENTS for better accuracy:
    ───────────────────────────────────────
    1. ngram_range=(1,3)  → captures 1, 2 AND 3-word phrases
       "billing" vs "billing inquiry" vs "billing refund request"
       More phrases = more context = better accuracy

    2. sublinear_tf=True  → log-scale term frequency
       Stops very common words from dominating

    3. max_features=10000 → 10k features (was 5k before)
       More vocabulary = more signal for the model
    ───────────────────────────────────────
    """
    print("\n" + "="*55)
    print("  STEP 2: TF-IDF FEATURE EXTRACTION")
    print("="*55)

    tfidf = TfidfVectorizer(
        max_features=10000,   # ↑ doubled from 5000
        ngram_range=(1, 3),   # ↑ now includes 3-word phrases
        min_df=2,
        max_df=0.90,          # ↓ stricter — removes more common words
        sublinear_tf=True,    # log-scale dampening
        analyzer='word',
        strip_accents='unicode',
    )

    X = tfidf.fit_transform(df['cleaned_text'])

    print(f"\n📊 Feature Matrix: {X.shape[0]:,} tickets × {X.shape[1]:,} features")

    vocab = tfidf.get_feature_names_out()
    sample = [v for v in vocab if len(v.split()) > 1][:6]
    print(f"   Sample phrases captured: {sample}")

    return X, tfidf


# ============================================================
# ENCODE LABELS
# ============================================================
def prepare_labels(df):
    print("\n" + "="*55)
    print("  STEP 3: ENCODING LABELS")
    print("="*55)

    cat_enc = LabelEncoder()
    y_cat = cat_enc.fit_transform(df['Ticket Type'])

    pri_enc = LabelEncoder()
    y_pri = pri_enc.fit_transform(df['Ticket Priority'])

    print(f"\n📋 Categories: {list(cat_enc.classes_)}")
    print(f"🎯 Priorities:  {list(pri_enc.classes_)}")

    return y_cat, cat_enc, y_pri, pri_enc


# ============================================================
# TRAIN & EVALUATE
# ============================================================
def train_and_evaluate(X, y, label_name, encoder):
    """
    Train multiple models and select the best.

    Models explained simply:
    ─────────────────────────────────────────────────────
    Complement NB     → Like Naive Bayes but learns what a category
                        is NOT — works better for balanced datasets
    Logistic Reg.     → Learns word weights per category. Usually best.
    SGD Classifier    → Very fast version of linear classifiers.
                        Uses mini-batch learning.
    Linear SVM        → Draws the best boundary between categories.
                        Excellent for text.
    ─────────────────────────────────────────────────────
    """
    if y is None:
        return None, None

    print("\n" + "="*55)
    print(f"  TRAINING: {label_name.upper()} CLASSIFIER")
    print("="*55)

    # 80% train, 20% test — stratified keeps class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n   Training: {len(y_train):,} tickets")
    print(f"   Testing : {len(y_test):,}  tickets")

    models = {
        'Complement NB': ComplementNB(alpha=0.1),
        # Best Naive Bayes for balanced multi-class text

        'Logistic Regression': LogisticRegression(
            max_iter=2000,
            C=5.0,             # ↑ higher C = less regularization
            solver='saga',     # Fast solver for large datasets
            
            random_state=42
        ),
        # Usually highest accuracy for text classification

        'SGD Classifier': SGDClassifier(
            loss='modified_huber',
            max_iter=200,
            random_state=42,
            n_jobs=-1
        ),
        # Very fast, good for large datasets like yours (8k+ tickets)

        'Linear SVM': LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=42
        ),
        # Excellent for high-dimensional text data
    }

    results      = {}
    best_name    = None
    best_acc     = 0

    print(f"\n  {'Model':<25} {'Train Acc':>10} {'Test Acc':>10}")
    print("  " + "─"*48)

    for name, model in models.items():
        model.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc  = accuracy_score(y_test,  model.predict(X_test))
        preds     = model.predict(X_test)

        results[name] = {
            'model':      model,
            'train_acc':  train_acc,
            'test_acc':   test_acc,
            'preds':      preds,
        }

        if test_acc > best_acc:
            best_acc  = test_acc
            best_name = name

        flag = '  ⭐ BEST' if name == best_name else ''
        print(f"  {name:<25} {train_acc:>9.1%} {test_acc:>9.1%}{flag}")

    print("  " + "─"*48)
    print(f"\n  🏆 Winner: {best_name}  ({best_acc:.1%} test accuracy)")

    # ── Grade the result ────────────────────────────────────
    if best_acc >= 0.80:
        grade = "🟢 EXCELLENT — production ready!"
    elif best_acc >= 0.70:
        grade = "🟡 GOOD — solid result for real-world text"
    elif best_acc >= 0.50:
        grade = "🟠 FAIR — better than random chance"
    else:
        grade = "🔴 LOW — dataset may need more variety"
    print(f"  Grade: {grade}")

    # ── Detailed report ─────────────────────────────────────
    best_model = results[best_name]['model']
    best_preds = results[best_name]['preds']

    print(f"\n📊 Classification Report — {best_name}:")
    print("─"*55)
    print(classification_report(y_test, best_preds,
                                target_names=encoder.classes_))

    # ── Save charts ─────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    _save_model_comparison(results, best_name, label_name)
    _save_confusion_matrix(y_test, best_preds, encoder,
                           best_name, label_name)

    return best_model, results


# ============================================================
# CHART HELPERS
# ============================================================
def _save_model_comparison(results, best_name, label_name):
    names      = list(results.keys())
    train_accs = [results[m]['train_acc'] for m in names]
    test_accs  = [results[m]['test_acc']  for m in names]

    x     = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    bars1 = ax.bar(x - width/2, train_accs, width,
                   label='Train Accuracy', color='#90CAF9', edgecolor='white')
    bars2 = ax.bar(x + width/2, test_accs,  width,
                   label='Test Accuracy',
                   color=['#4CAF50' if n == best_name else '#2196F3' for n in names],
                   edgecolor='white')

    # Labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{bar.get_height():.1%}',
                ha='center', va='bottom', fontsize=9, color='#555')

    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{bar.get_height():.1%}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_title(f'{label_name} — Model Comparison',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_facecolor('#f8f9fa')

    path = f"models/{label_name.lower().replace(' ','_')}_model_comparison.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Chart saved: {path}")


def _save_confusion_matrix(y_test, preds, encoder, model_name, label_name):
    cm   = confusion_matrix(y_test, preds)
    # Normalize to percentages for readability
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    n    = len(encoder.classes_)
    fig, ax = plt.subplots(figsize=(max(7, n*1.6), max(5, n*1.3)))

    sns.heatmap(
        cm_pct,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        ax=ax,
        linewidths=0.5,
        cbar_kws={'label': '% of actual tickets'},
        vmin=0, vmax=100,
    )

    ax.set_title(
        f'{label_name} — Confusion Matrix\n{model_name} '
        f'(diagonal = correct predictions %)',
        fontsize=12, fontweight='bold', pad=15
    )
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('Actual Label',    fontsize=11)
    plt.xticks(rotation=30, ha='right')
    plt.yticks(rotation=0)

    path = f"models/{label_name.lower().replace(' ','_')}_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Confusion matrix saved: {path}")


# ============================================================
# SAVE MODELS
# ============================================================
def save_models(tfidf, cat_model, cat_enc, pri_model, pri_enc):
    print("\n" + "="*55)
    print("  SAVING MODELS TO DISK")
    print("="*55)

    os.makedirs('models', exist_ok=True)
    joblib.dump(tfidf,     'models/tfidf_vectorizer.pkl')
    joblib.dump(cat_model, 'models/category_classifier.pkl')
    joblib.dump(cat_enc,   'models/category_encoder.pkl')
    joblib.dump(pri_model, 'models/priority_classifier.pkl')
    joblib.dump(pri_enc,   'models/priority_encoder.pkl')

    print("\n  ✅ tfidf_vectorizer.pkl")
    print("  ✅ category_classifier.pkl")
    print("  ✅ category_encoder.pkl")
    print("  ✅ priority_classifier.pkl")
    print("  ✅ priority_encoder.pkl")
    print("\n  All saved in the models/ folder!")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    df = load_data()
    if df is None:
        exit(1)

    X, tfidf = extract_features(df)

    y_cat, cat_enc, y_pri, pri_enc = prepare_labels(df)

    cat_model, _ = train_and_evaluate(X, y_cat, "Category", cat_enc)
    pri_model, _ = train_and_evaluate(X, y_pri, "Priority",  pri_enc)

    save_models(tfidf, cat_model, cat_enc, pri_model, pri_enc)

    print("\n" + "="*55)
    print("  🎉 TRAINING COMPLETE!")
    print("="*55)
    print("\n  Next: python src/predict.py")
