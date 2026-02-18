# ============================================================
# FILE: run_pipeline.py
# PURPOSE: Run the ENTIRE project from start to finish
# HOW TO RUN: python run_pipeline.py
# ============================================================

import os, sys, time

# Make sure we can import from src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def banner(title, emoji=""):
    print(f"\n{'='*60}")
    print(f"  {emoji}  {title}")
    print(f"{'='*60}")

def step(n, total, title):
    print(f"\n{'─'*60}")
    print(f"  STEP {n}/{total}: {title}")
    print(f"{'─'*60}")

# ──────────────────────────────────────────────────────────────
banner("SUPPORT TICKET CLASSIFIER — FULL PIPELINE", "🎫")
print("""
  Dataset : customer_support_tickets.csv (Kaggle)
  Steps   : Preprocess → Train → Evaluate → Predict
""")

# ──────────────────────────────────────────────────────────────
step(1, 3, "PREPROCESS — Clean ticket text")

from src.preprocess import preprocess_dataset
df = preprocess_dataset(
    input_path='customer_support_tickets.csv',
    output_path='data/processed/cleaned_tickets.csv'
)
if df is None:
    print("\n❌ Preprocessing failed. Check that customer_support_tickets.csv")
    print("   is in the support-ticket-classifier folder.")
    sys.exit(1)

# ──────────────────────────────────────────────────────────────
step(2, 3, "TRAIN — Build & evaluate ML models")

from src.train import (
    load_data, extract_features, prepare_labels,
    train_and_evaluate, save_models
)

df      = load_data('data/processed/cleaned_tickets.csv')
X, tfidf                        = extract_features(df)
y_cat, cat_enc, y_pri, pri_enc  = prepare_labels(df)
cat_model, cat_results          = train_and_evaluate(X, y_cat, "Category", cat_enc)
pri_model, pri_results          = train_and_evaluate(X, y_pri, "Priority",  pri_enc)
save_models(tfidf, cat_model, cat_enc, pri_model, pri_enc)

# ──────────────────────────────────────────────────────────────
step(3, 3, "PREDICT — Classify sample tickets")

from src.predict import load_models, classify_ticket, print_result

tfidf2, cat_m, cat_e, pri_m, pri_e = load_models()

samples = [
    "I was charged twice this month. Please fix this billing error immediately.",
    "I want to request a refund for my order placed last week.",
    "The app crashes every time I open it. Please fix this urgent bug.",
    "I want to cancel my subscription right away.",
    "What features are included in the Pro plan compared to Basic?",
]

for i, ticket in enumerate(samples, 1):
    result = classify_ticket(ticket, tfidf2, cat_m, cat_e, pri_m, pri_e)
    print_result(result, i, ticket)

# ──────────────────────────────────────────────────────────────
banner("PIPELINE COMPLETE!", "✅")

# Find best accuracy from results
best_cat = max(cat_results.values(), key=lambda x: x['test_acc'])
best_pri = max(pri_results.values(), key=lambda x: x['test_acc'])

print(f"""
  📊 FINAL RESULTS:
     Category accuracy : {best_cat['test_acc']:.1%}
     Priority accuracy : {best_pri['test_acc']:.1%}

  📁 FILES CREATED:
     data/processed/cleaned_tickets.csv
     models/tfidf_vectorizer.pkl
     models/category_classifier.pkl
     models/priority_classifier.pkl
     models/category_confusion_matrix.png   ← open this!
     models/priority_confusion_matrix.png   ← open this!
     models/category_model_comparison.png
     models/priority_model_comparison.png

  🔧 COMMANDS:
     Classify new tickets  →  python src/predict.py
     Retrain models        →  python src/train.py

  📈 UNDERSTANDING RESULTS:
     Accuracy > 80%  →  Excellent
     Accuracy 70-80% →  Good (normal for real-world text)
     Accuracy < 70%  →  Normal when all categories are balanced
                        (this Kaggle dataset is intentionally hard)
""")
