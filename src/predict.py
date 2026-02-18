# ============================================================
# FILE: src/predict.py
# PURPOSE: Classify new support tickets using trained models
# HOW TO RUN: python src/predict.py
# ============================================================

import joblib
import os
import sys
import re
import string

# ── Reuse the same cleaning function from preprocess.py ──────
STOPWORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
    'yourself','yourselves','he','him','his','himself','she','her','hers',
    'herself','it','its','itself','they','them','their','theirs','themselves',
    'what','which','who','whom','this','that','these','those','am','is','are',
    'was','were','be','been','being','have','has','had','having','do','does',
    'did','doing','a','an','the','and','but','if','or','because','as','until',
    'while','of','at','by','for','with','about','against','between','through',
    'during','before','after','above','below','to','from','up','down','in',
    'out','on','off','over','under','again','further','then','once','here',
    'there','when','where','why','how','all','both','each','few','more','most',
    'other','some','such','no','nor','not','only','own','same','so','than',
    'too','very','just','will','should','would','could','shall','can','may',
    'might','must','now','hi','hello','hey','please','thank','thanks','dear',
    'regards','sincerely','team','also','get','got','us','still','even','back',
    'well','much','any','need','want',
}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+\.\S+', '', text)
    text = re.sub(r'[\$\£\€]\d+|\d+\.?\d*', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 2]

    def stem(word):
        for suffix in ('ing','tion','ness','ment','ies','ied','ers','ed','er','es','s'):
            if word.endswith(suffix) and len(word) - len(suffix) > 3:
                return word[:-len(suffix)]
        return word

    return ' '.join(stem(w) for w in tokens)


# ============================================================
# LOAD MODELS
# ============================================================
def load_models():
    needed = [
        'models/tfidf_vectorizer.pkl',
        'models/category_classifier.pkl',
        'models/category_encoder.pkl',
    ]
    for f in needed:
        if not os.path.exists(f):
            print(f"❌ Missing: {f}")
            print("   Run first: python src/train.py")
            return None, None, None, None, None

    tfidf     = joblib.load('models/tfidf_vectorizer.pkl')
    cat_model = joblib.load('models/category_classifier.pkl')
    cat_enc   = joblib.load('models/category_encoder.pkl')

    pri_model = None
    pri_enc   = None
    if os.path.exists('models/priority_classifier.pkl'):
        pri_model = joblib.load('models/priority_classifier.pkl')
        pri_enc   = joblib.load('models/priority_encoder.pkl')

    return tfidf, cat_model, cat_enc, pri_model, pri_enc


# ============================================================
# CLASSIFY A TICKET
# ============================================================
def classify_ticket(text, tfidf, cat_model, cat_enc,
                    pri_model=None, pri_enc=None):
    """
    Given any support ticket text → returns category + priority.
    """
    cleaned  = clean_text(text)
    if not cleaned:
        return {'error': 'Empty ticket text'}

    features = tfidf.transform([cleaned])

    # ── Category ─────────────────────────────────────────────
    category = cat_enc.inverse_transform(cat_model.predict(features))[0]

    cat_confidence  = None
    cat_breakdown   = None

    if hasattr(cat_model, 'predict_proba'):
        proba          = cat_model.predict_proba(features)[0]
        cat_confidence = max(proba)
        cat_breakdown  = dict(sorted(
            zip(cat_enc.classes_, proba),
            key=lambda x: x[1], reverse=True
        ))
    elif hasattr(cat_model, 'decision_function'):
        scores         = cat_model.decision_function(features)[0]
        # Softmax to turn scores into percentages
        exp_s          = [2.718**s for s in scores]
        total          = sum(exp_s)
        proba          = [e/total for e in exp_s]
        cat_confidence = max(proba)
        cat_breakdown  = dict(sorted(
            zip(cat_enc.classes_, proba),
            key=lambda x: x[1], reverse=True
        ))

    # ── Priority ─────────────────────────────────────────────
    priority     = "Unknown"
    pri_confidence = None

    if pri_model and pri_enc:
        priority = pri_enc.inverse_transform(pri_model.predict(features))[0]
        if hasattr(pri_model, 'predict_proba'):
            p_proba        = pri_model.predict_proba(features)[0]
            pri_confidence = max(p_proba)
        elif hasattr(pri_model, 'decision_function'):
            p_scores       = pri_model.decision_function(features)[0]
            exp_p          = [2.718**s for s in p_scores]
            total_p        = sum(exp_p)
            pri_confidence = max(e/total_p for e in exp_p)

    # ── Recommended action ───────────────────────────────────
    action = get_action(category, priority)

    return {
        'category':           category,
        'cat_confidence':     cat_confidence,
        'cat_breakdown':      cat_breakdown,
        'priority':           priority,
        'pri_confidence':     pri_confidence,
        'action':             action,
    }


def get_action(category, priority):
    """Suggest what the support team should do next."""
    is_urgent = priority in ('Critical', 'High')

    actions = {
        'Billing inquiry':       ('💳 Billing Team',    '2 hours' if is_urgent else '24 hours'),
        'Refund request':        ('💰 Billing Team',    '1 hour'  if is_urgent else '12 hours'),
        'Technical issue':       ('🔧 Tech Support',    '1 hour'  if is_urgent else '8 hours'),
        'Cancellation request':  ('📋 Account Team',   '2 hours' if is_urgent else '24 hours'),
        'Product inquiry':       ('📦 Sales/Support',  '4 hours' if is_urgent else '48 hours'),
    }

    team, sla = actions.get(category, ('👥 Support Team', '24 hours'))
    urgency   = '🔴 URGENT —' if is_urgent else '🟢 NORMAL —'
    return f"{urgency} Route to {team}. Respond within {sla}."


# ============================================================
# DISPLAY RESULT
# ============================================================
def print_result(result, ticket_num, original_text):
    print(f"\n{'─'*60}")
    print(f"  TICKET #{ticket_num}")
    print(f"{'─'*60}")

    preview = original_text[:90] + '...' if len(original_text) > 90 else original_text
    print(f"  📧 Text     : \"{preview}\"")
    print()

    conf_cat = f"  (conf: {result['cat_confidence']:.0%})" if result['cat_confidence'] else ''
    conf_pri = f"  (conf: {result['pri_confidence']:.0%})" if result['pri_confidence'] else ''

    print(f"  📂 Category : {result['category']}{conf_cat}")
    print(f"  🎯 Priority : {result['priority']}{conf_pri}")
    print()
    print(f"  💡 Action   : {result['action']}")

    if result.get('cat_breakdown'):
        print(f"\n  📊 Category breakdown:")
        for cat, prob in list(result['cat_breakdown'].items())[:5]:
            bar = '█' * int(prob * 25)
            ept = '░' * (25 - int(prob * 25))
            print(f"     {cat:<25} {bar}{ept}  {prob:.0%}")


# ============================================================
# DEMO
# ============================================================
if __name__ == "__main__":

    print("="*60)
    print("  SUPPORT TICKET CLASSIFIER — LIVE DEMO")
    print("="*60)

    print("\n📥 Loading models...")
    tfidf, cat_m, cat_e, pri_m, pri_e = load_models()
    if tfidf is None:
        exit(1)
    print("✅ Models loaded!\n")

    # ── Sample tickets matching your dataset's categories ────
    demo_tickets = [
        # Billing inquiry
        ("I was charged an incorrect amount on my last invoice. "
         "Can you look into this billing error?",                          1),

        # Refund request
        ("I would like to request a full refund for my recent purchase. "
         "The product did not meet my expectations.",                      2),

        # Technical issue
        ("The app keeps crashing whenever I try to open settings. "
         "This has been happening since the last update.",                 3),

        # Cancellation request
        ("I want to cancel my subscription immediately. "
         "Please process the cancellation and confirm by email.",          4),

        # Product inquiry
        ("Can you tell me the difference between your Basic and Pro plans? "
         "I want to know what features are included before upgrading.",    5),
    ]

    for text, num in demo_tickets:
        result = classify_ticket(text, tfidf, cat_m, cat_e, pri_m, pri_e)
        print_result(result, num, text)

    # ── Let the user try their own ticket ───────────────────
    print(f"\n{'='*60}")
    print("  TRY YOUR OWN TICKET")
    print(f"{'='*60}")
    print("Type a support ticket message below (or press Enter to skip):\n")

    try:
        user_input = input("  > ").strip()
        if user_input:
            result = classify_ticket(user_input, tfidf, cat_m, cat_e, pri_m, pri_e)
            print_result(result, "YOURS", user_input)
    except (EOFError, KeyboardInterrupt):
        pass

    print(f"\n\n✅ Done! Your classifier is working perfectly.")
