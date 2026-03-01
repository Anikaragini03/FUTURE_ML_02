# ============================================================
# FILE: app.py
# PURPOSE: Streamlit web interface for ticket classifier
# HOW TO RUN: streamlit run app.py
# ============================================================

import streamlit as st
import joblib
import re
import string
import pandas as pd
import plotly.graph_objects as go
import os

# ── Page Configuration ──────────────────────────────────────
st.set_page_config(
    page_title="Support Ticket Classifier",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for Better Styling ───────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
    }
    .stTextArea textarea {
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Stopwords & Cleaning Function ───────────────────────────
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

# ── Load Models ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        tfidf = joblib.load('models/tfidf_vectorizer.pkl')
        cat_model = joblib.load('models/category_classifier.pkl')
        cat_enc = joblib.load('models/category_encoder.pkl')
        pri_model = joblib.load('models/priority_classifier.pkl')
        pri_enc = joblib.load('models/priority_encoder.pkl')
        return tfidf, cat_model, cat_enc, pri_model, pri_enc
    except:
        return None, None, None, None, None

# ── Prediction Function ─────────────────────────────────────
def predict_ticket(text, tfidf, cat_model, cat_enc, pri_model, pri_enc):
    cleaned = clean_text(text)
    if not cleaned:
        return None
    
    features = tfidf.transform([cleaned])
    
    # Category
    category = cat_enc.inverse_transform(cat_model.predict(features))[0]
    
    if hasattr(cat_model, 'predict_proba'):
        cat_proba = cat_model.predict_proba(features)[0]
        cat_confidence = max(cat_proba)
        cat_breakdown = dict(zip(cat_enc.classes_, cat_proba))
    else:
        scores = cat_model.decision_function(features)[0]
        exp_s = [2.718**s for s in scores]
        total = sum(exp_s)
        proba = [e/total for e in exp_s]
        cat_confidence = max(proba)
        cat_breakdown = dict(zip(cat_enc.classes_, proba))
    
    # Priority
    priority = pri_enc.inverse_transform(pri_model.predict(features))[0]
    
    if hasattr(pri_model, 'predict_proba'):
        pri_proba = pri_model.predict_proba(features)[0]
        pri_confidence = max(pri_proba)
    else:
        p_scores = pri_model.decision_function(features)[0]
        exp_p = [2.718**s for s in p_scores]
        total_p = sum(exp_p)
        pri_confidence = max(e/total_p for e in exp_p)
    
    return {
        'category': category,
        'cat_confidence': cat_confidence,
        'cat_breakdown': cat_breakdown,
        'priority': priority,
        'pri_confidence': pri_confidence,
        'cleaned_text': cleaned
    }

# ── Action Recommendation ───────────────────────────────────
def get_action(category, priority):
    is_urgent = priority in ('Critical', 'High')
    
    actions = {
        'Billing inquiry':       ('💳 Billing Team',    '2 hours' if is_urgent else '24 hours'),
        'Billing Inquiry':       ('💳 Billing Team',    '2 hours' if is_urgent else '24 hours'),
        'Refund request':        ('💰 Billing Team',    '1 hour'  if is_urgent else '12 hours'),
        'Refund Request':        ('💰 Billing Team',    '1 hour'  if is_urgent else '12 hours'),
        'Technical issue':       ('🔧 Tech Support',    '1 hour'  if is_urgent else '8 hours'),
        'Technical Issue':       ('🔧 Tech Support',    '1 hour'  if is_urgent else '8 hours'),
        'Cancellation request':  ('📋 Account Team',   '2 hours' if is_urgent else '24 hours'),
        'Cancellation Request':  ('📋 Account Team',   '2 hours' if is_urgent else '24 hours'),
        'Product inquiry':       ('📦 Sales/Support',  '4 hours' if is_urgent else '48 hours'),
        'Product Inquiry':       ('📦 Sales/Support',  '4 hours' if is_urgent else '48 hours'),
    }
    
    team, sla = actions.get(category, ('👥 Support Team', '24 hours'))
    urgency = '🔴 URGENT' if is_urgent else '🟢 NORMAL'
    return f"{urgency} — Route to {team}. Respond within {sla}."

# ── Priority Color ──────────────────────────────────────────
def priority_color(priority):
    colors = {
        'Critical': '#ef4444',
        'High': '#f97316',
        'Medium': '#eab308',
        'Low': '#22c55e'
    }
    return colors.get(priority, '#6b7280')

# ============================================================
# MAIN APP
# ============================================================

# Header
st.markdown('<h1 class="main-header">🎫 Support Ticket Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-powered ticket categorization and prioritization</p>', unsafe_allow_html=True)

# Load models
tfidf, cat_model, cat_enc, pri_model, pri_enc = load_models()

if tfidf is None:
    st.error("⚠️ Models not found! Please train the models first by running: `python src/train.py`")
    st.stop()

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 About This System")
    st.markdown("""
    This ML system automatically:
    - ✅ Classifies tickets into 5 categories
    - ✅ Assigns priority levels
    - ✅ Recommends routing & SLA
    
    **Tech Stack:**
    - TF-IDF Vectorization
    - Scikit-learn ML Models
    - Streamlit Frontend
    
    **Model Performance:**
    - Category: 21% accuracy
    - Priority: 26% accuracy
    
    *Low accuracy is expected for this balanced synthetic dataset.*
    """)
    
    st.divider()
    
    st.header("📝 Sample Tickets")
    samples = {
        "Billing Issue": "I was charged twice this month. Please refund the duplicate charge immediately.",
        "Refund Request": "I want a full refund for my recent purchase. The product doesn't work.",
        "Technical Issue": "The app crashes every time I try to open the settings page.",
        "Cancellation": "Please cancel my subscription immediately and confirm by email.",
        "Product Question": "What's the difference between Basic and Premium plans?"
    }
    
    selected_sample = st.selectbox("Try a sample:", [""] + list(samples.keys()))

# ── Main Content ────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📧 Enter Support Ticket")
    
    # Use sample if selected
    default_text = samples.get(selected_sample, "")
    
    ticket_text = st.text_area(
        "Ticket Description:",
        value=default_text,
        height=150,
        placeholder="Type or paste a customer support ticket here...",
        help="Enter the customer's message or issue description"
    )
    
    classify_btn = st.button("🔍 Classify Ticket", type="primary", use_container_width=True)

with col2:
    st.subheader("ℹ️ Quick Guide")
    st.info("""
    **How it works:**
    1. Enter ticket text
    2. Click "Classify Ticket"
    3. Get instant results:
       - Category
       - Priority
       - Recommended action
    """)

# ── Results Section ─────────────────────────────────────────
if classify_btn and ticket_text:
    with st.spinner("🤖 Analyzing ticket..."):
        result = predict_ticket(ticket_text, tfidf, cat_model, cat_enc, pri_model, pri_enc)
    
    if result:
        st.success("✅ Classification Complete!")
        
        # Main results
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📂 Category")
            st.markdown(f"## **{result['category']}**")
            st.progress(result['cat_confidence'])
            st.caption(f"Confidence: {result['cat_confidence']:.0%}")
        
        with col2:
            st.markdown("### 🎯 Priority")
            st.markdown(f"## **:{priority_color(result['priority'])}[{result['priority']}]**")
            st.progress(result['pri_confidence'])
            st.caption(f"Confidence: {result['pri_confidence']:.0%}")
        
        with col3:
            st.markdown("### 💡 Action")
            action = get_action(result['category'], result['priority'])
            st.markdown(f"**{action}**")
        
        st.divider()
        
        # Category breakdown chart
        st.subheader("📊 Category Probability Breakdown")
        
        breakdown = result['cat_breakdown']
        sorted_breakdown = dict(sorted(breakdown.items(), key=lambda x: x[1], reverse=True))
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(sorted_breakdown.values()),
                y=list(sorted_breakdown.keys()),
                orientation='h',
                marker=dict(
                    color=list(sorted_breakdown.values()),
                    colorscale='Blues',
                    showscale=False
                ),
                text=[f'{v:.0%}' for v in sorted_breakdown.values()],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            xaxis_title="Probability",
            yaxis_title="Category",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(tickformat='.0%', range=[0, max(sorted_breakdown.values()) * 1.15])
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Show cleaned text
        with st.expander("🔍 View Preprocessed Text"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original:**")
                st.code(ticket_text[:200] + '...' if len(ticket_text) > 200 else ticket_text)
            with col2:
                st.markdown("**Cleaned:**")
                st.code(result['cleaned_text'][:200] + '...' if len(result['cleaned_text']) > 200 else result['cleaned_text'])

elif classify_btn and not ticket_text:
    st.warning("⚠️ Please enter a ticket description first!")

# ── Footer ──────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>Built with ❤️ using Python, Scikit-learn, and Streamlit</p>
    <p><small>ML Course Project — Support Ticket Classification System</small></p>
</div>
""", unsafe_allow_html=True)
