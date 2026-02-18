# ============================================================
# FILE: src/preprocess.py
# PURPOSE: Clean the ticket text so ML models can understand it
# HOW TO RUN: python src/preprocess.py
# ============================================================

import re
import string
import pandas as pd
import os

# -------------------------------------------------------
# Stopwords — common words that don't help classification
# e.g. "the", "is", "my", "a" appear in ALL tickets equally
# -------------------------------------------------------
STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
    'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
    'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
    'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
    'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
    'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
    'very', 'just', 'will', 'should', 'would', 'could', 'shall', 'can',
    'may', 'might', 'must', 'now', 'hi', 'hello', 'hey', 'please', 'thank',
    'thanks', 'dear', 'regards', 'sincerely', 'team', 'also', 'get', 'got',
    'us', 'still', 'even', 'back', 'well', 'much', 'any', 'need', 'want',
    'use', 'used', 'using', 'make', 'made', 'way', 'like', 'know', 'see',
}


def clean_text(text):
    """
    Cleans raw ticket text for ML processing.

    Example:
        Input:  "URGENT!! My billing shows $29.99 charged TWICE. Help ASAP!"
        Output: "urgent billing show charg twice help asap"
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # 3. Remove emails
    text = re.sub(r'\S+@\S+\.\S+', '', text)

    # 4. Remove numbers and currency
    text = re.sub(r'[\$\€\£]?\d+\.?\d*', '', text)

    # 5. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # 6. Split into words
    tokens = text.split()

    # 7. Remove stopwords and very short words
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 2]

    # 8. Simple stemming — reduce words to root form
    #    e.g. "billing" → "bill", "charges" → "charg"
    def simple_stem(word):
        for suffix in ('ing', 'tion', 'ness', 'ment', 'ies', 'ied',
                       'ers', 'ed', 'er', 'es', 's'):
            if word.endswith(suffix) and len(word) - len(suffix) > 3:
                return word[:-len(suffix)]
        return word

    tokens = [simple_stem(w) for w in tokens]

    return ' '.join(tokens)


def preprocess_dataset():
    """
    Load the Kaggle CSV, clean text, handle missing values,
    and save the processed version ready for training.
    """

    print("=" * 60)
    print("  TEXT PREPROCESSING")
    print("=" * 60)

    # -------------------------------------------------------
    # Load raw data
    # -------------------------------------------------------
    print("\n📂 Loading customer_support_tickets.csv ...")
    df = pd.read_csv('customer_support_tickets.csv')
    print(f"✅ Loaded {len(df)} tickets")

    # -------------------------------------------------------
    # Select only the columns we need
    # -------------------------------------------------------
    df = df[['Ticket ID', 'Ticket Description',
             'Ticket Type', 'Ticket Priority']].copy()

    # -------------------------------------------------------
    # Handle missing values
    # -------------------------------------------------------
    before = len(df)

    # Drop rows where text or labels are missing
    df = df.dropna(subset=['Ticket Description', 'Ticket Type', 'Ticket Priority'])
    dropped = before - len(df)

    if dropped > 0:
        print(f"⚠️  Removed {dropped} rows with missing values")

    print(f"✅ {len(df)} tickets remaining after cleaning")

    # -------------------------------------------------------
    # Standardise label names (strip whitespace, title case)
    # -------------------------------------------------------
    df['Ticket Type']     = df['Ticket Type'].str.strip().str.title()
    df['Ticket Priority'] = df['Ticket Priority'].str.strip().str.title()

    # -------------------------------------------------------
    # Clean the ticket text
    # -------------------------------------------------------
    print(f"\n🔄 Cleaning ticket descriptions...")
    df['cleaned_text'] = df['Ticket Description'].apply(clean_text)

    # Remove any rows where cleaning left an empty string
    df = df[df['cleaned_text'].str.len() > 0]

    # -------------------------------------------------------
    # Show before/after example
    # -------------------------------------------------------
    print(f"\n📖 Cleaning example:")
    print(f"  BEFORE: {df['Ticket Description'].iloc[0][:120]}")
    print(f"  AFTER:  {df['cleaned_text'].iloc[0]}")

    # -------------------------------------------------------
    # Add useful extra columns
    # -------------------------------------------------------
    df['word_count'] = df['cleaned_text'].str.split().str.len()

    # -------------------------------------------------------
    # Save processed data
    # -------------------------------------------------------
    os.makedirs('data', exist_ok=True)
    output_path = 'data/cleaned_tickets.csv'
    df.to_csv(output_path, index=False)

    # -------------------------------------------------------
    # Summary
    # -------------------------------------------------------
    print(f"\n💾 Saved cleaned data to: {output_path}")
    print(f"\n📊 Final Dataset Summary:")
    print(f"   Total tickets : {len(df)}")
    print(f"   Avg word count: {df['word_count'].mean():.1f} words per ticket")

    print(f"\n   Ticket Types (Categories):")
    print(df['Ticket Type'].value_counts().to_string())

    print(f"\n   Ticket Priority:")
    print(df['Ticket Priority'].value_counts().to_string())

    return df


if __name__ == "__main__":
    df = preprocess_dataset()
    print("\n✅ Preprocessing complete!")
    print("➡️  Next: python src/train.py")
