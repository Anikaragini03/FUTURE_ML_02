# ============================================================
# FILE: src/generate_data.py
# PURPOSE: Load and explore your Kaggle CSV dataset
# HOW TO RUN: python src/generate_data.py
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import os

print("=" * 60)
print("  LOADING YOUR KAGGLE DATASET")
print("=" * 60)

# -------------------------------------------------------
# Load the CSV
# -------------------------------------------------------
df = pd.read_csv('customer_support_tickets.csv')

print(f"\n✅ Loaded {len(df)} tickets")
print(f"📋 Columns: {list(df.columns)}")

# -------------------------------------------------------
# Show basic info
# -------------------------------------------------------
print("\n" + "─" * 60)
print("  TICKET TYPE (Category) Distribution")
print("─" * 60)
print(df['Ticket Type'].value_counts().to_string())

print("\n" + "─" * 60)
print("  TICKET PRIORITY Distribution")
print("─" * 60)
print(df['Ticket Priority'].value_counts().to_string())

print("\n" + "─" * 60)
print("  MISSING VALUES")
print("─" * 60)
print(df[['Ticket Description', 'Ticket Type', 'Ticket Priority']].isnull().sum())

print("\n" + "─" * 60)
print("  SAMPLE TICKETS")
print("─" * 60)
for i in range(3):
    print(f"\n  Ticket #{i+1}:")
    print(f"  Type:        {df['Ticket Type'].iloc[i]}")
    print(f"  Priority:    {df['Ticket Priority'].iloc[i]}")
    print(f"  Description: {str(df['Ticket Description'].iloc[i])[:120]}...")

# -------------------------------------------------------
# Save charts
# -------------------------------------------------------
os.makedirs('models', exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Dataset Overview', fontsize=14, fontweight='bold')

# Category chart
cat_counts = df['Ticket Type'].value_counts()
axes[0].bar(cat_counts.index, cat_counts.values, color='#2196F3', edgecolor='white')
axes[0].set_title('Ticket Categories')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=20)

# Priority chart
pri_counts = df['Ticket Priority'].value_counts()
colors = {'High': '#f44336', 'Medium': '#FF9800', 'Low': '#4CAF50',
          'Critical': '#9C27B0'}
bar_colors = [colors.get(p, '#2196F3') for p in pri_counts.index]
axes[1].bar(pri_counts.index, pri_counts.values, color=bar_colors, edgecolor='white')
axes[1].set_title('Ticket Priority')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.savefig('models/dataset_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n📊 Chart saved: models/dataset_overview.png")

print("\n✅ Dataset exploration complete!")
print("➡️  Next: python src/preprocess.py")
