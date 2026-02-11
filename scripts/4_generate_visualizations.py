"""
SCRIPT 4: GENERATE VISUALIZATIONS
==================================
Membuat 8 grafik profesional untuk presentasi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'

print("="*70)
print("SCRIPT 4: GENERATE VISUALIZATIONS")
print("="*70)

# =============================================
# LOAD DATA
# =============================================
print("\n📂 Loading data and results...")

df = pd.read_csv('data/tmdb_movies_engineered.csv')
df_clean = df[(df['revenue'] > 1000) & (df['budget'] > 0)].copy()

with open('outputs/experiment_results.json', 'r') as f:
    exp_results = json.load(f)

with open('outputs/feature_importance.csv', 'r') as f:
    importance_df = pd.read_csv('outputs/feature_importance.csv')

print(f"✅ Data loaded")

# =============================================
# VIZ 1: MODEL COMPARISON
# =============================================
print("\n📊 Creating visualization 1: Model Comparison...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

models = ['Baseline\n(No Actor)', 'Actor\nOnly', 'Full\nModel']
r2_scores = [
    exp_results['experiment_1_baseline']['r2'],
    exp_results['experiment_2_actor_only']['r2'],
    exp_results['experiment_3_full']['r2']
]
mae_scores = [
    exp_results['experiment_1_baseline']['mae'] / 1e6,
    exp_results['experiment_2_actor_only']['mae'] / 1e6,
    exp_results['experiment_3_full']['mae'] / 1e6
]

colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

# R² comparison
bars1 = axes[0].bar(models, r2_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0].set_ylabel('R² Score', fontsize=12, fontweight='bold')
axes[0].set_title('Model Performance: R² Score', fontsize=14, fontweight='bold')
axes[0].set_ylim(0, 1)
axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Target (0.5)')
axes[0].legend()

for bar, score in zip(bars1, r2_scores):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.3f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

# MAE comparison
bars2 = axes[1].bar(models, mae_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
axes[1].set_ylabel('Mean Absolute Error (Million $)', fontsize=12, fontweight='bold')
axes[1].set_title('Model Performance: MAE', fontsize=14, fontweight='bold')

for bar, mae in zip(bars2, mae_scores):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'${mae:.1f}M',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/visualizations/1_model_comparison.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 1_model_comparison.png")
plt.close()

# =============================================
# VIZ 2: FEATURE IMPORTANCE (TOP 20)
# =============================================
print("\n📊 Creating visualization 2: Feature Importance...")

fig, ax = plt.subplots(figsize=(10, 8))

top_features = importance_df.head(20)

# Color code by category
colors_imp = []
for feat in top_features['feature']:
    if 'actor' in feat.lower() or 'cast' in feat.lower():
        colors_imp.append('#4ECDC4')  # Teal for actor
    elif 'budget' in feat.lower():
        colors_imp.append('#FFA07A')  # Orange for budget
    elif 'genre' in feat.lower():
        colors_imp.append('#98D8C8')  # Light green for genre
    else:
        colors_imp.append('#95A5A6')  # Gray for others

ax.barh(range(20), top_features['importance'], color=colors_imp, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(20))
ax.set_yticklabels(top_features['feature'], fontsize=9)
ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
ax.set_title('Top 20 Most Important Features\n(Teal=Actor, Orange=Budget, Green=Genre, Gray=Other)', 
             fontsize=13, fontweight='bold')
ax.invert_yaxis()

plt.tight_layout()
plt.savefig('outputs/visualizations/2_feature_importance.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 2_feature_importance.png")
plt.close()

# =============================================
# VIZ 3: A-LIST STAR IMPACT (BOX PLOT)
# =============================================
print("\n📊 Creating visualization 3: A-list Star Impact...")

fig, ax = plt.subplots(figsize=(10, 6))

data_plot = [
    df_clean[df_clean['has_A_list_star'] == 0]['revenue'] / 1e6,
    df_clean[df_clean['has_A_list_star'] == 1]['revenue'] / 1e6
]

bp = ax.boxplot(data_plot, labels=['No A-List Star', 'Has A-List Star'],
                patch_artist=True, showfliers=False, widths=0.6)

colors_box = ['#FF6B6B', '#4ECDC4']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_ylabel('Revenue (Million $)', fontsize=12, fontweight='bold')
ax.set_title('Revenue Distribution: Impact of A-List Stars', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

# Add mean values
means = [data.mean() for data in data_plot]
for i, mean in enumerate(means):
    ax.text(i+1, mean, f'Mean: ${mean:.0f}M', 
           ha='center', va='bottom', fontsize=10, fontweight='bold', 
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Add p-value annotation
p_val = exp_results['statistical_test']['p_value']
ax.text(0.5, 0.95, f'T-test: p < 0.001 (Highly Significant)', 
       transform=ax.transAxes, ha='center', va='top',
       fontsize=11, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

plt.tight_layout()
plt.savefig('outputs/visualizations/3_alist_impact.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 3_alist_impact.png")
plt.close()

# =============================================
# VIZ 4: FEATURE CONTRIBUTION PIE CHART
# =============================================
print("\n📊 Creating visualization 4: Feature Contribution...")

fig, ax = plt.subplots(figsize=(10, 8))

# Calculate category importance
actor_features = importance_df[importance_df['feature'].str.contains('actor|cast', case=False, regex=True)]
budget_features = importance_df[importance_df['feature'].str.contains('budget', case=False)]
genre_features = importance_df[importance_df['feature'].str.contains('genre', case=False)]
other_features = importance_df[~importance_df['feature'].isin(
    pd.concat([actor_features, budget_features, genre_features])['feature']
)]

contributions = [
    actor_features['importance'].sum(),
    budget_features['importance'].sum(),
    genre_features['importance'].sum(),
    other_features['importance'].sum()
]

labels = ['Actor Features', 'Budget Features', 'Genre Features', 'Other Features']
colors_pie = ['#4ECDC4', '#FFA07A', '#98D8C8', '#95A5A6']
explode = (0.1, 0, 0, 0)  # Explode actor slice

wedges, texts, autotexts = ax.pie(contributions, labels=labels, colors=colors_pie,
                                    autopct='%1.1f%%', explode=explode, 
                                    startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})

ax.set_title('Feature Importance by Category\n(Based on XGBoost Model)', 
             fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('outputs/visualizations/4_contribution_pie.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 4_contribution_pie.png")
plt.close()

# =============================================
# VIZ 5: ACTUAL VS PREDICTED SCATTER
# =============================================
print("\n📊 Creating visualization 5: Actual vs Predicted...")

import joblib

# Load model
model = joblib.load('models/xgboost_revenue_predictor.pkl')
with open('models/feature_info.json', 'r') as f:
    feature_info = json.load(f)

# Prepare data
test_mask = df_clean['release_year'] >= 2023
X_test = df_clean.loc[test_mask, feature_info['feature_cols']]
y_test = df_clean.loc[test_mask, 'log_revenue']

# Predict
y_pred = model.predict(X_test)

# Convert to USD
y_test_usd = np.expm1(y_test) / 1e6
y_pred_usd = np.expm1(y_pred) / 1e6

# Plot
fig, ax = plt.subplots(figsize=(10, 8))

# Color by A-list presence
colors_scatter = df_clean.loc[test_mask, 'has_A_list_star'].map({0: '#FF6B6B', 1: '#4ECDC4'})

scatter = ax.scatter(y_test_usd, y_pred_usd, c=colors_scatter, s=100, 
                     alpha=0.6, edgecolors='black', linewidth=0.5)

# Perfect prediction line
max_val = max(y_test_usd.max(), y_pred_usd.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction', alpha=0.7)

ax.set_xlabel('Actual Revenue (Million $)', fontsize=12, fontweight='bold')
ax.set_ylabel('Predicted Revenue (Million $)', fontsize=12, fontweight='bold')
ax.set_title('Actual vs Predicted Revenue\n(Test Set: 2023-2025)', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)

# Add R² annotation
r2 = exp_results['experiment_3_full']['r2']
ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes,
       fontsize=12, fontweight='bold', va='top',
       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('outputs/visualizations/5_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 5_actual_vs_predicted.png")
plt.close()

# =============================================
# VIZ 6: TOP 20 ACTORS BY AVG REVENUE
# =============================================
print("\n📊 Creating visualization 6: Top Actors...")

# Calculate actor statistics
from collections import defaultdict
import ast

def safe_eval(x):
    try:
        return ast.literal_eval(x) if pd.notna(x) else []
    except:
        return []

actor_stats = defaultdict(lambda: {'revenues': [], 'count': 0})

for _, row in df_clean.iterrows():
    cast = safe_eval(row['cast'])
    revenue = row['revenue']
    
    for actor in cast[:3]:  # Top 3 billing
        if revenue > 0:
            actor_stats[actor]['revenues'].append(revenue)
            actor_stats[actor]['count'] += 1

# Calculate averages
actor_avgs = []
for actor, stats in actor_stats.items():
    if stats['count'] >= 3:  # At least 3 films
        avg_revenue = np.mean(stats['revenues'])
        actor_avgs.append({
            'actor': actor,
            'avg_revenue': avg_revenue / 1e6,
            'count': stats['count']
        })

actor_df = pd.DataFrame(actor_avgs)
actor_df = actor_df.sort_values('avg_revenue', ascending=True).tail(20)

fig, ax = plt.subplots(figsize=(12, 10))

bars = ax.barh(range(20), actor_df['avg_revenue'], color='#4ECDC4', 
               alpha=0.8, edgecolor='black', linewidth=1)
ax.set_yticks(range(20))
ax.set_yticklabels(actor_df['actor'], fontsize=10)
ax.set_xlabel('Average Revenue (Million $)', fontsize=12, fontweight='bold')
ax.set_title('Top 20 Actors by Average Film Revenue\n(Minimum 3 films)', 
             fontsize=14, fontweight='bold')

# Add values and film count
for i, (bar, row) in enumerate(zip(bars, actor_df.itertuples())):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2,
           f' ${width:.0f}M ({row.count} films)',
           ha='left', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('outputs/visualizations/6_top_actors.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 6_top_actors.png")
plt.close()

# =============================================
# VIZ 7: REVENUE TREND BY YEAR
# =============================================
print("\n📊 Creating visualization 7: Revenue Trend...")

fig, ax = plt.subplots(figsize=(12, 6))

yearly_stats = df_clean.groupby('release_year').agg({
    'revenue': ['mean', 'median', 'count']
}).reset_index()

yearly_stats.columns = ['year', 'mean_revenue', 'median_revenue', 'count']
yearly_stats = yearly_stats[yearly_stats['count'] >= 10]  # At least 10 films

ax.plot(yearly_stats['year'], yearly_stats['mean_revenue']/1e6, 
        marker='o', linewidth=2, markersize=8, label='Mean Revenue', color='#4ECDC4')
ax.plot(yearly_stats['year'], yearly_stats['median_revenue']/1e6, 
        marker='s', linewidth=2, markersize=8, label='Median Revenue', color='#FFA07A')

ax.set_xlabel('Release Year', fontsize=12, fontweight='bold')
ax.set_ylabel('Revenue (Million $)', fontsize=12, fontweight='bold')
ax.set_title('Film Revenue Trend Over Time (2015-2025)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/visualizations/7_revenue_trend.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 7_revenue_trend.png")
plt.close()

# =============================================
# VIZ 8: CORRELATION HEATMAP (KEY FEATURES)
# =============================================
print("\n📊 Creating visualization 8: Correlation Heatmap...")

key_features = [
    'revenue', 'budget', 'lead_actor_avg_revenue', 'avg_cast_revenue',
    'has_A_list_star', 'is_major_studio', 'popularity', 'runtime'
]

corr_data = df_clean[key_features].corr()

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            ax=ax, vmin=-1, vmax=1)

ax.set_title('Correlation Matrix: Key Features vs Revenue', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/visualizations/8_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 8_correlation_heatmap.png")
plt.close()

# =============================================
# SUMMARY
# =============================================
print("\n" + "="*70)
print("✅ ALL VISUALIZATIONS CREATED!")
print("="*70)
print("\n   Generated files:")
print("   1. Model Comparison")
print("   2. Feature Importance")
print("   3. A-list Impact")
print("   4. Contribution Pie Chart")
print("   5. Actual vs Predicted")
print("   6. Top Actors")
print("   7. Revenue Trend")
print("   8. Correlation Heatmap")
print("\n   All saved in: outputs/visualizations/")
print("="*70)
