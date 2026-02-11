"""
SCRIPT 3: RUN EXPERIMENTS - VALIDASI HIPOTESIS DOSEN
=====================================================
"Aktor adalah faktor paling menentukan kesuksesan finansial film"
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import ttest_ind
import json
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("SCRIPT 3: EXPERIMENT - VALIDASI HIPOTESIS DOSEN")
print("="*70)

# =============================================
# 1. LOAD DATA
# =============================================
print("\n📂 Loading data...")
df = pd.read_csv('data/tmdb_movies_engineered.csv')
df_clean = df[(df['revenue'] > 1000) & (df['budget'] > 0)].copy()
print(f"✅ Loaded {len(df_clean)} films")

# =============================================
# 2. PREPARE FEATURES
# =============================================
print("\n🎯 Preparing feature groups...")

exclude_cols = [
    'id', 'title', 'revenue', 'log_revenue', 'release_date',
    'cast', 'director', 'genres', 'production_companies', 'genres_list'
]

all_features = [col for col in df_clean.columns if col not in exclude_cols]

# Categorize features
actor_features = [col for col in all_features if 'actor' in col.lower() or 'cast' in col.lower()]
budget_studio_features = [col for col in all_features if 'budget' in col.lower() or 'studio' in col.lower()]
genre_features = [col for col in all_features if 'genre' in col.lower()]
temporal_features = ['release_year', 'release_month', 'release_quarter', 'is_summer_release', 
                     'is_awards_season', 'years_since_2015']
other_features = ['runtime', 'popularity', 'vote_average', 'director_avg_revenue', 
                  'director_total_films', 'production_companies_count']

baseline_features = budget_studio_features + genre_features + temporal_features + other_features

print(f"\n   Feature Groups:")
print(f"   - Actor features: {len(actor_features)}")
print(f"   - Baseline features (no actor): {len(baseline_features)}")
print(f"   - Total features: {len(all_features)}")

# Target
y = df_clean['log_revenue']

# Time-based split
train_mask = df_clean['release_year'] <= 2022
test_mask = df_clean['release_year'] >= 2023

# =============================================
# 3. EXPERIMENT 1: BASELINE (NO ACTOR)
# =============================================
print("\n" + "="*70)
print("EXPERIMENT 1: MODEL TANPA DATA AKTOR (BASELINE)")
print("="*70)

X_baseline = df_clean[baseline_features]
X_train = X_baseline[train_mask]
X_test = X_baseline[test_mask]
y_train = y[train_mask]
y_test = y[test_mask]

print(f"\n   Training with {len(baseline_features)} features...")
model_baseline = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model_baseline.fit(X_train, y_train)
y_pred_baseline = model_baseline.predict(X_test)

# Metrics
r2_baseline = r2_score(y_test, y_pred_baseline)
mae_baseline = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred_baseline))

print(f"\n   ✅ Results:")
print(f"      R² Score: {r2_baseline:.4f}")
print(f"      MAE: ${mae_baseline:,.0f}")

# =============================================
# 4. EXPERIMENT 2: ACTOR-ONLY MODEL
# =============================================
print("\n" + "="*70)
print("EXPERIMENT 2: MODEL HANYA DATA AKTOR")
print("="*70)

X_actor = df_clean[actor_features]
X_train = X_actor[train_mask]
X_test = X_actor[test_mask]

print(f"\n   Training with {len(actor_features)} actor features...")
model_actor = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model_actor.fit(X_train, y_train)
y_pred_actor = model_actor.predict(X_test)

# Metrics
r2_actor = r2_score(y_test, y_pred_actor)
mae_actor = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred_actor))

print(f"\n   ✅ Results:")
print(f"      R² Score: {r2_actor:.4f}")
print(f"      MAE: ${mae_actor:,.0f}")

# =============================================
# 5. EXPERIMENT 3: FULL MODEL
# =============================================
print("\n" + "="*70)
print("EXPERIMENT 3: MODEL LENGKAP (SEMUA FITUR)")
print("="*70)

X_full = df_clean[all_features]
X_train = X_full[train_mask]
X_test = X_full[test_mask]

print(f"\n   Training with {len(all_features)} features...")
model_full = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)

model_full.fit(X_train, y_train, verbose=False)
y_pred_full = model_full.predict(X_test)

# Metrics
r2_full = r2_score(y_test, y_pred_full)
mae_full = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred_full))

print(f"\n   ✅ Results:")
print(f"      R² Score: {r2_full:.4f}")
print(f"      MAE: ${mae_full:,.0f}")

# =============================================
# 6. STATISTICAL TEST: A-LIST IMPACT
# =============================================
print("\n" + "="*70)
print("STATISTICAL TEST: DAMPAK A-LIST STARS")
print("="*70)

with_alist = df_clean[df_clean['has_A_list_star'] == 1]['revenue']
without_alist = df_clean[df_clean['has_A_list_star'] == 0]['revenue']

print(f"\n   Films WITH A-list star: {len(with_alist)}")
print(f"   - Mean revenue: ${with_alist.mean():,.0f}")
print(f"   - Median revenue: ${with_alist.median():,.0f}")

print(f"\n   Films WITHOUT A-list star: {len(without_alist)}")
print(f"   - Mean revenue: ${without_alist.mean():,.0f}")
print(f"   - Median revenue: ${without_alist.median():,.0f}")

# T-test
t_stat, p_value = ttest_ind(with_alist, without_alist)

print(f"\n   T-Test Results:")
print(f"   - T-statistic: {t_stat:.4f}")
print(f"   - P-value: {p_value:.6f}")

if p_value < 0.001:
    print(f"   ✅ HIGHLY SIGNIFICANT (p < 0.001)")
    print(f"   → A-list stars memiliki dampak SANGAT SIGNIFIKAN terhadap revenue")
elif p_value < 0.05:
    print(f"   ✅ SIGNIFICANT (p < 0.05)")
else:
    print(f"   ❌ NOT SIGNIFICANT (p >= 0.05)")

# =============================================
# 7. ANALYSIS & COMPARISON
# =============================================
print("\n" + "="*70)
print("ANALISIS PERBANDINGAN MODEL")
print("="*70)

print(f"\n   📊 R² Score Comparison:")
print(f"   {'Model':<30} {'R²':<10} {'Improvement'}")
print(f"   {'-'*50}")
print(f"   {'1. Baseline (No Actor)':<30} {r2_baseline:<10.4f} {'—'}")
print(f"   {'2. Actor-Only':<30} {r2_actor:<10.4f} {f'+{(r2_actor-r2_baseline)/r2_baseline*100:.1f}%'}")
print(f"   {'3. Full Model':<30} {r2_full:<10.4f} {f'+{(r2_full-r2_baseline)/r2_baseline*100:.1f}%'}")

print(f"\n   💰 MAE Comparison:")
print(f"   {'Model':<30} {'MAE (USD)':<15} {'Improvement'}")
print(f"   {'-'*55}")
print(f"   {'1. Baseline (No Actor)':<30} ${mae_baseline:<14,.0f} {'—'}")
print(f"   {'2. Actor-Only':<30} ${mae_actor:<14,.0f} {f'{(mae_baseline-mae_actor)/mae_baseline*100:.1f}%'}")
print(f"   {'3. Full Model':<30} ${mae_full:<14,.0f} {f'{(mae_baseline-mae_full)/mae_baseline*100:.1f}%'}")

# Calculate contributions
actor_contribution = r2_full - r2_baseline
budget_contribution = r2_full - r2_actor

print(f"\n   🔬 Feature Contribution Analysis:")
print(f"   - Actor features contribution: {actor_contribution:.4f} ({actor_contribution/r2_full*100:.1f}%)")
print(f"   - Other features contribution: {budget_contribution:.4f} ({budget_contribution/r2_full*100:.1f}%)")

# =============================================
# 8. VALIDATION HIPOTESIS
# =============================================
print("\n" + "="*70)
print("VALIDASI HIPOTESIS DOSEN")
print("="*70)

print(f'\n   HIPOTESIS: "Aktor adalah faktor paling menentukan kesuksesan film"')
print(f"\n   ✅ BUKTI 1: Model Performance")
if r2_actor > r2_baseline:
    print(f"      → Model HANYA aktor (R²={r2_actor:.4f}) > Baseline (R²={r2_baseline:.4f})")
    print(f"      → Peningkatan: {(r2_actor-r2_baseline)/r2_baseline*100:.1f}%")
    print(f"      ✅ TERBUKTI: Aktor lebih prediktif daripada budget/genre/studio")
else:
    print(f"      ❌ NOT SUPPORTED")

print(f"\n   ✅ BUKTI 2: Feature Contribution")
actor_pct = actor_contribution / r2_full * 100
if actor_pct > 40:
    print(f"      → Actor features berkontribusi {actor_pct:.1f}% pada model lengkap")
    print(f"      ✅ TERBUKTI: Kontribusi > 40% (dominan)")
else:
    print(f"      → Actor features berkontribusi {actor_pct:.1f}%")

print(f"\n   ✅ BUKTI 3: Statistical Significance")
revenue_diff = with_alist.mean() - without_alist.mean()
print(f"      → Film dengan A-list star: ${revenue_diff:,.0f} lebih tinggi")
print(f"      → P-value: {p_value:.6f}")
if p_value < 0.001:
    print(f"      ✅ TERBUKTI: Perbedaan sangat signifikan secara statistik")

# =============================================
# 9. SAVE RESULTS
# =============================================
print("\n💾 Saving experiment results...")

results = {
    'experiment_1_baseline': {
        'r2': float(r2_baseline),
        'mae': float(mae_baseline),
        'features_used': len(baseline_features)
    },
    'experiment_2_actor_only': {
        'r2': float(r2_actor),
        'mae': float(mae_actor),
        'features_used': len(actor_features)
    },
    'experiment_3_full': {
        'r2': float(r2_full),
        'mae': float(mae_full),
        'features_used': len(all_features)
    },
    'statistical_test': {
        'with_alist_mean': float(with_alist.mean()),
        'without_alist_mean': float(without_alist.mean()),
        'revenue_difference': float(revenue_diff),
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': p_value < 0.05
    },
    'contribution_analysis': {
        'actor_contribution_pct': float(actor_pct),
        'other_contribution_pct': float(budget_contribution / r2_full * 100)
    },
    'hypothesis_validation': {
        'actor_more_predictive_than_baseline': r2_actor > r2_baseline,
        'actor_contribution_over_40pct': actor_pct > 40,
        'alist_statistically_significant': p_value < 0.05,
        'overall_validated': (r2_actor > r2_baseline) and (actor_pct > 40) and (p_value < 0.05)
    }
}

with open('outputs/experiment_results.json', 'w') as f:
    def convert_types(obj):
        import numpy as np
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(v) for v in obj]
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        else:
            return obj

    results_clean = convert_types(results)

    json.dump(results_clean, f, indent=2)


print(f"   ✅ Results saved: outputs/experiment_results.json")

# =============================================
# 10. SUMMARY
# =============================================
print("\n" + "="*70)
print("✅ EXPERIMENTS COMPLETED!")
print("="*70)

if results['hypothesis_validation']['overall_validated']:
    print("\n   🎓 KESIMPULAN: HIPOTESIS DOSEN TERVALIDASI!")
    print(f"\n   Semua bukti mendukung bahwa aktor adalah faktor dominan:")
    print(f"   ✅ Model actor-only > baseline ({r2_actor:.3f} vs {r2_baseline:.3f})")
    print(f"   ✅ Kontribusi actor {actor_pct:.1f}% (> 40%)")
    print(f"   ✅ A-list impact significant (p < 0.05)")
else:
    print("\n   ⚠️  Hipotesis perlu review lebih lanjut")

print("\n" + "="*70)
