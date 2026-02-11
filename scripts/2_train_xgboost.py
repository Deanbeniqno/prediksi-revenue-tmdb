"""
SCRIPT 2: TRAIN XGBOOST MODEL
==============================
Train single XGBoost model dengan hyperparameter tuning
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("SCRIPT 2: TRAIN XGBOOST MODEL")
print("="*70)

# =============================================
# 1. LOAD DATA
# =============================================
print("\n📂 Loading engineered data...")
df = pd.read_csv('data/tmdb_movies_engineered.csv')
print(f"✅ Loaded {len(df)} films with {df.shape[1]} columns")

# =============================================
# 2. PREPARE FEATURES & TARGET
# =============================================
print("\n🎯 Preparing features and target...")

# Filter: keep only films with valid revenue
df_clean = df[(df['revenue'] > 1000) & (df['budget'] > 0)].copy()
print(f"   Clean data: {len(df_clean)} films")

# Define feature groups
exclude_cols = [
    'id', 'title', 'revenue', 'log_revenue', 'release_date',
    'cast', 'director', 'genres', 'production_companies', 'genres_list'
]

feature_cols = [col for col in df_clean.columns if col not in exclude_cols]

X = df_clean[feature_cols]
y = df_clean['log_revenue']

print(f"   Features: {len(feature_cols)}")
print(f"   Target: log_revenue")

# Categorize features for analysis
actor_features = [col for col in feature_cols if 'actor' in col.lower() or 'cast' in col.lower()]
budget_features = [col for col in feature_cols if 'budget' in col.lower() or 'studio' in col.lower()]
genre_features = [col for col in feature_cols if 'genre' in col.lower()]

print(f"\n   Feature breakdown:")
print(f"   - Actor features: {len(actor_features)}")
print(f"   - Budget features: {len(budget_features)}")
print(f"   - Genre features: {len(genre_features)}")

# =============================================
# 3. TRAIN/VAL/TEST SPLIT (TIME-BASED)
# =============================================
print("\n📊 Splitting data (time-based)...")

# Time-based split
train_mask = df_clean['release_year'] <= 2022
val_mask = df_clean['release_year'] == 2023
test_mask = df_clean['release_year'] >= 2024

X_train = X[train_mask]
y_train = y[train_mask]
X_val = X[val_mask]
y_val = y[val_mask]
X_test = X[test_mask]
y_test = y[test_mask]

print(f"   Train: {len(X_train)} films (2015-2022)")
print(f"   Val:   {len(X_val)} films (2023)")
print(f"   Test:  {len(X_test)} films (2024-2025)")

# =============================================
# 4. HYPERPARAMETER TUNING
# =============================================
print("\n🔧 Hyperparameter tuning with GridSearch...")

# Define parameter grid
param_grid = {
    'max_depth': [6, 8, 10],
    'learning_rate': [0.05, 0.1],
    'n_estimators': [300, 500],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# Base model
xgb_base = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)

# GridSearch
grid_search = GridSearchCV(
    xgb_base,
    param_grid,
    cv=3,
    scoring='r2',
    verbose=1,
    n_jobs=-1
)

print("   Running GridSearch (this may take 5-10 minutes)...")
grid_search.fit(X_train, y_train)

print(f"\n✅ Best parameters found:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")

# =============================================
# 5. TRAIN FINAL MODEL
# =============================================
print("\n🚀 Training final model with best parameters...")

best_params = grid_search.best_params_
model = xgb.XGBRegressor(
    **best_params,
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)

model.set_params(early_stopping_rounds=50)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=True
)

print("✅ Training completed!")

# =============================================
# 6. EVALUATE MODEL
# =============================================
print("\n📈 Evaluating model performance...")

def evaluate_model(model, X, y, name):
    """Evaluate model on a dataset"""
    y_pred_log = model.predict(X)
    
    # Metrics on log scale
    r2 = r2_score(y, y_pred_log)
    rmse = np.sqrt(mean_squared_error(y, y_pred_log))
    
    # Metrics on original scale (USD)
    y_actual_usd = np.expm1(y)
    y_pred_usd = np.expm1(y_pred_log)
    mae_usd = mean_absolute_error(y_actual_usd, y_pred_usd)
    mape = np.mean(np.abs((y_actual_usd - y_pred_usd) / y_actual_usd)) * 100
    
    print(f"\n   {name}:")
    print(f"   - R² Score: {r2:.4f}")
    print(f"   - RMSE (log): {rmse:.4f}")
    print(f"   - MAE (USD): ${mae_usd:,.0f}")
    print(f"   - MAPE: {mape:.2f}%")
    
    return {
        'r2': r2,
        'rmse': rmse,
        'mae_usd': mae_usd,
        'mape': mape,
        'predictions': y_pred_usd.tolist()
    }

# Evaluate on all sets
results = {}
results['train'] = evaluate_model(model, X_train, y_train, "Training Set")
results['val'] = evaluate_model(model, X_val, y_val, "Validation Set")
results['test'] = evaluate_model(model, X_test, y_test, "Test Set")

# Cross-validation (FIXED: use a separate model WITHOUT early stopping)
print("\n   Cross-Validation (5-fold):")

# Create a fresh model for CV (do NOT set early_stopping_rounds here)
cv_model = xgb.XGBRegressor(
    **best_params,
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)

cv_scores = cross_val_score(
    cv_model,
    X_train,
    y_train,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

print(f"   - Mean R²: {cv_scores.mean():.4f}")
print(f"   - Std R²: {cv_scores.std():.4f}")
results['cv_mean'] = float(cv_scores.mean())
results['cv_std'] = float(cv_scores.std())


# =============================================
# 7. FEATURE IMPORTANCE
# =============================================
print("\n🔍 Analyzing feature importance...")

# Get feature importance
importance_dict = {
    'feature': feature_cols,
    'importance': model.feature_importances_
}

importance_df = pd.DataFrame(importance_dict)
importance_df = importance_df.sort_values('importance', ascending=False)

print("\n   Top 20 Most Important Features:")
for i, row in importance_df.head(20).iterrows():
    category = "🎬 Actor" if row['feature'] in actor_features else \
               "💰 Budget" if row['feature'] in budget_features else \
               "🎭 Genre" if row['feature'] in genre_features else \
               "📊 Other"
    print(f"   {category:12} {row['feature']:35} {row['importance']:.4f}")

# Save importance
importance_df.to_csv('outputs/feature_importance.csv', index=False)

# Calculate category contributions
actor_importance = importance_df[importance_df['feature'].isin(actor_features)]['importance'].sum()
budget_importance = importance_df[importance_df['feature'].isin(budget_features)]['importance'].sum()
genre_importance = importance_df[importance_df['feature'].isin(genre_features)]['importance'].sum()
total_importance = importance_df['importance'].sum()

print(f"\n   Feature Category Importance:")
print(f"   - Actor features: {actor_importance/total_importance*100:.1f}%")
print(f"   - Budget features: {budget_importance/total_importance*100:.1f}%")
print(f"   - Genre features: {genre_importance/total_importance*100:.1f}%")

results['feature_importance'] = {
    'actor_pct': actor_importance/total_importance*100,
    'budget_pct': budget_importance/total_importance*100,
    'genre_pct': genre_importance/total_importance*100
}

# =============================================
# 8. SAVE MODEL & RESULTS
# =============================================
print("\n💾 Saving model and results...")

# Save model
model_path = 'models/xgboost_revenue_predictor.pkl'
joblib.dump(model, model_path)
print(f"   ✅ Model saved: {model_path}")

# Save feature columns
feature_info = {
    'feature_cols': feature_cols,
    'actor_features': actor_features,
    'budget_features': budget_features,
    'genre_features': genre_features
}
with open('models/feature_info.json', 'w') as f:
    json.dump(feature_info, f, indent=2)
print(f"   ✅ Feature info saved: models/feature_info.json")

# Save results
with open('outputs/model_performance.json', 'w') as f:
    # Convert numpy types to native Python types
    results_clean = {
        k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv 
            for kk, vv in v.items() if kk != 'predictions'}
        if isinstance(v, dict) else float(v)
        for k, v in results.items()
    }
    json.dump(results_clean, f, indent=2)
print(f"   ✅ Results saved: outputs/model_performance.json")

# =============================================
# 9. SUMMARY
# =============================================
print("\n" + "="*70)
print("✅ MODEL TRAINING COMPLETED!")
print("="*70)
print(f"\n📊 FINAL PERFORMANCE:")
print(f"   Test R² Score: {results['test']['r2']:.4f}")
print(f"   Test MAE: ${results['test']['mae_usd']:,.0f}")
print(f"   Test MAPE: {results['test']['mape']:.2f}%")
print(f"\n🎬 Actor Features Importance: {results['feature_importance']['actor_pct']:.1f}%")
print(f"💰 Budget Features Importance: {results['feature_importance']['budget_pct']:.1f}%")
print(f"\n✅ Model ready for deployment!")
print("="*70)
