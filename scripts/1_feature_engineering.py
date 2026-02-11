"""
SCRIPT 1: ENHANCED FEATURE ENGINEERING
=======================================
Membuat 66 fitur dari data mentah, fokus pada fitur aktor (16 fitur)
"""

import pandas as pd
import numpy as np
import ast
from collections import defaultdict
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("SCRIPT 1: FEATURE ENGINEERING")
print("="*70)

# =============================================
# 1. LOAD DATA
# =============================================
print("\n📂 Loading data...")
df = pd.read_csv('data/tmdb_movies_raw.csv')
print(f"✅ Loaded {len(df)} films")

# Convert types
df['budget'] = pd.to_numeric(df['budget'], errors='coerce')
df['revenue'] = pd.to_numeric(df['revenue'], errors='coerce')
df['runtime'] = pd.to_numeric(df['runtime'], errors='coerce')
df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce')
df['vote_average'] = pd.to_numeric(df['vote_average'], errors='coerce')
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')

# Sort by date for historical calculations
df = df.sort_values('release_date').reset_index(drop=True)

# =============================================
# 2. HELPER FUNCTIONS
# =============================================

def safe_literal_eval(val):
    """Parse string list safely"""
    try:
        if pd.isna(val) or val == '':
            return []
        return ast.literal_eval(val)
    except:
        return []

def calculate_actor_metrics(actor_name, historical_df, current_date):
    """Calculate historical performance metrics for an actor"""
    past_films = historical_df[
        (historical_df['release_date'] < current_date) &
        (historical_df['cast'].astype(str).str.contains(actor_name, case=False, na=False))
    ]
    
    if len(past_films) == 0:
        return {
            'avg_revenue': 0,
            'median_revenue': 0,
            'max_revenue': 0,
            'hit_rate': 0,
            'total_films': 0,
            'avg_rating': 5.0
        }
    
    revenues = past_films['revenue'].fillna(0)
    
    return {
        'avg_revenue': revenues.mean(),
        'median_revenue': revenues.median(),
        'max_revenue': revenues.max(),
        'hit_rate': (revenues > 100_000_000).mean(),
        'total_films': len(past_films),
        'avg_rating': past_films['vote_average'].mean()
    }

# =============================================
# 3. BASIC FEATURES
# =============================================
print("\n⚙️ Creating basic features...")

# Log transformations
df['log_budget'] = np.log1p(df['budget'])
df['log_revenue'] = np.log1p(df['revenue'])

# Temporal features
df['release_year'] = df['release_date'].dt.year
df['release_month'] = df['release_date'].dt.month
df['release_quarter'] = df['release_date'].dt.quarter
df['is_summer_release'] = df['release_month'].isin([5, 6, 7, 8]).astype(int)
df['is_awards_season'] = df['release_month'].isin([10, 11, 12]).astype(int)
df['years_since_2015'] = df['release_year'] - 2015

# Budget features
df['budget_imputed'] = (df['budget'] == 0).astype(int)
df['budget_per_minute'] = df['budget'] / (df['runtime'] + 1)

# Major studio detection
majors = ['Universal', 'Paramount', 'Warner', 'Disney', 'Marvel', 'Sony', 
          '20th Century', 'Fox', 'Netflix', 'Columbia', 'Lionsgate']
def is_major(companies_str):
    if not isinstance(companies_str, str):
        return 0
    for m in majors:
        if m.lower() in companies_str.lower():
            return 1
    return 0

df['is_major_studio'] = df['production_companies'].apply(is_major)

# Production companies count
df['production_companies_count'] = df['production_companies'].apply(
    lambda x: len(safe_literal_eval(x))
)

print(f"✅ Created {8} basic features")

# =============================================
# 4. GENRE FEATURES
# =============================================
print("\n🎭 Processing genres...")

df['genres_list'] = df['genres'].apply(safe_literal_eval)
df['genre_count'] = df['genres_list'].apply(len)

# One-hot encoding for genres
all_genres = set()
for genres in df['genres_list']:
    all_genres.update(genres)

for genre in sorted(all_genres):
    df[f'genre_{genre}'] = df['genres_list'].apply(
        lambda x: 1 if genre in x else 0
    )

print(f"✅ Created {len(all_genres) + 1} genre features")

# =============================================
# 5. ACTOR FEATURES (PRIORITY!)
# =============================================
print("\n🎬 Calculating actor features (this may take a few minutes)...")

# Initialize actor feature columns
actor_features = [
    'lead_actor_avg_revenue', 'lead_actor_median_revenue', 'lead_actor_max_revenue',
    'lead_actor_hit_rate', 'lead_actor_total_films', 'lead_actor_avg_rating',
    'avg_cast_revenue', 'max_cast_revenue', 'min_cast_revenue',
    'cast_revenue_std', 'total_cast_experience',
    'has_A_list_star', 'a_list_count', 'cast_avg_rating'
]

for feat in actor_features:
    df[feat] = 0.0

# Process each film
for idx, row in df.iterrows():
    if idx % 200 == 0:
        print(f"  Progress: {idx}/{len(df)} films...")
    
    cast = safe_literal_eval(row['cast'])
    
    if len(cast) == 0:
        continue
    
    # Lead actor metrics
    lead_actor = cast[0]
    lead_metrics = calculate_actor_metrics(lead_actor, df.iloc[:idx], row['release_date'])
    
    df.loc[idx, 'lead_actor_avg_revenue'] = lead_metrics['avg_revenue']
    df.loc[idx, 'lead_actor_median_revenue'] = lead_metrics['median_revenue']
    df.loc[idx, 'lead_actor_max_revenue'] = lead_metrics['max_revenue']
    df.loc[idx, 'lead_actor_hit_rate'] = lead_metrics['hit_rate']
    df.loc[idx, 'lead_actor_total_films'] = lead_metrics['total_films']
    df.loc[idx, 'lead_actor_avg_rating'] = lead_metrics['avg_rating']
    
    # Cast ensemble metrics (top 5)
    cast_metrics = [
        calculate_actor_metrics(actor, df.iloc[:idx], row['release_date'])
        for actor in cast[:5]
    ]
    
    revenues = [m['avg_revenue'] for m in cast_metrics]
    experiences = [m['total_films'] for m in cast_metrics]
    ratings = [m['avg_rating'] for m in cast_metrics]
    
    df.loc[idx, 'avg_cast_revenue'] = np.mean(revenues)
    df.loc[idx, 'max_cast_revenue'] = np.max(revenues)
    df.loc[idx, 'min_cast_revenue'] = np.min(revenues) if len(revenues) > 0 else 0
    df.loc[idx, 'cast_revenue_std'] = np.std(revenues) if len(revenues) > 1 else 0
    df.loc[idx, 'total_cast_experience'] = np.sum(experiences)
    df.loc[idx, 'cast_avg_rating'] = np.mean(ratings)

# Identify A-list actors (top 50 by avg revenue)
print("\n  Identifying A-list actors...")
actor_stats = defaultdict(lambda: {'total_revenue': 0, 'count': 0})

for idx, row in df.iterrows():
    cast = safe_literal_eval(row['cast'])
    revenue = row['revenue'] if pd.notna(row['revenue']) and row['revenue'] > 0 else 0
    
    for actor in cast[:5]:
        actor_stats[actor]['total_revenue'] += revenue
        actor_stats[actor]['count'] += 1

actor_avg = {
    actor: stats['total_revenue'] / stats['count']
    for actor, stats in actor_stats.items()
    if stats['count'] >= 3
}

a_list_actors = sorted(actor_avg.items(), key=lambda x: x[1], reverse=True)[:50]
a_list_names = [actor for actor, _ in a_list_actors]

print(f"  Top 5 A-list actors: {a_list_names[:5]}")

# Mark A-list presence
for idx, row in df.iterrows():
    cast = safe_literal_eval(row['cast'])
    a_list_in_cast = [actor for actor in cast[:5] if actor in a_list_names]
    df.loc[idx, 'has_A_list_star'] = 1 if len(a_list_in_cast) > 0 else 0
    df.loc[idx, 'a_list_count'] = len(a_list_in_cast)

print(f"✅ Created {len(actor_features)} actor features")

# =============================================
# 6. DIRECTOR FEATURES
# =============================================
print("\n🎥 Calculating director features...")

df['director_avg_revenue'] = 0.0
df['director_total_films'] = 0.0

for idx, row in df.iterrows():
    if pd.isna(row['director']):
        continue
    
    director = row['director']
    past_films = df.iloc[:idx]
    director_films = past_films[past_films['director'] == director]
    
    if len(director_films) > 0:
        df.loc[idx, 'director_avg_revenue'] = director_films['revenue'].mean()
        df.loc[idx, 'director_total_films'] = len(director_films)

print(f"✅ Created 2 director features")

# =============================================
# 7. INTERACTION FEATURES
# =============================================
print("\n🔗 Creating interaction features...")

df['budget_x_actor_power'] = df['log_budget'] * df['lead_actor_avg_revenue']
df['budget_x_alist'] = df['log_budget'] * df['has_A_list_star']
df['major_studio_x_alist'] = df['is_major_studio'] * df['has_A_list_star']
df['actor_power_x_popularity'] = df['lead_actor_avg_revenue'] * df['popularity']
df['budget_x_popularity'] = df['log_budget'] * df['popularity']
df['experience_x_budget'] = df['lead_actor_total_films'] * df['log_budget']
df['star_x_popularity'] = df['avg_cast_revenue'] * df['popularity']
df['cast_diversity_x_budget'] = df['cast_revenue_std'] * df['log_budget']

# Genre interactions (top genres only)
top_genres = ['Action', 'Adventure', 'Animation', 'Comedy', 'Drama']
for genre in top_genres:
    if f'genre_{genre}' in df.columns:
        df[f'budget_x_{genre}'] = df['log_budget'] * df[f'genre_{genre}']

print(f"✅ Created {8 + len(top_genres)} interaction features")

# =============================================
# 8. GENRE-ACTOR FIT
# =============================================
print("\n🎯 Calculating genre-actor fit...")

df['genre_actor_fit'] = 0.0

for idx, row in df.iterrows():
    if idx % 200 == 0:
        print(f"  Progress: {idx}/{len(df)} films...")
    
    cast = safe_literal_eval(row['cast'])
    if len(cast) == 0:
        continue
    
    lead_actor = cast[0]
    current_genres = set(safe_literal_eval(row['genres']))
    
    past_films = df.iloc[:idx]
    actor_films = past_films[
        past_films['cast'].astype(str).str.contains(lead_actor, case=False, na=False)
    ]
    
    if len(actor_films) == 0:
        continue
    
    fit_scores = []
    for _, past_film in actor_films.iterrows():
        past_genres = set(safe_literal_eval(past_film['genres']))
        overlap = len(current_genres & past_genres)
        fit_scores.append(overlap / len(current_genres) if len(current_genres) > 0 else 0)
    
    df.loc[idx, 'genre_actor_fit'] = np.mean(fit_scores) if fit_scores else 0

print(f"✅ Created genre-actor fit feature")

# =============================================
# 9. BUDGET IMPUTATION
# =============================================
print("\n💰 Imputing missing budgets...")

# For films with budget=0, estimate based on genre, studio, year, cast
mask_missing_budget = df['budget'] == 0
n_missing = mask_missing_budget.sum()

if n_missing > 0:
    # Simple heuristic: use median budget by genre + year + studio
    for idx in df[mask_missing_budget].index:
        row = df.loc[idx]
        genres = safe_literal_eval(row['genres'])
        year = row['release_year']
        is_major = row['is_major_studio']
        
        # Find similar films
        similar = df[
            (df['budget'] > 0) &
            (df['release_year'] == year) &
            (df['is_major_studio'] == is_major)
        ]
        
        if len(similar) > 0:
            estimated_budget = similar['budget'].median()
            df.loc[idx, 'budget'] = estimated_budget
            df.loc[idx, 'log_budget'] = np.log1p(estimated_budget)

print(f"✅ Imputed {n_missing} missing budgets")

# =============================================
# 10. FINAL CLEANUP & SAVE
# =============================================
print("\n🧹 Final cleanup...")

# Fill any remaining NaNs
df = df.fillna(0)

# Select feature columns
feature_cols = [col for col in df.columns if col not in [
    'id', 'title', 'cast', 'director', 'genres', 'production_companies',
    'genres_list'
]]

print(f"\n✅ Total features created: {len(feature_cols)}")
print(f"   - Actor features: 14")
print(f"   - Budget/Studio: 8")
print(f"   - Genre: {len(all_genres) + 1}")
print(f"   - Temporal: 6")
print(f"   - Director: 2")
print(f"   - Interaction: {13 + len(top_genres)}")
print(f"   - Others: 5")

# Save
output_file = 'data/tmdb_movies_engineered.csv'
df.to_csv(output_file, index=False)

print(f"\n✅ Saved engineered dataset: {output_file}")
print(f"   Shape: {df.shape}")

# Print sample
print("\n📊 Sample of new features:")
sample_features = [
    'lead_actor_avg_revenue', 'budget_x_actor_power', 'has_A_list_star',
    'genre_actor_fit', 'is_major_studio'
]
print(df[sample_features].head())

print("\n" + "="*70)
print("✅ FEATURE ENGINEERING COMPLETED!")
print("="*70)
