import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def process_austin_data(filepath, target_dataid=None):
    """Loads, imputes missing meters independently, and aggregates Austin microgrid data."""
    df = pd.read_csv(filepath)

    time_col = 'local_15min' if 'local_15min' in df.columns else df.columns[1]
    target_col = 'grid' if 'grid' in df.columns else 'Load_kW'

    if target_dataid is not None and 'dataid' in df.columns:
        df = df[df['dataid'] == target_dataid]

    df = df.rename(columns={time_col: 'Datetime', target_col: 'Load_kW'})

    df['Datetime'] = pd.to_datetime(df['Datetime'], utc=True)
    df['Datetime'] = df['Datetime'].dt.tz_convert('America/Chicago').dt.tz_localize(None)

    # Pivot so each house/dataid is its own column
    df_pivot = df.pivot_table(index='Datetime', columns='dataid', values='Load_kW')

    # Drop any house missing more than 5% of its data to ensure a stable microgrid baseline
    threshold = int(len(df_pivot) * 0.95)
    df_pivot = df_pivot.dropna(thresh=threshold, axis=1)
    num_houses = df_pivot.shape[1]

    # Reindex to strict 15-minute intervals across the entire timeline
    full_idx = pd.date_range(start=df_pivot.index.min(), end=df_pivot.index.max(), freq='15min')
    df_pivot = df_pivot.reindex(full_idx)

    # Impute missing intervals for EACH stable house:
    # Two-pass 7-day cyclical shift (672 steps), linear interpolation, and bfill for leading NaNs
    # so df_pivot.sum(axis=1) never silently treats missing leading readings as 0.0 kW
    df_pivot = df_pivot.fillna(df_pivot.shift(672))
    df_pivot = df_pivot.fillna(df_pivot.shift(672))
    df_pivot = df_pivot.interpolate(method='linear').bfill()

    # Sum across all stable houses to create the aggregate microgrid load
    df_agg = pd.DataFrame(index=df_pivot.index)
    df_agg['Load_kW'] = df_pivot.sum(axis=1)

    # Generate temporal covariates
    df_agg['Hour'] = df_agg.index.hour
    df_agg['DayOfWeek'] = df_agg.index.dayofweek
    df_agg['Month'] = df_agg.index.month

    return df_agg, num_houses

# --- Pipeline Execution ---

target_file = "Microgrid/15minute_data_austin.csv"
weather_file = "Microgrid/austin_weather_15min.csv"

# Process Microgrid and Weather Data
austin_df, num_houses = process_austin_data(target_file)
weather_df = pd.read_csv(weather_file, index_col='Datetime', parse_dates=True)

# Merge on Datetime index (left join ensures we strictly keep the microgrid's timeline)
master_df = austin_df.join(weather_df, how='left')

# Impute weather using ONLY forward fill on the unbroken timeline (causally safe)
master_df[['Temperature_2m', 'Humidity', 'Solar_Rad']] = master_df[['Temperature_2m', 'Humidity', 'Solar_Rad']].ffill()

# Add strictly causal 168-hour (7-day = 672 x 15-min) load lag BEFORE splitting
# Even at horizon step t+96, t+96-672 = t-576 (6 days prior to forecast origin)
master_df['Load_Lag_168h'] = master_df['Load_kW'].shift(672)

# Drop the initial 7-day lag warm-up (strictly inside the training split)
master_df = master_df.dropna(subset=['Load_Lag_168h'])

# Extract covariates and target (lag appended at end to preserve TARGET_IDX=1, COVARIATE_START_IDX=2)
# Index 0: Month, Index 1: Load_kW (Target), Index 2: Hour, Index 3: DayOfWeek
# Index 4: Temperature_2m, Index 5: Humidity, Index 6: Solar_Rad, Index 7: Load_Lag_168h
features = master_df[[
    'Month', 'Load_kW', 'Hour', 'DayOfWeek',
    'Temperature_2m', 'Humidity', 'Solar_Rad',
    'Load_Lag_168h'
]].copy()

# Month-Based Split for specific seasonal evaluation
test_months = [8, 12]  # August and December
val_months = [4, 10]   # April and October

test_mask = features['Month'].isin(test_months)
val_mask = features['Month'].isin(val_months)

train_data = features[~test_mask & ~val_mask].copy()
val_data = features[val_mask].copy()
test_data = features[test_mask].copy()

# Catch any missing weather values at the very start strictly within the train set
train_data[['Temperature_2m', 'Humidity', 'Solar_Rad']] = train_data[['Temperature_2m', 'Humidity', 'Solar_Rad']].bfill()

# Guard against silent NaNs before scaling
assert not train_data.isna().any().any(), "NaNs detected in train_data"
assert not val_data.isna().any().any(), "NaNs detected in val_data"
assert not test_data.isna().any().any(), "NaNs detected in test_data"

# Fit the Scaler STRICTLY on the training set to prevent data leakage
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_data)
val_scaled = scaler.transform(val_data)
test_scaled = scaler.transform(test_data)

# Convert back to DataFrames for slidingWindow.py
feature_cols = features.columns
train_df = pd.DataFrame(train_scaled, columns=feature_cols, index=train_data.index)
val_df = pd.DataFrame(val_scaled, columns=feature_cols, index=val_data.index)
test_df = pd.DataFrame(test_scaled, columns=feature_cols, index=test_data.index)

print(f"Data Pipeline Initialized. Target Microgrid: {target_file} ({num_houses} stable houses)")
print(f"Active Date Range (post 7-day lag warm-up): {master_df.index.min()} to {master_df.index.max()}")
print(f"Train shape: {train_df.shape} | Val shape: {val_df.shape} | Test shape: {test_df.shape}")