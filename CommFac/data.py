import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def process_latrobe_data(filepath):
    """Loads, reindexes, and imputes La Trobe Building 59 data into a continuous 15-min time series."""
    df = pd.read_csv(filepath)

    # Format columns based on bldg_59.csv structure
    df = df.rename(columns={'timestamp': 'Datetime', 'consumption': 'Load_kW'})
    df['Datetime'] = pd.to_datetime(df['Datetime'])

    # Drop static ID columns and ensure unique sorted timestamps
    df = df[['Datetime', 'Load_kW']].sort_values('Datetime').drop_duplicates(subset='Datetime', keep='first')
    df = df.set_index('Datetime')

    # Reindex to strict 15-minute intervals across the entire timeline
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq='15min')
    df = df.reindex(full_idx)

    # Track originally missing intervals for optional test-set auditing
    raw_missing_mask = df['Load_kW'].isna()

    # Gap-aware hybrid imputation:
    # - Outages > 1 hr (>4 consecutive 15-min intervals): two-pass 7-day cyclical shift (672 steps)
    #   to preserve weekday/weekend diurnal profiles across multi-day gaps (up to 69 hrs)
    # - Brief dropouts <= 1 hr: linear interpolation
    gap_groups = (raw_missing_mask != raw_missing_mask.shift()).cumsum()
    long_gap_mask = raw_missing_mask & (raw_missing_mask.groupby(gap_groups).transform('sum') > 4)

    shifted = df['Load_kW'].fillna(df['Load_kW'].shift(672))
    shifted = shifted.fillna(shifted.shift(672))
    df.loc[long_gap_mask, 'Load_kW'] = shifted[long_gap_mask]
    df['Load_kW'] = df['Load_kW'].interpolate(method='linear')

    # Generate temporal covariates
    df['Hour'] = df.index.hour
    df['DayOfWeek'] = df.index.dayofweek
    df['Month'] = df.index.month

    # Convert 15-minute interval energy (kWh) to average power (kW)
    df['Load_kW'] = df['Load_kW'] * 4

    return df, raw_missing_mask

# --- Pipeline Execution ---

target_file = "CommFac/bldg_59.csv"
weather_file = "CommFac/latrobe_weather_15min.csv"

# Process Building Data
bldg_df, raw_missing_mask = process_latrobe_data(target_file)

# Load Weather Data
weather_df = pd.read_csv(weather_file, index_col='Datetime', parse_dates=True)

# Merge on Datetime index (left join ensures we strictly keep the building's timeline)
master_df = bldg_df.join(weather_df, how='left')

# Impute weather using ONLY forward fill on the unbroken timeline (causally safe)
master_df[['Temperature_2m', 'Humidity', 'Solar_Rad']] = master_df[['Temperature_2m', 'Humidity', 'Solar_Rad']].ffill()

# Add strictly causal 168-hour (7-day = 672 x 15-min) load lag BEFORE splitting
# Even at horizon step t+96, t+96-672 = t-576 (6 days prior to forecast origin)
master_df['Load_Lag_168h'] = master_df['Load_kW'].shift(672)

# Drop the initial 7-day lag warm-up (May 1-7, strictly inside the training split)
master_df = master_df.dropna(subset=['Load_Lag_168h'])
raw_missing_mask = raw_missing_mask.reindex(master_df.index)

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

# Optional mask identifying originally imputed intervals inside test_df
test_imputed_mask = raw_missing_mask[test_mask].copy()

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

print(f"Data Pipeline Initialized. Target Building: {target_file}")
print(f"Active Date Range (post 7-day lag warm-up): {master_df.index.min()} to {master_df.index.max()}")
print(f"Train shape: {train_df.shape} | Val shape: {val_df.shape} | Test shape: {test_df.shape}")
print(f"Imputed test intervals: {int(test_imputed_mask.sum())}/{len(test_imputed_mask)} ({test_imputed_mask.mean()*100:.2f}%)")