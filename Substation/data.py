import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def process_substation_data(filepath):
    """Loads, melts, and imputes Ausgrid substation data into a continuous 15-min time series."""
    df = pd.read_csv(filepath)
    
    # 1. Melt wide to long
    id_vars = ['year', 'Zone Substation', 'Date', 'Unit']
    df_long = df.melt(id_vars=id_vars, var_name='Interval', value_name='Load_MW')
    
    # 2. Build continuous Datetime index
    df_long['Date'] = pd.to_datetime(df_long['Date'])
    df_long['TimeDelta'] = pd.to_timedelta(df_long['Interval'] + ':00')
    df_long['Datetime'] = df_long['Date'] + df_long['TimeDelta']
    
    # Clean up and sort
    df_long = df_long[['Datetime', 'Zone Substation', 'Load_MW']].sort_values('Datetime')
    df_long = df_long.set_index('Datetime')
    
    # 3. Reindex to strict 15-minute intervals to expose missing days
    full_idx = pd.date_range(start=df_long.index.min(), end=df_long.index.max(), freq='15min')
    df_long = df_long.reindex(full_idx)
    
    # Track originally missing intervals (useful if auditing/masking imputed test points)
    raw_missing_mask = df_long['Load_MW'].isna()
    
    # Forward-fill categorical metadata
    df_long['Zone Substation'] = df_long['Zone Substation'].ffill()
    
    # 4. Impute missing MW using two-pass 7-day cyclical shift (672 intervals) to handle
    #    back-to-back missing Fridays (2024-07-12 & 2024-07-19), then linear fallback
    df_long['Load_MW'] = df_long['Load_MW'].fillna(df_long['Load_MW'].shift(672))
    df_long['Load_MW'] = df_long['Load_MW'].fillna(df_long['Load_MW'].shift(672))
    df_long['Load_MW'] = df_long['Load_MW'].interpolate(method='linear')
    
    # 5. Generate temporal covariates
    df_long['Hour'] = df_long.index.hour
    df_long['DayOfWeek'] = df_long.index.dayofweek
    df_long['Month'] = df_long.index.month
    
    return df_long, raw_missing_mask

# --- Pipeline Execution ---

target_file = "Substation/Punchbowl 33_11kV FY25.csv"
weather_file = "Substation/punchbowl_weather_15min.csv"

# Process Substation and Weather Data
substation_df, raw_missing_mask = process_substation_data(target_file)
weather_df = pd.read_csv(weather_file, index_col='Datetime', parse_dates=True)

# Merge on Datetime index (left join ensures we strictly keep the substation's timeline)
master_df = substation_df.join(weather_df, how='left')

# Impute weather using ONLY forward fill on the unbroken timeline (causally safe)
master_df[['Temperature_2m', 'Humidity', 'Solar_Rad']] = master_df[['Temperature_2m', 'Humidity', 'Solar_Rad']].ffill()

# Generate strictly causal load lags on the unbroken timeline BEFORE splitting
# At forecast horizon step t+h (h <= 96):
#   Load_Lag_24h  references t+h-96  (<= t, current observed load)
#   Load_Lag_168h references t+h-672 (<= t-576, 6 days prior to forecast origin)
master_df['Load_Lag_24h'] = master_df['Load_MW'].shift(96)
master_df['Load_Lag_168h'] = master_df['Load_MW'].shift(672)

# Drop the initial 7-day warm-up (May 1-7, strictly inside the training split)
master_df = master_df.dropna(subset=['Load_Lag_24h', 'Load_Lag_168h'])
raw_missing_mask = raw_missing_mask.reindex(master_df.index)

# Extract covariates and target (lags appended at end to preserve TARGET_IDX=1, COVARIATE_START_IDX=2)
# Index 0: Month, Index 1: Load_MW (Target), Index 2: Hour, Index 3: DayOfWeek
# Index 4: Temperature_2m, Index 5: Humidity, Index 6: Solar_Rad
# Index 7: Load_Lag_24h, Index 8: Load_Lag_168h
features = master_df[[
    'Month', 'Load_MW', 'Hour', 'DayOfWeek',
    'Temperature_2m', 'Humidity', 'Solar_Rad',
    'Load_Lag_24h', 'Load_Lag_168h'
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

print(f"Data Pipeline Initialized. Target Substation: {target_file}")
print(f"Active Date Range (post 7-day lag warm-up): {master_df.index.min()} to {master_df.index.max()}")
print(f"Train shape: {train_df.shape} | Val shape: {val_df.shape} | Test shape: {test_df.shape}")
print(f"Imputed test intervals: {int(test_imputed_mask.sum())}/{len(test_imputed_mask)} ({test_imputed_mask.mean()*100:.2f}%)")