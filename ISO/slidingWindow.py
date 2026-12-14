import numpy as np
import torch

def create_safe_sequences(df, seq_len=168, horizon=24, target_idx=4, covariate_start_idx=5):
    """
    Extracts sliding windows ensuring sequences do not cross month boundaries.
    Dynamically adjusts column indices ONLY if 'Month' precedes them in df.columns.
    """
    if 'Month' not in df.columns:
        raise ValueError("Expected 'Month' column in DataFrame for boundary-safe slicing.")

    month_idx = df.columns.get_loc('Month')
    feature_cols = [c for c in df.columns if c != 'Month']

    adj_target_idx = target_idx - 1 if month_idx < target_idx else target_idx
    adj_cov_idx = covariate_start_idx - 1 if month_idx < covariate_start_idx else covariate_start_idx

    print(
        f"[slidingWindow] Target: '{feature_cols[adj_target_idx]}' (idx {adj_target_idx}) | "
        f"Future covariates start at: '{feature_cols[adj_cov_idx]}' "
        f"(idx {adj_cov_idx}, {len(feature_cols) - adj_cov_idx} cols)"
    )

    X_hist_list, X_future_list, Y_list = [], [], []

    # Process each month independently to avoid crossing split gaps
    for month in df['Month'].unique():
        month_data = df[df['Month'] == month].drop(columns=['Month']).values

        if len(month_data) < seq_len + horizon:
            continue

        for i in range(len(month_data) - seq_len - horizon + 1):
            x_seq = month_data[i : i + seq_len]
            x_fut = month_data[i + seq_len : i + seq_len + horizon, adj_cov_idx:]
            y_seq = month_data[i + seq_len : i + seq_len + horizon, adj_target_idx]

            X_hist_list.append(x_seq)
            X_future_list.append(x_fut)
            Y_list.append(y_seq)

    X_hist_tensor = torch.tensor(np.array(X_hist_list), dtype=torch.float32)
    X_future_tensor = torch.tensor(np.array(X_future_list), dtype=torch.float32)
    Y_tensor = torch.tensor(np.array(Y_list), dtype=torch.float32)

    return X_hist_tensor, X_future_tensor, Y_tensor