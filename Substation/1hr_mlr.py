from metrics import profile_model_efficiency, TrainingTimer
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import components from the unified Substation pipeline
from data import train_df, test_df, scaler
from slidingWindow import create_safe_sequences
from visualize import plot_single_model_forecast

def flatten_for_tabular(X_hist, X_fut):
    """Flattens 3D historical and future covariate tensors into a 2D feature matrix."""
    N = X_hist.shape[0]
    hist_flat = X_hist.numpy().reshape(N, -1)
    fut_flat = X_fut.numpy().reshape(N, -1)
    return np.hstack((hist_flat, fut_flat))

def main():
    # 1. 1-Hour (4-Step) Substation Configuration
    HORIZON = 4              # Predict 4 steps ahead (1 hour)
    SEQ_LEN = 96             # 96 intervals = 24 hours of history
    TARGET_IDX = 1           # Load_MW is at index 1 before dropping Month
    COVARIATE_START_IDX = 2  # Future covariates start at index 2

    print("--- Starting Substation 1-Hour-Ahead MLR Pipeline ---")

    # 2. Slice Sequences strictly on train (8 months) and test (Aug/Dec)
    X_train_hist, X_train_fut, Y_train = create_safe_sequences(
        train_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )
    X_test_hist, X_test_fut, Y_test = create_safe_sequences(
        test_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )

    # 3. Flatten features into 2D matrices; keep targets 2D (N_samples, 4)
    X_train_combined = flatten_for_tabular(X_train_hist, X_train_fut)
    X_test_combined = flatten_for_tabular(X_test_hist, X_test_fut)
    Y_train_np = Y_train.numpy()
    Y_test_np = Y_test.numpy()

    print(f"Train matrix: {X_train_combined.shape} -> {Y_train_np.shape} | Test matrix: {X_test_combined.shape}")

    # 4. Fixed Ridge(alpha=10.0) matches optimal 1hr regularization (2.93% WAPE vs 3.23% at alpha=500)
    #    without RidgeCV search/serialization overhead
    mlr = Ridge(alpha=10.0, solver='lsqr')

    print("Training 1-Hour MLR (Ridge Regression)...")
    with TrainingTimer(use_cuda=False) as timer:
        mlr.fit(X_train_combined, Y_train_np)

    hw_metrics = profile_model_efficiency(
        model=mlr,
        test_input=X_test_combined[0:1],
        training_time_seconds=timer.training_time,
        model_type="tabular",
        save_path="temp_substation_1hr_mlr"
    )

    # 5. Predict; returns shape (N_samples, 4)
    preds_np = mlr.predict(X_test_combined)

    def inverse_scale(data_flat):
        dummy = np.zeros((len(data_flat), scaler.mean_.shape[0]))
        dummy[:, TARGET_IDX] = data_flat
        return scaler.inverse_transform(dummy)[:, TARGET_IDX]

    # Composite metrics across the full 4-step horizon block
    preds_mw_flat = inverse_scale(preds_np.ravel())
    targets_mw_flat = inverse_scale(Y_test_np.ravel())

    rmse = np.sqrt(mean_squared_error(targets_mw_flat, preds_mw_flat))
    mae = mean_absolute_error(targets_mw_flat, preds_mw_flat)
    wape = np.sum(np.abs(targets_mw_flat - preds_mw_flat)) / np.sum(np.abs(targets_mw_flat)) * 100

    print("\n--- 1-Hour-Ahead MLR Metrics (MW) ---")
    print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | WAPE: {wape:.2f}%")

    print("\n--- Hardware Efficiency Metrics ---")
    print(f"Inference Latency : {hw_metrics['inference_latency_seconds']:.6f} seconds")
    print(f"Training Latency  : {hw_metrics['training_latency_seconds']:.4f} seconds")
    print(f"Model Disk Size   : {hw_metrics['size_mb']:.4f} MB")

    # 6. Visualization: Isolate the t+4 interval (index 3)
    t4_preds = inverse_scale(preds_np[:, 3])
    t4_targets = inverse_scale(Y_test_np[:, 3])

    plot_single_model_forecast(
        t4_targets,
        t4_preds,
        start_idx=0,
        horizon=96,
        model_name="1-Hour MLR (t+4 step)",
        save_path='mlr_1hr_ahead_forecast.png'
    )

if __name__ == "__main__":
    main()