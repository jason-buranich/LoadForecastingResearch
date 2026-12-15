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
    # 1. 15-Minute (1-Step) Substation Configuration
    HORIZON = 1              # Predict 1 step ahead (15 minutes)
    SEQ_LEN = 96             # 96 intervals = 24 hours of history
    TARGET_IDX = 1           # Load_MW is at index 1 before dropping Month
    COVARIATE_START_IDX = 2  # Future covariates start at index 2

    print("--- Starting Substation 15-Minute-Ahead MLR Pipeline ---")

    # 2. Slice Sequences strictly on train (8 months) and test (Aug/Dec)
    X_train_hist, X_train_fut, Y_train = create_safe_sequences(
        train_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )
    X_test_hist, X_test_fut, Y_test = create_safe_sequences(
        test_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )

    # 3. Flatten features into 2D matrices; flatten 1-step targets to 1D vectors
    X_train_combined = flatten_for_tabular(X_train_hist, X_train_fut)
    X_test_combined = flatten_for_tabular(X_test_hist, X_test_fut)
    y_train = Y_train.numpy().ravel()
    y_test = Y_test.numpy().ravel()

    print(f"Train matrix: {X_train_combined.shape} -> {y_train.shape} | Test matrix: {X_test_combined.shape}")

    # 4. Fixed Ridge(alpha=10.0) matches the optimal 1-step regularization without
    #    RidgeCV search/serialization overhead (models.py's alpha=500 over-regularizes 1-step)
    mlr = Ridge(alpha=10.0, solver='lsqr')

    print("Training MLR (Ridge Regression)...")
    with TrainingTimer(use_cuda=False) as timer:
        mlr.fit(X_train_combined, y_train)

    hw_metrics = profile_model_efficiency(
        model=mlr,
        test_input=X_test_combined[0:1],
        training_time_seconds=timer.training_time,
        model_type="tabular",
        save_path="temp_substation_15min_mlr"
    )

    # 5. Predict and Inverse Scale
    preds_flat = mlr.predict(X_test_combined)

    def inverse_scale(data_flat):
        dummy = np.zeros((len(data_flat), scaler.mean_.shape[0]))
        dummy[:, TARGET_IDX] = data_flat
        return scaler.inverse_transform(dummy)[:, TARGET_IDX]

    preds_mw = inverse_scale(preds_flat)
    targets_mw = inverse_scale(y_test)

    # 6. Metrics
    rmse = np.sqrt(mean_squared_error(targets_mw, preds_mw))
    mae = mean_absolute_error(targets_mw, preds_mw)
    wape = np.sum(np.abs(targets_mw - preds_mw)) / np.sum(np.abs(targets_mw)) * 100

    print("\n--- 15-Minute-Ahead MLR Metrics (MW) ---")
    print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | WAPE: {wape:.2f}%")

    print("\n--- Hardware Efficiency Metrics ---")
    print(f"Inference Latency : {hw_metrics['inference_latency_seconds']:.6f} seconds")
    print(f"Training Latency  : {hw_metrics['training_latency_seconds']:.4f} seconds")
    print(f"Model Disk Size   : {hw_metrics['size_mb']:.4f} MB")

    # 7. Visualization
    plot_single_model_forecast(
        targets_mw,
        preds_mw,
        start_idx=0,
        horizon=96,
        model_name="15-Min MLR",
        save_path='mlr_15min_ahead_forecast.png'
    )

if __name__ == "__main__":
    main()