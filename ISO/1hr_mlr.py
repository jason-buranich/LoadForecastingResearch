from metrics import profile_model_efficiency, TrainingTimer
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import core ISO pipeline components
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
    # 1. Hour-Ahead ISO Configuration
    HORIZON = 1
    SEQ_LEN = 24
    TARGET_IDX = 4
    COVARIATE_START_IDX = 5

    print("--- Starting ISO 1-Hour-Ahead MLR Pipeline ---")

    # 2. Slice sequences strictly on train (8 months) and test (Aug/Dec)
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

    # 4. Fixed Ridge (alpha=1.0 avoids over-regularizing the ~5.6k-row 1hr ISO split
    #    and avoids RidgeCV search/attribute overhead in SWaP profiling)
    mlr = Ridge(alpha=1.0, solver='lsqr')

    print("Training MLR (Ridge Regression)...")
    with TrainingTimer(use_cuda=False) as timer:
        mlr.fit(X_train_combined, y_train)

    hw_metrics = profile_model_efficiency(
        model=mlr,
        test_input=X_test_combined[0:1],
        training_time_seconds=timer.training_time,
        model_type="tabular",
        save_path="temp_iso_1hr_mlr"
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

    print("\n--- 1-Hour-Ahead MLR Metrics (MW) ---")
    print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | WAPE: {wape:.2f}%")

    print("\n--- Hardware Efficiency Metrics ---")
    print(f"Inference Latency : {hw_metrics['inference_latency_seconds']:.6f} seconds")
    print(f"Training Latency  : {hw_metrics['training_latency_seconds']:.4f} seconds")
    print(f"Model Disk Size   : {hw_metrics['size_mb']:.4f} MB")

    plot_single_model_forecast(
        targets_mw,
        preds_mw,
        start_idx=0,
        model_name="1-Hour MLR",
        save_path='mlr_hour_ahead_forecast.png'
    )

if __name__ == "__main__":
    main()