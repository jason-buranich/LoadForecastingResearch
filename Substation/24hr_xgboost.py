from metrics import profile_model_efficiency, TrainingTimer
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import components from the unified Substation pipeline
from data import train_df, test_df, scaler
from slidingWindow import create_safe_sequences
from models import get_tabular_models
from visualize import plot_single_model_forecast

def flatten_for_tabular(X_hist, X_fut):
    """Flattens 3D historical and future covariate tensors into a 2D feature matrix."""
    N = X_hist.shape[0]
    hist_flat = X_hist.numpy().reshape(N, -1)
    fut_flat = X_fut.numpy().reshape(N, -1)
    return np.hstack((hist_flat, fut_flat))

def main():
    # 1. 24-Hour (96-Step) Substation Configuration
    HORIZON = 96             # Predict 96 steps ahead (24 hours)
    SEQ_LEN = 96             # 96 intervals = 24 hours of history
    TARGET_IDX = 1           # Load_MW is at index 1 before dropping Month
    COVARIATE_START_IDX = 2  # Future covariates start at index 2

    print("--- Starting Substation 24-Hour-Ahead XGBoost Pipeline ---")

    # 2. Slice Sequences strictly on train (8 months) and test (Aug/Dec)
    X_train_hist, X_train_fut, Y_train = create_safe_sequences(
        train_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )
    X_test_hist, X_test_fut, Y_test = create_safe_sequences(
        test_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )

    # 3. Flatten features into 2D matrices; keep targets 2D (N_samples, 96)
    X_train_combined = flatten_for_tabular(X_train_hist, X_train_fut)
    X_test_combined = flatten_for_tabular(X_test_hist, X_test_fut)
    Y_train_np = Y_train.numpy()
    Y_test_np = Y_test.numpy()

    print(f"Train matrix: {X_train_combined.shape} -> {Y_train_np.shape} | Test matrix: {X_test_combined.shape}")

    # 4. Instantiate standardized model from models.py (n_jobs=4, random_state=42)
    _, _, _, xgb_model = get_tabular_models(horizon=HORIZON, include_xgb=True)

    print("Training 24-Hour XGBoost...")
    with TrainingTimer(use_cuda=False) as timer:
        xgb_model.fit(X_train_combined, Y_train_np)

    hw_metrics = profile_model_efficiency(
        model=xgb_model,
        test_input=X_test_combined[0:1],
        training_time_seconds=timer.training_time,
        model_type="tabular",
        save_path="temp_substation_24hr_xgboost"
    )

    # 5. Predict; returns shape (N_samples, 96)
    preds_np = xgb_model.predict(X_test_combined)

    def inverse_scale(data_flat):
        dummy = np.zeros((len(data_flat), scaler.mean_.shape[0]))
        dummy[:, TARGET_IDX] = data_flat
        return scaler.inverse_transform(dummy)[:, TARGET_IDX]

    # Composite metrics across the full 96-step horizon block
    preds_mw_flat = inverse_scale(preds_np.ravel())
    targets_mw_flat = inverse_scale(Y_test_np.ravel())

    rmse = np.sqrt(mean_squared_error(targets_mw_flat, preds_mw_flat))
    mae = mean_absolute_error(targets_mw_flat, preds_mw_flat)
    wape = np.sum(np.abs(targets_mw_flat - preds_mw_flat)) / np.sum(np.abs(targets_mw_flat)) * 100

    print("\n--- 24-Hour-Ahead XGBoost Metrics (MW) ---")
    print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | WAPE: {wape:.2f}%")

    print("\n--- Hardware Efficiency Metrics ---")
    print(f"Inference Latency : {hw_metrics['inference_latency_seconds']:.6f} seconds")
    print(f"Training Latency  : {hw_metrics['training_latency_seconds']:.4f} seconds")
    print(f"Model Disk Size   : {hw_metrics['size_mb']:.4f} MB")

    # 6. Visualization: Isolate the t+96 interval (index 95)
    t96_preds = inverse_scale(preds_np[:, 95])
    t96_targets = inverse_scale(Y_test_np[:, 95])

    plot_single_model_forecast(
        t96_targets,
        t96_preds,
        start_idx=0,
        horizon=96,
        model_name="24-Hour XGBoost (t+96 step)",
        save_path='xgboost_24hr_ahead_forecast.png'
    )

if __name__ == "__main__":
    main()