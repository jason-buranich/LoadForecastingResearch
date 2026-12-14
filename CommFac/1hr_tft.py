import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import components from the configured La Trobe pipeline
from data import train_df, val_df, test_df, scaler
from slidingWindow import create_safe_sequences
from models import GridTransformer
from visualize import plot_single_model_forecast
from metrics import profile_model_efficiency, TrainingTimer

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    # 1-Hour (4-Step) Configuration
    HORIZON = 4
    SEQ_LEN = 96
    TARGET_IDX = 1
    COVARIATE_START_IDX = 2

    # Hyperparameters (stabilized for 4-step Transformer convergence)
    BATCH_SIZE = 64
    EPOCHS = 100
    PATIENCE = 10
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Starting 1-Hour-Ahead Grid Transformer Pipeline on {device} ---")

    # 1. Extract 3D Tensors
    X_train_hist, X_train_fut, Y_train = create_safe_sequences(
        train_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )
    X_val_hist, X_val_fut, Y_val = create_safe_sequences(
        val_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )
    X_test_hist, X_test_fut, Y_test = create_safe_sequences(
        test_df, seq_len=SEQ_LEN, horizon=HORIZON, target_idx=TARGET_IDX, covariate_start_idx=COVARIATE_START_IDX
    )

    print(f"Tensor Shapes | X_train_hist: {tuple(X_train_hist.shape)} | "
          f"X_train_fut: {tuple(X_train_fut.shape)} | Y_train: {tuple(Y_train.shape)}")

    # 2. Build DataLoaders
    train_dataset = TensorDataset(X_train_hist, X_train_fut, Y_train)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    val_dataset = TensorDataset(X_val_hist, X_val_fut, Y_val)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 3. Instantiate Model (aligned with 15min_tft: d_model=128, n_heads=4, dropout=0.05)
    hist_input_dim = X_train_hist.shape[2]
    future_input_dim = X_train_fut.shape[2]

    model = GridTransformer(
        hist_input_dim=hist_input_dim,
        future_input_dim=future_input_dim,
        seq_len=SEQ_LEN,
        horizon=HORIZON,
        d_model=128,
        n_heads=4,
        num_layers=1,
        dropout=0.05
    ).to(device)

    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # 4. Training Loop with Early Stopping
    print(f"Training Model for up to {EPOCHS} Epochs (Patience: {PATIENCE})...")

    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_path = f'best_1hr_grid_transformer_{os.getpid()}.pth'

    try:
        with TrainingTimer(use_cuda=device.type == "cuda") as timer:
            for epoch in range(1, EPOCHS + 1):
                # --- Training Phase ---
                model.train()
                train_loss = 0.0

                for batch_hist, batch_fut, batch_y in train_loader:
                    batch_hist, batch_fut, batch_y = batch_hist.to(device), batch_fut.to(device), batch_y.to(device)

                    optimizer.zero_grad()
                    predictions = model(batch_hist, batch_fut)

                    batch_size = batch_hist.size(0)
                    loss = criterion(predictions.reshape(batch_size, -1), batch_y.reshape(batch_size, -1))
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    train_loss += loss.item() * batch_size

                train_loss /= len(train_loader.dataset)

                # --- Validation Phase ---
                model.eval()
                val_loss = 0.0

                with torch.no_grad():
                    for batch_hist, batch_fut, batch_y in val_loader:
                        batch_hist, batch_fut, batch_y = batch_hist.to(device), batch_fut.to(device), batch_y.to(device)

                        predictions = model(batch_hist, batch_fut)
                        batch_size = batch_hist.size(0)
                        loss = criterion(predictions.reshape(batch_size, -1), batch_y.reshape(batch_size, -1))

                        val_loss += loss.item() * batch_size

                val_loss /= len(val_loader.dataset)

                print(f"Epoch {epoch:03d}/{EPOCHS} | Train Loss (L1): {train_loss:.4f} | Val Loss (L1): {val_loss:.4f}")

                scheduler.step(val_loss)

                # --- Early Stopping Check ---
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_no_improve = 0
                    torch.save(model.state_dict(), best_model_path)
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= PATIENCE:
                        print(f"\nEarly stopping triggered! No improvement in validation loss for {PATIENCE} epochs.")
                        break

        # 5. Evaluation Loop
        print("\nLoading best model weights and evaluating on Test Set...")
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        model.eval()
        hw_metrics = profile_model_efficiency(
            model=model,
            test_input=(X_test_hist[0:1].to(device), X_test_fut[0:1].to(device)),
            training_time_seconds=timer.training_time,
            model_type="pytorch",
            save_path=f"temp_1hr_tft_{os.getpid()}"
        )
    finally:
        if os.path.exists(best_model_path):
            os.remove(best_model_path)

    test_preds = []
    with torch.no_grad():
        test_dataset = TensorDataset(X_test_hist, X_test_fut)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        for batch_hist, batch_fut in test_loader:
            batch_hist, batch_fut = batch_hist.to(device), batch_fut.to(device)
            preds = model(batch_hist, batch_fut)
            test_preds.append(preds.cpu().numpy())

    # test_preds shape: (N_samples, 4)
    preds_np = np.concatenate(test_preds, axis=0)
    Y_test_np = Y_test.numpy()

    # 6. Inverse Scaling & Metrics
    def inverse_scale(data_flat):
        dummy = np.zeros((len(data_flat), scaler.mean_.shape[0]))
        dummy[:, TARGET_IDX] = data_flat
        return scaler.inverse_transform(dummy)[:, TARGET_IDX]

    # Calculate aggregate metrics across all 4 steps
    preds_kw_flat = inverse_scale(preds_np.ravel())
    targets_kw_flat = inverse_scale(Y_test_np.ravel())

    rmse = np.sqrt(mean_squared_error(targets_kw_flat, preds_kw_flat))
    mae = mean_absolute_error(targets_kw_flat, preds_kw_flat)
    wape = np.sum(np.abs(targets_kw_flat - preds_kw_flat)) / np.sum(np.abs(targets_kw_flat)) * 100

    print("\n--- 1-Hour-Ahead Grid Transformer Metrics (kW) ---")
    print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | WAPE: {wape:.2f}%")

    # 7. Visualization: Isolate the t+4 interval (index 3)
    t4_preds = inverse_scale(preds_np[:, 3])
    t4_targets = inverse_scale(Y_test_np[:, 3])

    print("\n--- Hardware Efficiency Metrics ---")
    print(f"Inference Latency : {hw_metrics['inference_latency_seconds']:.6f} seconds")
    print(f"Training Latency  : {hw_metrics['training_latency_seconds']:.4f} seconds")
    print(f"Model Disk Size   : {hw_metrics['size_mb']:.4f} MB")

    plot_single_model_forecast(
        t4_targets,
        t4_preds,
        start_idx=0,
        horizon=96,
        model_name="1-Hour Grid Transformer (t+4 step)",
        save_path='transformer_1hr_ahead_forecast.png'
    )

if __name__ == "__main__":
    main()