from metrics import profile_model_efficiency, TrainingTimer
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import components from the unified Microgrid pipeline
from data import train_df, val_df, test_df, scaler
from slidingWindow import create_safe_sequences
from models import Seq2Seq
from visualize import plot_single_model_forecast

# ==============================================================================
# 1. EARLY STOPPING
# ==============================================================================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0, model_save_path='best_24hr_seq2seq.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.model_save_path = model_save_path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.model_save_path)

# ==============================================================================
# 2. TRAINING LOOP
# ==============================================================================
def train_seq2seq(model, train_loader, val_loader, epochs=100, lr=1e-3, weight_decay=1e-4, patience=10, teacher_forcing_ratio=0.5, model_save_path='best_24hr_seq2seq.pth'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    early_stopping = EarlyStopping(patience=patience, model_save_path=model_save_path)
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x_hist, batch_x_fut, batch_y in train_loader:
            batch_x_hist, batch_x_fut, batch_y = batch_x_hist.to(device), batch_x_fut.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            # Teacher forcing applied strictly during training
            outputs = model(batch_x_hist, batch_x_fut, y_true=batch_y, teacher_forcing_ratio=teacher_forcing_ratio)
            
            batch_size = batch_x_hist.size(0)
            loss = criterion(outputs.reshape(batch_size, -1), batch_y.reshape(batch_size, -1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x_hist, batch_x_fut, batch_y in val_loader:
                batch_x_hist, batch_x_fut, batch_y = batch_x_hist.to(device), batch_x_fut.to(device), batch_y.to(device)
                # Strictly autoregressive validation (zero future target leakage)
                outputs = model(batch_x_hist, batch_x_fut, y_true=None, teacher_forcing_ratio=0.0)
                
                batch_size = batch_x_hist.size(0)
                loss = criterion(outputs.reshape(batch_size, -1), batch_y.reshape(batch_size, -1))
                val_loss += loss.item()
                
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        print(f"Epoch {epoch+1:02d}/{epochs} | Train (L1): {train_loss:.4f} | Val (L1): {val_loss:.4f}")
        
        scheduler.step(val_loss)
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break
            
    return model

# ==============================================================================
# 3. MAIN PIPELINE
# ==============================================================================
def main():
    # 24-Hour (96-Step) Microgrid Configuration
    HORIZON = 96             
    SEQ_LEN = 96             
    TARGET_IDX = 1           
    COVARIATE_START_IDX = 2  
    
    print("--- Starting 24-Hour-Ahead Seq2Seq Pipeline ---")
    
    # Slice Sequences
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
    
    # DataLoaders (num_workers=0 locked to prevent OpenMP deadlocks)
    train_loader = DataLoader(TensorDataset(X_train_hist, X_train_fut, Y_train), batch_size=64, shuffle=True, num_workers=0)
    val_loader   = DataLoader(TensorDataset(X_val_hist, X_val_fut, Y_val), batch_size=64, shuffle=False, num_workers=0)
    test_loader  = DataLoader(TensorDataset(X_test_hist, X_test_fut, Y_test), batch_size=64, shuffle=False, num_workers=0)
    
    model_path = f'best_24hr_seq2seq_{os.getpid()}.pth'
    hist_features = X_train_hist.shape[-1]
    fut_features = X_train_fut.shape[-1]
    
    # Instantiate Model from models.py
    # target_idx=0 because slidingWindow.py drops 'Month' (idx 0), shifting Load_kW to idx 0 in x_hist
    model = Seq2Seq(
        hist_input_dim=hist_features,
        future_input_dim=fut_features,
        horizon=HORIZON,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
        target_idx=0
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        with TrainingTimer(use_cuda=torch.cuda.is_available()) as timer:
            trained_model = train_seq2seq(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=100,
                lr=1e-3,
                weight_decay=1e-4,
                patience=10,
                teacher_forcing_ratio=0.5,
                model_save_path=model_path
            )

        # Load best checkpoint and profile hardware efficiency
        trained_model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        trained_model.to(device)
        trained_model.eval()
        hw_metrics = profile_model_efficiency(
            model=trained_model,
            test_input=(X_test_hist[0:1].to(device), X_test_fut[0:1].to(device)),
            training_time_seconds=timer.training_time,
            model_type="pytorch",
            save_path=f"temp_microgrid_24hr_seq2seq_{os.getpid()}"
        )
    finally:
        if os.path.exists(model_path):
            os.remove(model_path)
    
    predictions, targets = [], []
    with torch.no_grad():
        for batch_x_hist, batch_x_fut, batch_y in test_loader:
            batch_x_hist, batch_x_fut = batch_x_hist.to(device), batch_x_fut.to(device)
            preds = trained_model(batch_x_hist, batch_x_fut, y_true=None, teacher_forcing_ratio=0.0)
            batch_size = batch_x_hist.size(0)
            predictions.append(preds.reshape(batch_size, HORIZON).cpu().numpy())
            targets.append(batch_y.reshape(batch_size, HORIZON).numpy())
            
    preds_np = np.concatenate(predictions, axis=0)
    targets_np = np.concatenate(targets, axis=0)
    
    # Inverse Scaling
    def inverse_scale(data_flat):
        dummy = np.zeros((len(data_flat), scaler.mean_.shape[0]))
        dummy[:, TARGET_IDX] = data_flat
        return scaler.inverse_transform(dummy)[:, TARGET_IDX]

    # Composite metrics across the full 96-step block
    preds_kw_flat = inverse_scale(preds_np.ravel())
    targets_kw_flat = inverse_scale(targets_np.ravel())
    
    rmse = np.sqrt(mean_squared_error(targets_kw_flat, preds_kw_flat))
    mae = mean_absolute_error(targets_kw_flat, preds_kw_flat)
    wape = np.sum(np.abs(targets_kw_flat - preds_kw_flat)) / np.sum(np.abs(targets_kw_flat)) * 100
    
    print("\n--- 24-Hour-Ahead Seq2Seq Metrics (kW) ---")
    print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | WAPE: {wape:.2f}%")
    
    print("\n--- Hardware Efficiency Metrics ---")
    print(f"Inference Latency : {hw_metrics['inference_latency_seconds']:.6f} seconds")
    print(f"Training Latency  : {hw_metrics['training_latency_seconds']:.4f} seconds")
    print(f"Model Disk Size   : {hw_metrics['size_mb']:.4f} MB")
    
    # Visualization: Isolate the t+96 interval (index 95)
    t96_preds = inverse_scale(preds_np[:, 95])
    t96_targets = inverse_scale(targets_np[:, 95])
    
    plot_single_model_forecast(
        t96_targets, 
        t96_preds, 
        start_idx=0, 
        horizon=96,
        model_name="24-Hour Seq2Seq (t+96 step)", 
        save_path='seq2seq_24hr_ahead_forecast.png'
    )

if __name__ == "__main__":
    main()