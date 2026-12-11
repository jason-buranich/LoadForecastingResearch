import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None


# ==============================================================================
# 1. BASELINE: SEASONAL NAIVE / PERSISTENCE
# ==============================================================================
class SeasonalNaiveBaseline:
    """
    Persistence baseline that repeats values from the corresponding
    seasonal lag period (e.g., 24 steps for hourly ISO, 96 steps for 15-min tiers).
    """
    def __init__(self, seasonal_lag=96):
        self.seasonal_lag = seasonal_lag

    def predict(self, X, target_idx=0):
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()

        if X.ndim == 3:
            load_history = X[:, :, target_idx]
        else:
            load_history = X

        return load_history[:, -self.seasonal_lag:]


# ==============================================================================
# 2. TABULAR MODELS: RIDGE (MLR), RANDOM FOREST, LIGHTGBM, XGBOOST
# ==============================================================================
def get_tabular_models(horizon=96, random_state=42, include_xgb=False, n_jobs=4):
    """
    Standardized tabular suite across all grid tiers.
    Returns (mlr, rf, lgbm) by default for backward compatibility with existing
    scripts, or (mlr, rf, lgbm, xgb_model) when include_xgb=True.
    """
    mlr = Ridge(alpha=500.0, solver='lsqr')

    rf_base = RandomForestRegressor(
        n_estimators=50,
        max_depth=15,
        min_samples_split=20,
        max_features=0.3,
        random_state=random_state,
        n_jobs=n_jobs
    )

    if lgb is None:
        raise ImportError("lightgbm is required for get_tabular_models().")
    lgbm_base = lgb.LGBMRegressor(
        n_estimators=50,
        max_depth=15,
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=-1
    )

    if horizon == 1:
        rf = rf_base
        lgbm = lgbm_base
    else:
        rf = MultiOutputRegressor(rf_base)
        lgbm = MultiOutputRegressor(lgbm_base)

    if not include_xgb:
        return mlr, rf, lgbm

    if xgb is None:
        raise ImportError("xgboost is required when include_xgb=True.")
    xgb_base = xgb.XGBRegressor(
        n_estimators=50,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=n_jobs,
        tree_method="hist"
    )
    xgb_model = xgb_base if horizon == 1 else MultiOutputRegressor(xgb_base)
    return mlr, rf, lgbm, xgb_model


# ==============================================================================
# 3. PYTORCH: DIRECT MULTI-STEP LSTM (FLATTENED-COVARIATE MIMO)
# ==============================================================================
class DirectLSTM(nn.Module):
    """
    Encodes the historical sequence via LSTM and concatenates flattened future
    covariates before projecting directly to the full prediction horizon.
    """
    def __init__(self, hist_input_dim, future_input_dim, hidden_dim=64, horizon=96, num_layers=2, dropout=0.1):
        super().__init__()
        self.horizon = horizon
        self.future_input_dim = future_input_dim

        self.lstm = nn.LSTM(
            input_size=hist_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        fc_input_dim = hidden_dim + (horizon * future_input_dim)
        self.fc = nn.Linear(fc_input_dim, horizon)

    def forward(self, x_hist, x_future=None, **kwargs):
        _, (hn, _) = self.lstm(x_hist)
        last_hidden = hn[-1]  # (Batch, hidden_dim)

        if x_future is not None and x_future.numel() > 0:
            future_flat = x_future[:, :self.horizon, :].reshape(x_hist.size(0), -1)
            combined = torch.cat((last_hidden, future_flat), dim=1)
        else:
            combined = last_hidden

        return self.fc(combined)


# ==============================================================================
# 4. PYTORCH: AUTOREGRESSIVE ENCODER-DECODER LSTM (Seq2Seq)
# ==============================================================================
class Seq2Seq(nn.Module):
    """
    Autoregressive encoder-decoder LSTM initialized from the last observed load
    value, with multi-layer dropout and optional teacher forcing during training.
    """
    def __init__(self, hist_input_dim, future_input_dim, horizon=96, hidden_dim=64,
                 num_layers=2, dropout=0.1, target_idx=1):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.target_idx = target_idx

        self.encoder = nn.LSTM(
            input_size=hist_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.decoder = nn.LSTM(
            input_size=1 + future_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x_hist, x_future=None, y_true=None, teacher_forcing_ratio=0.0, **kwargs):
        if x_future is None and 'x_fut' in kwargs:
            x_future = kwargs['x_fut']
        if y_true is None and 'y_target' in kwargs:
            y_true = kwargs['y_target']

        batch_size = x_hist.size(0)
        _, (hidden, cell) = self.encoder(x_hist)

        outputs = torch.zeros(batch_size, self.horizon, 1, device=x_hist.device, dtype=x_hist.dtype)
        # Initialize decoder with the last observed target load
        dec_input = x_hist[:, -1, self.target_idx].unsqueeze(1).unsqueeze(2)

        for t in range(self.horizon):
            if x_future is not None and x_future.size(1) > 0:
                t_idx = t if t < x_future.size(1) else -1
                covariates_t = x_future[:, t_idx, :].unsqueeze(1)
                dec_input_combined = torch.cat((dec_input, covariates_t), dim=2)
            else:
                dec_input_combined = dec_input

            out, (hidden, cell) = self.decoder(dec_input_combined, (hidden, cell))
            pred = self.fc_out(out)  # (Batch, 1, 1)
            outputs[:, t, :] = pred.squeeze(1)

            if y_true is not None and random.random() < teacher_forcing_ratio:
                if y_true.dim() == 2:
                    dec_input = y_true[:, t].unsqueeze(1).unsqueeze(2)
                else:
                    dec_input = y_true[:, t, :].unsqueeze(1)
            else:
                dec_input = pred

        return outputs.squeeze(-1)


class Seq2SeqCovariateLSTM(Seq2Seq):
    """
    Drop-in compatibility alias for ISO/Substation scripts that import
    Seq2SeqCovariateLSTM with (hidden_dim, horizon) argument order.
    """
    def __init__(self, hist_input_dim, future_input_dim, hidden_dim=64, horizon=24,
                 num_layers=2, dropout=0.1, target_idx=4):
        super().__init__(
            hist_input_dim=hist_input_dim,
            future_input_dim=future_input_dim,
            horizon=horizon,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            target_idx=target_idx
        )


# ==============================================================================
# 5. PYTORCH: GRID TRANSFORMER (FULL ENCODER-DECODER CROSS-ATTENTION)
# ==============================================================================
class GridTransformer(nn.Module):
    """
    Full Encoder-Decoder Transformer: applies self-attention over historical
    telemetry and cross-attention between known future covariate queries and
    encoded historical context to preserve step-by-step temporal alignment.
    """
    def __init__(self, hist_input_dim, future_input_dim, hidden_dim=128, horizon=96,
                 nheads=4, num_layers=2, dropout=0.1, seq_len=96,
                 d_model=None, n_heads=None, seq_length=None):
        super().__init__()
        # Harmonize keyword aliases across tier scripts
        embed_dim = d_model if d_model is not None else hidden_dim
        num_heads = n_heads if n_heads is not None else nheads
        hist_len = seq_length if seq_length is not None else seq_len

        self.hist_len = hist_len
        self.horizon = horizon

        self.hist_proj = nn.Linear(hist_input_dim, embed_dim)
        self.fut_proj = nn.Linear(future_input_dim, embed_dim)

        self.pos_encoder_hist = nn.Parameter(torch.randn(1, hist_len, embed_dim))
        self.pos_encoder_fut = nn.Parameter(torch.randn(1, horizon, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.fc_out = nn.Linear(embed_dim, 1)

    def forward(self, x_hist, x_future, **kwargs):
        hist_steps = x_hist.size(1)
        fut_steps = x_future.size(1)

        if hist_steps > self.hist_len:
            raise ValueError(f"x_hist length ({hist_steps}) exceeds configured seq_len ({self.hist_len}).")
        if fut_steps > self.horizon:
            raise ValueError(f"x_future length ({fut_steps}) exceeds configured horizon ({self.horizon}).")

        raw_memory = self.hist_proj(x_hist) + self.pos_encoder_hist[:, :hist_steps, :]
        encoded_memory = self.transformer_encoder(raw_memory)

        tgt = self.fut_proj(x_future) + self.pos_encoder_fut[:, :fut_steps, :]
        out = self.transformer_decoder(tgt, encoded_memory)

        return self.fc_out(out).squeeze(-1)


# ==============================================================================
# 6. PYTORCH: PATCH TIME SERIES TRANSFORMER (PatchTST)
# ==============================================================================
class PatchTST(nn.Module):
    """
    Segments the historical sequence into non-overlapping local patches,
    processes them via a Transformer encoder, and fuses with flattened future
    covariate embeddings to project the multi-step horizon.
    """
    def __init__(self, hist_input_dim, future_input_dim, seq_len=96, patch_len=16,
                 horizon=96, hidden_dim=128, nheads=4, num_layers=2, dropout=0.2,
                 d_model=None, n_heads=None, seq_length=None):
        super().__init__()
        embed_dim = d_model if d_model is not None else hidden_dim
        num_heads = n_heads if n_heads is not None else nheads
        hist_len = seq_length if seq_length is not None else seq_len

        assert hist_len % patch_len == 0, (
            f"seq_len ({hist_len}) must be divisible by patch_len ({patch_len})"
        )

        self.seq_len = hist_len
        self.patch_len = patch_len
        self.num_patches = hist_len // patch_len
        self.horizon = horizon

        self.patch_embedding = nn.Linear(patch_len * hist_input_dim, embed_dim)
        self.position_embedding = nn.Parameter(torch.randn(1, self.num_patches, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.future_embedding = nn.Linear(horizon * future_input_dim, embed_dim)
        self.fc_out = nn.Linear((self.num_patches * embed_dim) + embed_dim, horizon)

    def forward(self, x_hist, x_future, **kwargs):
        B, L, C = x_hist.shape
        if L != self.seq_len:
            raise ValueError(f"Expected x_hist length {self.seq_len}, got {L}.")

        patches = x_hist.reshape(B, self.num_patches, self.patch_len * C)
        x = self.patch_embedding(patches) + self.position_embedding

        enc_out = self.transformer_encoder(x)
        enc_flat = enc_out.reshape(B, -1)

        fut_flat = x_future[:, :self.horizon, :].reshape(B, -1)
        fut_emb = self.future_embedding(fut_flat)

        combined = torch.cat([enc_flat, fut_emb], dim=1)
        return self.fc_out(combined)