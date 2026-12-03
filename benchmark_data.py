# benchmark_data.py
import re
import numpy as np
import pandas as pd

# ==============================================================================
# 1. CONFIGURE YOUR EXCEL FILE & SHEET NAMES HERE
# ==============================================================================
EXCEL_PATH = "Model Behavior_Results.xlsx"

# Map each tier key to its Excel tab name
SHEET_MAP = {
    "T1": "ISO",
    "T2": "Substation",
    "T3": "Ind Fac",
    "T4": "Microgrid",
}

# Display labels used in figure titles
TIER_NAMES = {
    "T1": "Tier 1: ISO (GW)",
    "T2": "Tier 2: Regional/Substation (MW)",
    "T3": "Tier 3: Facility/Feeder (kW)",
    "T4": "Tier 4: Microgrid (kW)",
}

MODELS = [
    "MLR Baseline",
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "Grid Transformer",
    "Seq2Seq LSTM",
    "PatchTST",
    "Direct LSTM",
]

MODEL_FAMILY = {
    "MLR Baseline": "Linear",
    "Random Forest": "Tabular",
    "XGBoost": "Tabular",
    "LightGBM": "Tabular",
    "Grid Transformer": "Deep Learning",
    "Seq2Seq LSTM": "Deep Learning",
    "PatchTST": "Deep Learning",
    "Direct LSTM": "Deep Learning",
}

# ==============================================================================
# 2. EXCEL PARSING HELPERS
# ==============================================================================
def _normalize_horizon(raw):
    text = str(raw).strip().lower()
    if "15" in text:
        return "15m"
    if "24" in text:
        return "24h"
    if "1" in text and "hr" in text:
        return "1h"
    return None

def _normalize_metric(raw):
    text = str(raw).strip().lower()
    if "wape" in text:
        return "wape"
    if "rmse" in text:
        return "rmse"
    if "mae" in text:
        return "mae"
    if "trn" in text or "train" in text:
        return "trn_latency"
    if "inf" in text:
        return "inf_latency"
    if "size" in text:
        return "model_size"
    return None

def _parse_cell(val, is_percent=False):
    """Parses raw floats, Excel percentage floats (0.0294 -> 2.94), and 'mean ± std' strings."""
    if pd.isna(val):
        return None, 0.0

    if isinstance(val, (int, float, np.number)):
        mean = float(val)
        # Excel stores formatted percentages like 2.94% as 0.0294
        if is_percent and abs(mean) < 1.0:
            mean *= 100.0
        return mean, 0.0

    s = str(val).strip()
    if not s or s in {"-", "--", "N/A", "nan"}:
        return None, 0.0

    parts = re.split(r"\s*(?:±|\+/-)\s*", s)
    mean = float(parts[0].replace("%", "").replace(",", "").strip())
    std = float(parts[1].replace("%", "").replace(",", "").strip()) if len(parts) > 1 else 0.0
    return mean, std

def _parse_tier_sheet(excel_path, sheet_name):
    df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None, engine="openpyxl")

    # Locate the metric header row (the row containing 'WAPE')
    metric_row_idx = None
    for r in range(min(10, len(df))):
        row_strs = [str(x).strip().lower() for x in df.iloc[r].tolist()]
        if any("wape" in s for s in row_strs):
            metric_row_idx = r
            break
    if metric_row_idx is None:
        raise ValueError(f"Could not find a 'WAPE' header row in sheet '{sheet_name}'.")

    horizon_row_idx = metric_row_idx - 1

    # Map (horizon, metric) -> column index, automatically skipping blank/black spacer columns
    col_map = {}
    current_horizon = None
    for c in range(1, df.shape[1]):
        m_raw = df.iloc[metric_row_idx, c]
        if pd.isna(m_raw) or str(m_raw).strip() == "":
            current_horizon = None  # Spacer column resets the horizon block
            continue

        h_raw = df.iloc[horizon_row_idx, c]
        if pd.notna(h_raw) and str(h_raw).strip() != "":
            current_horizon = _normalize_horizon(h_raw)

        metric_key = _normalize_metric(m_raw)
        if current_horizon and metric_key:
            col_map[(current_horizon, metric_key)] = c

    # Locate each model's row index (strips trailing ':' and extra whitespace)
    model_rows = {}
    for r in range(metric_row_idx + 1, len(df)):
        raw_name = df.iloc[r, 0]
        if pd.isna(raw_name):
            continue
        clean_name = str(raw_name).strip().rstrip(":")
        if clean_name in MODELS:
            model_rows[clean_name] = r

    # Extract structured arrays aligned to MODELS order
    wape_mean, wape_std = {}, {}
    for h in ["15m", "1h", "24h"]:
        col = col_map.get((h, "wape"))
        if col is None:
            wape_mean[h] = [None] * len(MODELS)
            wape_std[h] = [0.0] * len(MODELS)
        else:
            means, stds = [], []
            for m in MODELS:
                mu, sd = _parse_cell(df.iloc[model_rows[m], col], is_percent=True)
                means.append(mu)
                stds.append(sd)
            wape_mean[h] = means
            wape_std[h] = stds

    def _extract_24h(metric_key):
        col = col_map.get(("24h", metric_key))
        if col is None:
            return [None] * len(MODELS)
        return [_parse_cell(df.iloc[model_rows[m], col])[0] for m in MODELS]

    return (
        wape_mean,
        wape_std,
        _extract_24h("trn_latency"),
        _extract_24h("model_size"),
        _extract_24h("inf_latency"),
    )

# ==============================================================================
# 3. LOAD ALL TIERS ON IMPORT
# ==============================================================================
WAPE_MEAN = {}
WAPE_STD = {}
TRN_LATENCY_24H = {}
MODEL_SIZE_24H = {}
INF_LATENCY_24H = {}

for _tier_key, _sheet in SHEET_MAP.items():
    wm, ws, trn, sz, inf = _parse_tier_sheet(EXCEL_PATH, _sheet)
    WAPE_MEAN[_tier_key] = wm
    WAPE_STD[_tier_key] = ws
    TRN_LATENCY_24H[_tier_key] = trn
    MODEL_SIZE_24H[_tier_key] = sz
    INF_LATENCY_24H[_tier_key] = inf

def set_ieee_style(plt):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
    })

# Quick verification: run `python benchmark_data.py` to confirm clean parsing
if __name__ == "__main__":
    for t in SHEET_MAP:
        print(f"=== {TIER_NAMES[t]} ===")
        print("  24h WAPE (%):", WAPE_MEAN[t]["24h"])
        print("  24h Trn (s): ", TRN_LATENCY_24H[t])
        print("  24h Size(MB):", MODEL_SIZE_24H[t])