import time
import os
import torch
import joblib


class TrainingTimer:
    """Context manager to cleanly measure training latency across both PyTorch and Tabular models."""
    def __init__(self, use_cuda=False):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.training_time = 0.0

    def __enter__(self):
        self.start()
        return self

    def start(self):
        if self.use_cuda:
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def stop(self):
        if self.use_cuda:
            torch.cuda.synchronize()
        self.training_time += time.perf_counter() - self.start_time


def profile_model_efficiency(model, test_input, training_time_seconds=0.0,
                             model_type="pytorch", save_path="temp_model"):
    results = {}

    # 1. Log Training Latency
    results['training_latency_seconds'] = training_time_seconds

    # 2. Measure Warmed, Averaged Inference Latency
    if model_type == "pytorch":
        model.eval()
        first_param = next(model.parameters(), None)
        use_cuda = torch.cuda.is_available() and (first_param is not None and first_param.is_cuda)

        def _forward():
            if isinstance(test_input, tuple):
                return model(*test_input)
            return model(test_input)

        n_warmup, n_runs = 10, 100
        with torch.no_grad():
            for _ in range(n_warmup):
                _forward()
            if use_cuda:
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            for _ in range(n_runs):
                _forward()
            if use_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

        results['inference_latency_seconds'] = elapsed / n_runs
    else:
        def _predict():
            if isinstance(model, (list, tuple)):
                for estimator in model:
                    estimator.predict(test_input)
            else:
                model.predict(test_input)

        n_warmup, n_runs = 1, 5
        for _ in range(n_warmup):
            _predict()

        start_time = time.perf_counter()
        for _ in range(n_runs):
            _predict()
        elapsed = time.perf_counter() - start_time

        results['inference_latency_seconds'] = elapsed / n_runs

    # 3. Measure Uncompressed Serialized Disk Footprint
    if model_type == "pytorch":
        filepath = f"{save_path}.pt"
        try:
            torch.save(model.state_dict(), filepath)
            results['size_mb'] = os.path.getsize(filepath) / (1024 * 1024)
            results['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
    else:
        filepath = f"{save_path}.joblib"
        try:
            joblib.dump(model, filepath)
            results['size_mb'] = os.path.getsize(filepath) / (1024 * 1024)
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

    return results