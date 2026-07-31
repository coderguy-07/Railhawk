"""
LSTM sequence model for fraud detection.

Input: last N transactions (sequence), 15 features each.
Export: ONNX Runtime for 3-5x speedup vs raw PyTorch (CPU).
Target: ~6ms ONNX inference (down from ~25ms PyTorch).

Why LSTM over Transformer: N=20 sequences, sparse fraud labels,
lower latency requirement. Transformer overkill for this scale.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# ── Sequence feature config per rail ─────────────────────────────────────────
# 15-feature subset — captures behavioral shift without full 466-feature overhead
SEQUENCE_FEATURES = [
    "amount_log",
    "hour_of_day",
    "day_of_week",
    "is_odd_hours",
    "channel_encoded",
    "rail_encoded",
    "time_since_last_txn_secs",  # computed from sequence ordering
    "amount_to_user_avg_ratio",
    "is_cross_border",
    "cvv_mismatch_flag",
    "three_ds_absent",
    "merchant_fraud_rate_30d",
    "is_prepaid",
    "biometric_quality_score",
    "session_duration_seconds",
]

SEQ_LEN = 20          # last 20 transactions
N_FEATURES = len(SEQUENCE_FEATURES)  # 15


# ── Model ─────────────────────────────────────────────────────────────────────

class FraudLSTM(nn.Module):
    """
    LSTM with MCC + channel embeddings.
    Output: sigmoid probability [0,1].
    """

    def __init__(
        self,
        n_features: int = N_FEATURES,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        lstm_out, (h_n, _) = self.lstm(x)
        # Use last hidden state
        last_hidden = h_n[-1]  # (batch, hidden_size)
        out = self.dropout(last_hidden)
        return self.sigmoid(self.fc(out)).squeeze(-1)  # (batch,)


# ── Training ──────────────────────────────────────────────────────────────────

def train_lstm(
    X_train: np.ndarray,   # (N, seq_len, n_features)
    y_train: np.ndarray,   # (N,)
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    pos_weight: float = 50.0,
    device_str: str = "cpu",
) -> tuple[FraudLSTM, dict[str, float]]:
    import mlflow
    from sklearn.metrics import average_precision_score

    device = torch.device(device_str)
    model = FraudLSTM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_t = torch.FloatTensor(X_train).to(device)
    y_t = torch.FloatTensor(y_train).to(device)
    X_v = torch.FloatTensor(X_val).to(device)
    y_v = torch.FloatTensor(y_val).to(device)

    best_auc_pr = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        # Mini-batch
        indices = torch.randperm(len(X_t))
        epoch_loss = 0.0
        for start in range(0, len(X_t), batch_size):
            idx = indices[start:start + batch_size]
            xb, yb = X_t[idx], y_t[idx]
            optimizer.zero_grad()
            # Re-use linear output before sigmoid for BCEWithLogitsLoss
            lstm_out, (h_n, _) = model.lstm(xb)
            last_hidden = h_n[-1]
            logits = model.fc(model.dropout(last_hidden)).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_preds = model(X_v).cpu().numpy()
        auc_pr = float(average_precision_score(y_val, val_preds))

        if auc_pr > best_auc_pr:
            best_auc_pr = auc_pr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            mlflow.log_metrics({"lstm_val_auc_pr": auc_pr, "lstm_epoch": epoch + 1})

    if best_state:
        model.load_state_dict(best_state)

    return model, {"val_auc_pr": best_auc_pr}


# ── ONNX export ───────────────────────────────────────────────────────────────

def export_onnx(model: FraudLSTM, output_path: Path) -> None:
    """Export trained LSTM to ONNX format for 3-5x inference speedup."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    dummy_input = torch.zeros(1, SEQ_LEN, N_FEATURES)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=17,
        input_names=["sequence"],
        output_names=["fraud_prob"],
        dynamic_axes={
            "sequence": {0: "batch_size"},
            "fraud_prob": {0: "batch_size"},
        },
        do_constant_folding=True,
    )


# ── ONNX inference ────────────────────────────────────────────────────────────

class LSTMONNXPredictor:
    """Loads ONNX model and provides fast CPU inference (~6ms for batch=1)."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, sequence: np.ndarray) -> float:
        """
        sequence: (seq_len, n_features) or (1, seq_len, n_features)
        Returns fraud probability [0,1].
        """
        if sequence.ndim == 2:
            sequence = sequence[np.newaxis, :]  # add batch dim
        inputs = {"sequence": sequence.astype(np.float32)}
        output = self._session.run(["fraud_prob"], inputs)[0]
        return float(output[0])

    @classmethod
    def load(cls, path: Path) -> "LSTMONNXPredictor":
        return cls(path)
