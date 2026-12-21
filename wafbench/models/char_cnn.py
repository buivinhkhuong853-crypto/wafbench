"""PyTorch character-level 1D-CNN + BiGRU detector with AMP support."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from wafbench.eval.calibration import TemperatureScaler, calibrate_thresholds
from wafbench.models.base import BaseDetector, directory_size_mb, merge_char_saliency
from wafbench.models.vocab import CharVocab
from wafbench.types import CLASSES, CalibrationResult, ParsedHttpRequest, TokenHighlight


class CharCnnBiGruNet(nn.Module):
    """Multi-scale character 1D-CNN followed by a bidirectional GRU classifier."""

    def __init__(
        self,
        vocab_size: int = 132,
        embed_dim: int = 48,
        conv_channels: int = 64,
        gru_hidden: int = 64,
        num_classes: int = 6,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv3 = nn.Conv1d(embed_dim, conv_channels, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, conv_channels, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(embed_dim, conv_channels, kernel_size=7, padding=3)
        self.bn = nn.BatchNorm1d(conv_channels * 3)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.gru = nn.GRU(
            input_size=conv_channels * 3,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        feat_dim = gru_hidden * 4  # max + mean pooling over bidirectional outputs
        self.norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, gru_hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 2, num_classes),
        )

    def forward_features(
        self,
        x: torch.Tensor,
        pad_mask_f: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = x.transpose(1, 2)  # (B, E, L)
        h3 = F.gelu(self.conv3(c))
        h5 = F.gelu(self.conv5(c))
        h7 = F.gelu(self.conv7(c))
        h = torch.cat([h3, h5, h7], dim=1)
        h = self.pool(self.bn(h)).transpose(1, 2)  # (B, L/2, 3C)
        out, _ = self.gru(h)
        if pad_mask_f is not None:
            mask = pad_mask_f.unsqueeze(-1)  # (B, L/2, 1)
            masked_for_max = out + (1.0 - mask) * (-1e4)
            max_pool = masked_for_max.max(dim=1).values
            mean_pool = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            max_pool = out.max(dim=1).values
            mean_pool = out.mean(dim=1)
        fused = self.norm(torch.cat([max_pool, mean_pool], dim=1))
        return self.head(self.dropout(fused))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)
        token_mask = (input_ids != 0).float().unsqueeze(1)
        pooled_mask = F.max_pool1d(token_mask, kernel_size=2).squeeze(1)
        return self.forward_features(emb, pad_mask_f=pooled_mask)


class CharCnnBiGruDetector(BaseDetector):
    """Character-level CNN-BiGRU detector supporting CUDA AMP and CPU fallback."""

    model_type = "char_cnn"

    def __init__(
        self,
        name: str = "char_cnn",
        max_len: int = 384,
        embed_dim: int = 48,
        conv_channels: int = 64,
        gru_hidden: int = 64,
        dropout: float = 0.25,
        epochs: int = 12,
        batch_size: int = 64,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-4,
        device: str = "auto",
        use_amp: bool = True,
        seed: int = 42,
        classes: tuple[str, ...] = CLASSES,
    ) -> None:
        super().__init__(name=name, classes=classes)
        self.max_len = max_len
        self.embed_dim = embed_dim
        self.conv_channels = conv_channels
        self.gru_hidden = gru_hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_amp = use_amp
        self.seed = seed
        self.vocab = CharVocab()

        self._device = self._resolve_device(device)
        self.net = CharCnnBiGruNet(
            vocab_size=self.vocab.size,
            embed_dim=embed_dim,
            conv_channels=conv_channels,
            gru_hidden=gru_hidden,
            num_classes=len(classes),
            dropout=dropout,
        ).to(self._device)
        self._saved_dir: Path | None = None

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(device)

    def _compute_class_weights(self, labels: np.ndarray) -> torch.Tensor:
        counts = np.bincount(labels, minlength=len(self.classes)).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        # Sqrt-dampened inverse-frequency weighting avoids extreme benign suppression.
        raw_weights = np.sqrt(counts.sum() / (len(self.classes) * counts))
        weights = raw_weights / max(float(raw_weights.mean()), 1e-6)
        return torch.tensor(weights, dtype=torch.float32, device=self._device)

    def _eval_macro_f1(self, x_arr: np.ndarray, y_arr: np.ndarray) -> float:
        probas = self._predict_array(x_arr)
        preds = np.argmax(probas, axis=1)
        f1s: list[float] = []
        for cls_id in range(len(self.classes)):
            tp = int(np.sum((preds == cls_id) & (y_arr == cls_id)))
            fp = int(np.sum((preds == cls_id) & (y_arr != cls_id)))
            fn = int(np.sum((preds != cls_id) & (y_arr == cls_id)))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
        return float(np.mean(f1s))

    def fit(
        self,
        train_requests: Sequence[ParsedHttpRequest],
        train_labels: Sequence[int],
        val_requests: Sequence[ParsedHttpRequest] | None = None,
        val_labels: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        torch.manual_seed(self.seed)
        if self._device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        x_train = self.vocab.encode_batch([r.canonical_text for r in train_requests], self.max_len)
        y_train = np.asarray(train_labels, dtype=np.int64)
        dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        x_val: np.ndarray | None = None
        y_val: np.ndarray | None = None
        if val_requests and val_labels is not None:
            x_val = self.vocab.encode_batch([r.canonical_text for r in val_requests], self.max_len)
            y_val = np.asarray(val_labels, dtype=np.int64)

        amp_enabled = self.use_amp and self._device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        criterion = nn.CrossEntropyLoss(
            weight=self._compute_class_weights(y_train),
            label_smoothing=0.05,
        )
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        warmup_epochs = min(2, max(0, self.epochs - 1))
        if warmup_epochs > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.2,
                total_iters=warmup_epochs,
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, self.epochs - warmup_epochs),
            )
            scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_sched, cosine_sched],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, self.epochs),
            )

        best_val_f1 = -1.0
        best_state = copy.deepcopy(self.net.state_dict())
        history: list[dict[str, float]] = []

        for epoch in range(1, self.epochs + 1):
            self.net.train()
            epoch_loss = 0.0
            for bx, by in loader:
                bx = bx.to(self._device, non_blocking=True)
                by = by.to(self._device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self._device.type, enabled=amp_enabled):
                    logits = self.net(bx)
                    loss = criterion(logits, by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                epoch_loss += float(loss.item()) * bx.size(0)
            scheduler.step()

            avg_loss = epoch_loss / max(1, len(dataset))
            record = {"epoch": float(epoch), "loss": round(avg_loss, 4)}
            if x_val is not None and y_val is not None:
                val_f1 = self._eval_macro_f1(x_val, y_val)
                record["val_macro_f1"] = round(val_f1, 4)
                if val_f1 >= best_val_f1:
                    best_val_f1 = val_f1
                    best_state = copy.deepcopy(self.net.state_dict())
            else:
                best_state = copy.deepcopy(self.net.state_dict())
            history.append(record)

        self.net.load_state_dict(best_state)
        self.net.eval()
        summary: dict[str, Any] = {
            "device": str(self._device),
            "amp_enabled": amp_enabled,
            "epochs": self.epochs,
            "best_val_macro_f1": round(best_val_f1, 4) if best_val_f1 >= 0 else None,
            "final_loss": history[-1]["loss"] if history else 0.0,
        }
        if x_val is not None and y_val is not None:
            val_logits = self._predict_logits_array(x_val)
            scaler_t = TemperatureScaler()
            temp = scaler_t.fit(val_logits, y_val)
            self.posthoc_method = "temperature"
            self.temperature = temp
            val_proba = scaler_t.transform_logits(val_logits)
            self.calibration = calibrate_thresholds(y_val, val_proba, classes=self.classes)
            self.calibrated_threshold = self.calibration.threshold_macro_f1
            summary["temperature"] = temp
            summary["calibrated_threshold"] = round(self.calibrated_threshold, 4)
            summary["val_macro_f1_tuned"] = round(self.calibration.val_macro_f1_tuned, 4)
        return summary

    def _predict_logits_array(self, x_arr: np.ndarray) -> np.ndarray:
        self.net.eval()
        if x_arr.shape[0] == 0:
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        amp_enabled = self.use_amp and self._device.type == "cuda"
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, x_arr.shape[0], self.batch_size):
                chunk = torch.from_numpy(x_arr[start : start + self.batch_size]).to(self._device)
                with torch.amp.autocast(device_type=self._device.type, enabled=amp_enabled):
                    logits = self.net(chunk)
                outputs.append(logits.float().cpu().numpy())
        return np.vstack(outputs).astype(np.float64)

    def _predict_array(self, x_arr: np.ndarray, *, apply_temp: bool = True) -> np.ndarray:
        logits = self._predict_logits_array(x_arr)
        if logits.shape[0] == 0:
            return logits
        temp = self.temperature if (apply_temp and self.temperature is not None) else 1.0
        scaled = logits / max(float(temp), 0.1)
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return (exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)).astype(np.float64)

    def predict_proba_raw(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        if not requests:
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        x_arr = self.vocab.encode_batch([r.canonical_text for r in requests], self.max_len)
        return self._predict_array(x_arr, apply_temp=False)

    def predict_proba(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        if not requests:
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        x_arr = self.vocab.encode_batch([r.canonical_text for r in requests], self.max_len)
        return self._predict_array(x_arr, apply_temp=True)

    def explain(self, request: ParsedHttpRequest, top_k: int = 5) -> list[TokenHighlight]:
        text = request.canonical_text
        if not text:
            return []
        ids = torch.tensor(
            [self.vocab.encode(text, self.max_len)], dtype=torch.long, device=self._device
        )
        self.net.eval()
        self.net.zero_grad(set_to_none=True)
        emb = self.net.embedding(ids).detach().requires_grad_(True)
        logits = self.net.forward_features(emb)
        probs = F.softmax(logits, dim=-1)[0]
        target = int(torch.argmax(probs[1:]).item()) + 1 if probs[0].item() < 0.8 else 0
        logits[0, target].backward()
        assert emb.grad is not None
        grad_norm = emb.grad[0].abs().sum(dim=-1).detach().cpu().numpy()
        # Strip leading BOS token so index aligns with characters of `text`.
        char_scores = grad_norm[1 : 1 + len(text)]
        return merge_char_saliency(text, char_scores, top_k=top_k, reason="char_cnn_saliency")

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), out / "model.pt")
        config = {
            "model_type": self.model_type,
            "name": self.name,
            "classes": list(self.classes),
            "max_len": self.max_len,
            "embed_dim": self.embed_dim,
            "conv_channels": self.conv_channels,
            "gru_hidden": self.gru_hidden,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "use_amp": self.use_amp,
            "seed": self.seed,
            "vocab": self.vocab.to_dict(),
            "device_trained": str(self._device),
            "parameter_count": self.parameter_count(),
            "calibrated_threshold": self.calibrated_threshold,
            "calibration": self.calibration.model_dump() if self.calibration else None,
            "posthoc_method": self.posthoc_method,
            "temperature": self.temperature,
        }
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        self._saved_dir = out
        return out

    @classmethod
    def load(cls, directory: str | Path) -> CharCnnBiGruDetector:
        in_dir = Path(directory)
        cfg = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
        detector = cls(
            name=cfg["name"],
            max_len=int(cfg["max_len"]),
            embed_dim=int(cfg["embed_dim"]),
            conv_channels=int(cfg["conv_channels"]),
            gru_hidden=int(cfg["gru_hidden"]),
            dropout=float(cfg["dropout"]),
            epochs=int(cfg.get("epochs", 12)),
            batch_size=int(cfg.get("batch_size", 64)),
            learning_rate=float(cfg.get("learning_rate", 2e-3)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
            use_amp=bool(cfg.get("use_amp", True)),
            seed=int(cfg.get("seed", 42)),
            classes=tuple(cfg.get("classes", CLASSES)),
        )
        state = torch.load(in_dir / "model.pt", map_location=detector._device, weights_only=True)
        detector.net.load_state_dict(state)
        detector.net.eval()
        detector.calibrated_threshold = float(cfg.get("calibrated_threshold", 0.5))
        if cfg.get("calibration") is not None:
            detector.calibration = CalibrationResult.model_validate(cfg["calibration"])
        detector.posthoc_method = str(cfg.get("posthoc_method", "none"))
        if cfg.get("temperature") is not None:
            detector.temperature = float(cfg["temperature"])
        detector._saved_dir = in_dir
        return detector

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def footprint_mb(self) -> float:
        if self._saved_dir is not None and self._saved_dir.exists():
            return directory_size_mb(self._saved_dir)
        return (self.parameter_count() * 4) / (1024.0 * 1024.0)

    def device_info(self) -> str:
        return str(self._device)

    def set_device(self, device: str) -> None:
        self._device = self._resolve_device(device)
        self.net.to(self._device)
        self.net.eval()
