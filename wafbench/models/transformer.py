"""Compact HuggingFace-compatible Transformer detector with CUDA AMP support."""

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


class TinyTransformerNet(nn.Module):
    """Pre-LN compact Transformer encoder with strided Conv1d character stem.

    The stride-2 stem halves sequence length (e.g., 384 -> 192 tokens) to keep
    self-attention memory and latency practical on consumer GPUs (e.g., RTX 3050)
    and CPUs.
    """

    def __init__(
        self,
        vocab_size: int = 132,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        max_len: int = 384,
        num_classes: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.stem = nn.Conv1d(d_model, d_model, kernel_size=4, stride=2, padding=1)
        self.stem_norm = nn.LayerNorm(d_model)
        seq_after_stem = (max_len + 1) // 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_after_stem + 1, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward_from_embeddings(
        self,
        emb: torch.Tensor,
        pad_mask_f: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # emb: (B, L, D)
        bsz = emb.size(0)
        stem_out = F.gelu(self.stem(emb.transpose(1, 2))).transpose(1, 2)  # (B, L/2, D)
        stem_out = self.stem_norm(stem_out)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls_tok, stem_out], dim=1)
        tokens = tokens + self.pos_embedding[:, : tokens.size(1), :]
        encoded = self.encoder(tokens)
        cls_vec = encoded[:, 0, :]
        seq_out = encoded[:, 1:, :]
        if pad_mask_f is not None:
            mask = pad_mask_f.unsqueeze(-1)
            mean_vec = (seq_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            mean_vec = seq_out.mean(dim=1)
        fused = self.norm(torch.cat([cls_vec, mean_vec], dim=1))
        return self.classifier(self.dropout(fused))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)
        token_mask = (input_ids != 0).float().unsqueeze(1)
        pooled_mask = F.max_pool1d(token_mask, kernel_size=2, stride=2).squeeze(1)
        return self.forward_from_embeddings(emb, pad_mask_f=pooled_mask)


class TinyTransformerDetector(BaseDetector):
    """Lightweight Transformer detector with HF-compatible config serialization."""

    model_type = "tiny_transformer"

    def __init__(
        self,
        name: str = "tiny_transformer",
        max_len: int = 384,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
        epochs: int = 15,
        batch_size: int = 64,
        learning_rate: float = 1.5e-3,
        weight_decay: float = 1e-2,
        device: str = "auto",
        use_amp: bool = True,
        seed: int = 42,
        classes: tuple[str, ...] = CLASSES,
    ) -> None:
        super().__init__(name=name, classes=classes)
        self.max_len = max_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_amp = use_amp
        self.seed = seed
        self.vocab = CharVocab()

        self._device = self._resolve_device(device)
        self.net = TinyTransformerNet(
            vocab_size=self.vocab.size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            max_len=max_len,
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
            [self.vocab.encode(text, self.max_len)],
            dtype=torch.long,
            device=self._device,
        )
        self.net.eval()
        self.net.zero_grad(set_to_none=True)
        emb = self.net.embedding(ids).detach().requires_grad_(True)
        logits = self.net.forward_from_embeddings(emb)
        probs = F.softmax(logits, dim=-1)[0]
        target = int(torch.argmax(probs[1:]).item()) + 1 if probs[0].item() < 0.8 else 0
        logits[0, target].backward()
        assert emb.grad is not None
        grad_norm = emb.grad[0].abs().sum(dim=-1).detach().cpu().numpy()
        char_scores = grad_norm[1 : 1 + len(text)]
        return merge_char_saliency(text, char_scores, top_k=top_k, reason="transformer_saliency")

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), out / "model.pt")
        # HuggingFace-compatible config.json layout.
        config = {
            "model_type": self.model_type,
            "architectures": ["TinyTransformerForSequenceClassification"],
            "name": self.name,
            "id2label": {str(i): label for i, label in enumerate(self.classes)},
            "label2id": {label: i for i, label in enumerate(self.classes)},
            "vocab_size": self.vocab.size,
            "hidden_size": self.d_model,
            "num_attention_heads": self.nhead,
            "num_hidden_layers": self.num_layers,
            "intermediate_size": self.dim_feedforward,
            "max_position_embeddings": self.max_len,
            "hidden_dropout_prob": self.dropout,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "use_amp": self.use_amp,
            "seed": self.seed,
            "classes": list(self.classes),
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

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """HuggingFace-style alias for ``save``."""
        return self.save(save_directory)

    @classmethod
    def load(cls, directory: str | Path) -> TinyTransformerDetector:
        in_dir = Path(directory)
        cfg = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
        detector = cls(
            name=cfg.get("name", "tiny_transformer"),
            max_len=int(cfg["max_position_embeddings"]),
            d_model=int(cfg["hidden_size"]),
            nhead=int(cfg["num_attention_heads"]),
            num_layers=int(cfg["num_hidden_layers"]),
            dim_feedforward=int(cfg["intermediate_size"]),
            dropout=float(cfg["hidden_dropout_prob"]),
            epochs=int(cfg.get("epochs", 15)),
            batch_size=int(cfg.get("batch_size", 64)),
            learning_rate=float(cfg.get("learning_rate", 1.5e-3)),
            weight_decay=float(cfg.get("weight_decay", 1e-2)),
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

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path) -> TinyTransformerDetector:
        """HuggingFace-style alias for ``load``."""
        return cls.load(pretrained_model_name_or_path)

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
