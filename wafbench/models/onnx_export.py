"""Optional ONNX export and ONNX Runtime CPU wrapper for neural detectors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from wafbench.models.char_cnn import CharCnnBiGruDetector
from wafbench.models.transformer import TinyTransformerDetector
from wafbench.models.vocab import CharVocab
from wafbench.types import ParsedHttpRequest

try:
    import onnx  # noqa: F401
    import onnxruntime as ort

    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ort = None
    ONNXRUNTIME_AVAILABLE = False

NeuralDetector = CharCnnBiGruDetector | TinyTransformerDetector


def export_detector_to_onnx(
    detector: NeuralDetector,
    output_path: str | Path,
    *,
    opset_version: int = 17,
) -> Path:
    """Export a PyTorch neural detector to an ONNX file with dynamic batch axis."""
    if not ONNXRUNTIME_AVAILABLE:
        raise RuntimeError(
            "ONNX export requires the optional 'onnx' extra: pip install -e '.[onnx]'"
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    original_device = detector.device_info()
    detector.set_device("cpu")
    try:
        detector.net.eval()
        dummy = torch.ones((1, detector.max_len), dtype=torch.long, device="cpu")
        torch.onnx.export(
            detector.net,
            (dummy,),
            str(out),
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )
    finally:
        if original_device != "cpu":
            detector.set_device(original_device)
    return out


class OnnxRuntimeSessionWrapper:
    """CPU ONNX Runtime inference wrapper mirroring ``predict_proba``."""

    def __init__(self, onnx_path: str | Path, max_len: int) -> None:
        if not ONNXRUNTIME_AVAILABLE or ort is None:
            raise RuntimeError(
                "ONNX Runtime is not installed. Install with: pip install -e '.[onnx]'"
            )
        self.onnx_path = Path(onnx_path)
        self.max_len = max_len
        self.vocab = CharVocab()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_ids(self, input_ids: np.ndarray) -> np.ndarray:
        """Run forward pass on pre-encoded ``int64`` token matrix."""
        logits = self.session.run(None, {self.input_name: input_ids})[0]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return (exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)).astype(np.float64)

    def predict_proba(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        """Encode requests and run ONNX Runtime CPU inference."""
        if not requests:
            return np.zeros((0, 0), dtype=np.float64)
        ids = self.vocab.encode_batch([r.canonical_text for r in requests], self.max_len)
        return self.predict_ids(ids)
