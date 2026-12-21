"""Character-level vocabulary and tensor encoding utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
ASCII_OFFSET = 4
VOCAB_SIZE = ASCII_OFFSET + 128  # 132 tokens: special (4) + ASCII 0..127


class CharVocab:
    """Deterministic ASCII character vocabulary for neural sequence detectors."""

    pad_id: int = PAD_ID
    unk_id: int = UNK_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    size: int = VOCAB_SIZE

    def encode(self, text: str, max_len: int = 384) -> list[int]:
        """Encode ``text`` into token IDs bounded by ``max_len``."""
        limit = max(2, max_len)
        ids = [BOS_ID]
        for ch in text[: limit - 2]:
            code = ord(ch)
            if 0 <= code < 128:
                ids.append(ASCII_OFFSET + code)
            else:
                ids.append(UNK_ID)
        ids.append(EOS_ID)
        if len(ids) < limit:
            ids.extend([PAD_ID] * (limit - len(ids)))
        return ids[:limit]

    def encode_batch(self, texts: Sequence[str], max_len: int = 384) -> np.ndarray:
        """Encode a sequence of texts into an ``int64`` matrix ``(N, max_len)``."""
        arr = np.zeros((len(texts), max_len), dtype=np.int64)
        for idx, text in enumerate(texts):
            arr[idx] = self.encode(text, max_len=max_len)
        return arr

    def to_dict(self) -> dict[str, int]:
        """Serialize vocabulary metadata."""
        return {
            "pad_id": self.pad_id,
            "unk_id": self.unk_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "size": self.size,
        }
