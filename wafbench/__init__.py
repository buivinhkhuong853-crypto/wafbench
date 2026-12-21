"""WAFBench: end-to-end web request anomaly detection and obfuscation benchmark."""

from wafbench.types import ATTACK_CLASSES, CLASSES, ID_TO_LABEL, LABEL_TO_ID

__version__ = "3.0.0"

__all__ = [
    "ATTACK_CLASSES",
    "CLASSES",
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "__version__",
]
