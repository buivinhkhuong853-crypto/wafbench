"""Dataset loaders and zero-leakage synthetic benchmark corpus generator."""

from wafbench.data.augmentation import build_adversarial_train_set
from wafbench.data.generator import (
    assert_zero_template_leakage,
    generate_benchmark_corpus,
    save_corpus,
)
from wafbench.data.loaders import (
    CSIC2010Loader,
    HttpParamsCsvLoader,
    load_corpus,
    load_jsonl,
    save_jsonl,
)

__all__ = [
    "CSIC2010Loader",
    "HttpParamsCsvLoader",
    "assert_zero_template_leakage",
    "build_adversarial_train_set",
    "generate_benchmark_corpus",
    "load_corpus",
    "load_jsonl",
    "save_corpus",
    "save_jsonl",
]
