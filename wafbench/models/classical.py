"""Classical ML detectors combining word + character TF-IDF n-grams."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from wafbench.eval.calibration import PlattCalibrator, calibrate_thresholds
from wafbench.models.base import BaseDetector, directory_size_mb
from wafbench.types import CLASSES, CalibrationResult, ParsedHttpRequest, TokenHighlight


def _build_classifier(classifier_type: str, seed: int) -> tuple[Any, str]:
    ctype = classifier_type.lower()
    if ctype == "logistic_regression":
        return (
            LogisticRegression(
                C=2.0,
                max_iter=600,
                class_weight="balanced",
                random_state=seed,
            ),
            "logistic_regression",
        )
    if ctype == "linear_svc":
        base_svc = LinearSVC(C=1.0, class_weight="balanced", random_state=seed, dual="auto")
        return CalibratedClassifierCV(base_svc, cv=3, method="sigmoid"), "linear_svc"
    if ctype == "lightgbm":
        try:
            from lightgbm import LGBMClassifier

            return (
                LGBMClassifier(
                    n_estimators=120,
                    learning_rate=0.08,
                    num_leaves=31,
                    subsample_for_bin=5000,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
                "lightgbm",
            )
        except ImportError:
            return (
                RandomForestClassifier(
                    n_estimators=150,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
                "random_forest",
            )
    if ctype == "random_forest":
        return (
            RandomForestClassifier(
                n_estimators=150,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            "random_forest",
        )
    raise ValueError(
        f"Unsupported classifier_type='{classifier_type}'. "
        "Choose from logistic_regression, linear_svc, lightgbm, random_forest."
    )


class ClassicalMLDetector(BaseDetector):
    """TF-IDF (word + char_wb) pipeline backed by linear or tree classifiers."""

    model_type = "classical"

    def __init__(
        self,
        name: str = "tfidf_lr",
        classifier_type: str = "logistic_regression",
        max_word_features: int = 8000,
        max_char_features: int = 16000,
        seed: int = 42,
        classes: tuple[str, ...] = CLASSES,
    ) -> None:
        super().__init__(name=name, classes=classes)
        self.classifier_type = classifier_type
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.seed = seed
        self.effective_backend = classifier_type
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        token_pattern=r"(?u)\b\w+\b|[<>/'\";:|&=(){}\[\]\\.-]+",
                        max_features=max_word_features,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=max_char_features,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )
        self.clf: Any = None
        self._platt: PlattCalibrator | None = None
        self._feature_names: list[str] | None = None
        self._saved_dir: Path | None = None

    def fit(
        self,
        train_requests: Sequence[ParsedHttpRequest],
        train_labels: Sequence[int],
        val_requests: Sequence[ParsedHttpRequest] | None = None,
        val_labels: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        texts = [req.canonical_text for req in train_requests]
        y = np.asarray(train_labels, dtype=np.int64)
        X = self.vectorizer.fit_transform(texts)
        self.clf, self.effective_backend = _build_classifier(self.classifier_type, self.seed)
        if self.effective_backend == "lightgbm":
            X = X.astype(np.float32)
        self.clf.fit(X, y)
        self._feature_names = None

        train_proba = self._predict_from_matrix(X)
        train_preds = np.argmax(train_proba, axis=1)
        train_acc = float(np.mean(train_preds == y))
        summary: dict[str, Any] = {
            "backend": self.effective_backend,
            "num_features": int(X.shape[1]),
            "train_accuracy": round(train_acc, 4),
        }
        self._platt = None
        if val_requests and val_labels is not None:
            raw_val_proba = self.predict_proba_raw(val_requests)
            platt = PlattCalibrator()
            a, b = platt.fit(raw_val_proba, val_labels)
            self._platt = platt
            self.posthoc_method = "platt"
            self.platt_a = a
            self.platt_b = b
            val_proba = platt.transform_proba(raw_val_proba)
            self.calibration = calibrate_thresholds(val_labels, val_proba, classes=self.classes)
            self.calibrated_threshold = self.calibration.threshold_macro_f1
            summary["platt_a"] = a
            summary["platt_b"] = b
            summary["calibrated_threshold"] = round(self.calibrated_threshold, 4)
            summary["val_macro_f1_tuned"] = round(self.calibration.val_macro_f1_tuned, 4)
        return summary

    def _predict_from_matrix(self, X: Any) -> np.ndarray:
        mat = X.astype(np.float32) if self.effective_backend == "lightgbm" else X
        raw_proba = self.clf.predict_proba(mat)
        full = np.zeros((raw_proba.shape[0], len(self.classes)), dtype=np.float64)
        clf_classes = getattr(self.clf, "classes_", np.arange(raw_proba.shape[1]))
        for col_idx, cls_id in enumerate(clf_classes):
            cid = int(cls_id)
            if 0 <= cid < len(self.classes):
                full[:, cid] = raw_proba[:, col_idx]
        row_sums = full.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        return full / row_sums

    def predict_proba_raw(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError(f"Detector '{self.name}' is not fitted.")
        if not requests:
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        texts = [req.canonical_text for req in requests]
        X = self.vectorizer.transform(texts)
        return self._predict_from_matrix(X)

    def predict_proba(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        raw = self.predict_proba_raw(requests)
        if self._platt is not None and raw.shape[0] > 0:
            return self._platt.transform_proba(raw)
        return raw

    def _get_feature_names(self) -> list[str]:
        if self._feature_names is None:
            raw_names = list(self.vectorizer.get_feature_names_out())
            self._feature_names = [n.split("__", 1)[-1] for n in raw_names]
        return self._feature_names

    def explain(self, request: ParsedHttpRequest, top_k: int = 5) -> list[TokenHighlight]:
        if self.clf is None:
            return []
        text = request.canonical_text
        X = self.vectorizer.transform([text])
        proba = self._predict_from_matrix(X)[0]
        target_cls = int(np.argmax(proba[1:])) + 1 if proba[0] < 0.8 else 0
        names = self._get_feature_names()

        row = X.tocoo()
        if row.nnz == 0:
            return []

        if hasattr(self.clf, "coef_"):
            coef = self.clf.coef_
            weights = coef[target_cls] if target_cls < coef.shape[0] else coef[0]
            scores = row.data * weights[row.col]
        elif hasattr(self.clf, "feature_importances_"):
            scores = row.data * self.clf.feature_importances_[row.col]
        else:
            # CalibratedClassifierCV fallback: inspect underlying LinearSVC estimators.
            coef_list = [
                cc.estimator.coef_
                for cc in getattr(self.clf, "calibrated_classifiers_", [])
                if hasattr(cc.estimator, "coef_")
            ]
            if coef_list:
                avg_coef = np.mean(coef_list, axis=0)
                weights = avg_coef[target_cls] if target_cls < avg_coef.shape[0] else avg_coef[0]
                scores = row.data * weights[row.col]
            else:
                scores = row.data

        order = np.argsort(scores)[::-1]
        highlights: list[TokenHighlight] = []
        seen_spans: set[tuple[int, int]] = set()
        lower_text = text.lower()
        for pos in order:
            feat_idx = int(row.col[pos])
            weight = float(scores[pos])
            if weight <= 0.0:
                continue
            token = names[feat_idx].strip()
            if len(token) < 2:
                continue
            match_idx = lower_text.find(token.lower())
            if match_idx == -1:
                m = re.search(re.escape(token), text, flags=re.IGNORECASE)
                match_idx = m.start() if m else -1
            if match_idx == -1:
                continue
            span = (match_idx, match_idx + len(token))
            if span in seen_spans:
                continue
            seen_spans.add(span)
            highlights.append(
                TokenHighlight(
                    start=span[0],
                    end=span[1],
                    text=text[span[0] : span[1]][:80],
                    weight=round(weight, 4),
                    reason=f"tfidf_{self.effective_backend}",
                )
            )
            if len(highlights) >= top_k:
                break
        return highlights

    def save(self, directory: str | Path) -> Path:
        if self.clf is None:
            raise RuntimeError(f"Cannot save unfitted detector '{self.name}'.")
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, out / "vectorizer.joblib", compress=3)
        joblib.dump(self.clf, out / "classifier.joblib", compress=3)
        metadata = {
            "model_type": self.model_type,
            "name": self.name,
            "classifier_type": self.classifier_type,
            "effective_backend": self.effective_backend,
            "max_word_features": self.max_word_features,
            "max_char_features": self.max_char_features,
            "seed": self.seed,
            "classes": list(self.classes),
            "parameter_count": self.parameter_count(),
            "calibrated_threshold": self.calibrated_threshold,
            "calibration": self.calibration.model_dump() if self.calibration else None,
            "posthoc_method": self.posthoc_method,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
        }
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._saved_dir = out
        return out

    @classmethod
    def load(cls, directory: str | Path) -> ClassicalMLDetector:
        in_dir = Path(directory)
        metadata = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        detector = cls(
            name=metadata["name"],
            classifier_type=metadata["classifier_type"],
            max_word_features=int(metadata.get("max_word_features", 8000)),
            max_char_features=int(metadata.get("max_char_features", 16000)),
            seed=int(metadata.get("seed", 42)),
            classes=tuple(metadata.get("classes", CLASSES)),
        )
        detector.effective_backend = metadata.get("effective_backend", detector.classifier_type)
        detector.vectorizer = joblib.load(in_dir / "vectorizer.joblib")
        detector.clf = joblib.load(in_dir / "classifier.joblib")
        detector.calibrated_threshold = float(metadata.get("calibrated_threshold", 0.5))
        if metadata.get("calibration") is not None:
            detector.calibration = CalibrationResult.model_validate(metadata["calibration"])
        detector.posthoc_method = str(metadata.get("posthoc_method", "none"))
        if metadata.get("platt_a") is not None and metadata.get("platt_b") is not None:
            detector.platt_a = float(metadata["platt_a"])
            detector.platt_b = float(metadata["platt_b"])
            detector._platt = PlattCalibrator(detector.platt_a, detector.platt_b)
        detector._saved_dir = in_dir
        return detector

    def parameter_count(self) -> int:
        if self.clf is None:
            return 0
        if hasattr(self.clf, "coef_"):
            return int(self.clf.coef_.size + self.clf.intercept_.size)
        if hasattr(self.clf, "calibrated_classifiers_"):
            return sum(
                int(cc.estimator.coef_.size + cc.estimator.intercept_.size)
                for cc in self.clf.calibrated_classifiers_
                if hasattr(cc.estimator, "coef_")
            )
        if hasattr(self.clf, "estimators_"):
            return sum(
                int(est.tree_.node_count) for est in self.clf.estimators_ if hasattr(est, "tree_")
            )
        if hasattr(self.clf, "booster_"):
            return int(self.clf.n_estimators * self.clf.num_leaves)
        return int(len(self._get_feature_names()))

    def footprint_mb(self) -> float:
        if self._saved_dir is not None and self._saved_dir.exists():
            return directory_size_mb(self._saved_dir)
        return 0.0
