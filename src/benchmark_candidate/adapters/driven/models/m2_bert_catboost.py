"""M2 (foundational): [frozen BERT embeddings + tabular] -> CatBoost."""

from __future__ import annotations

import json
from typing import Any, Sequence

from benchmark_candidate.application.errors import ModelArtifactMissingError
from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.domain.model.candidate import Candidate, LabeledCandidate
from benchmark_candidate.domain.model.decision import Decision
from benchmark_candidate.domain.model.feature_schema import CATEGORICAL_FEATURES
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.training_summary import FitReport
from benchmark_candidate.domain.services.metrics import macro_f1

_MODEL_ARTIFACT = "model.cbm"
_META_ARTIFACT = "metadata.json"
_CAT_INDICES = list(range(len(CATEGORICAL_FEATURES)))


class M2BertCatBoostModel:
    """Two-stage hybrid adapter combining frozen BERT mean-pooled embeddings with CatBoost."""

    def __init__(
        self,
        name: str = "m2",
        bert_model_name: str = "bert-base-uncased",
        max_length: int = 256,
        batch_size: int = 32,
        pooling: str = "mean",
        iterations: int = 1000,
        learning_rate: float = 0.05,
        depth_grid: Sequence[int] = (4, 6),
        l2_leaf_reg: float = 3.0,
        early_stopping_rounds: int = 50,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        if pooling != "mean":
            raise ValueError(f"Unsupported pooling mode: {pooling}")
        self.name = name
        self._bert_model_name = str(bert_model_name)
        self._max_length = int(max_length)
        self._batch_size = int(batch_size)
        self._pooling = str(pooling)
        self._iterations = int(iterations)
        self._learning_rate = float(learning_rate)
        self._depth_grid = tuple(int(d) for d in depth_grid)
        self._l2_leaf_reg = float(l2_leaf_reg)
        self._early_stopping_rounds = int(early_stopping_rounds)
        self._seed = int(seed)
        self._device_preference = str(device)
        self._classifier: Any | None = None
        self._encoder: tuple[Any, Any, str] | None = None

    def _resolve_device(self) -> str:
        """Select CUDA when requested as auto and available, otherwise CPU."""
        import torch

        if self._device_preference == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self._device_preference

    def _get_encoder(self) -> tuple[Any, Any, str]:
        """Lazily load and cache the frozen BERT tokenizer and model."""
        if self._encoder is None:
            from transformers import AutoModel, AutoTokenizer

            device = self._resolve_device()
            tokenizer = AutoTokenizer.from_pretrained(self._bert_model_name)
            model = AutoModel.from_pretrained(self._bert_model_name)
            model.to(device)
            model.eval()
            self._encoder = (tokenizer, model, device)
        return self._encoder

    def _encode_texts(self, texts: Sequence[str]):
        """Compute masked mean-pooled BERT embeddings for a sequence of texts."""
        import numpy as np
        import torch

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        tokenizer, model, device = self._get_encoder()
        batches = []
        with torch.no_grad():
            for start in range(0, len(texts), self._batch_size):
                chunk = list(texts[start : start + self._batch_size])
                encoded = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)
                hidden = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                batches.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(batches)

    def _build_rows(self, candidates: Sequence[Candidate], embeddings) -> list[list[str | float]]:
        """Assemble mixed categorical, numeric, and embedding rows for CatBoost."""
        rows: list[list[str | float]] = []
        for candidate, emb in zip(candidates, embeddings):
            rows.append(
                [
                    *candidate.features.categorical_values(),
                    *candidate.features.numeric_values(),
                    *(float(v) for v in emb.tolist()),
                ]
            )
        return rows

    def fit(self, train: Sequence[LabeledCandidate], val: Sequence[LabeledCandidate]) -> FitReport:
        """Fit CatBoost on frozen BERT embeddings plus tabular features and tune depth on val."""
        from catboost import CatBoostClassifier, Pool

        train_candidates = [item.candidate for item in train]
        val_candidates = [item.candidate for item in val]
        y_train = [int(item.decision) for item in train]
        y_val = [int(item.decision) for item in val]

        train_emb = self._encode_texts([c.review.text for c in train_candidates])
        val_emb = self._encode_texts([c.review.text for c in val_candidates])
        train_pool = Pool(self._build_rows(train_candidates, train_emb), label=y_train, cat_features=_CAT_INDICES)
        val_pool = Pool(self._build_rows(val_candidates, val_emb), label=y_val, cat_features=_CAT_INDICES)

        best_score, best_depth, best_clf = -1.0, None, None
        scores: dict[str, float] = {}
        for depth in self._depth_grid:
            clf = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="TotalF1:average=Macro",
                auto_class_weights="Balanced",
                iterations=self._iterations,
                learning_rate=self._learning_rate,
                depth=depth,
                l2_leaf_reg=self._l2_leaf_reg,
                random_seed=self._seed,
                early_stopping_rounds=self._early_stopping_rounds,
                allow_writing_files=False,
                verbose=False,
            )
            clf.fit(train_pool, eval_set=val_pool, use_best_model=True)
            preds = [int(p) for p in clf.predict(val_pool).reshape(-1)]
            score = macro_f1(y_val, preds)
            scores[str(depth)] = round(score, 4)
            if score > best_score:
                best_score, best_depth, best_clf = score, depth, clf

        assert best_clf is not None
        if [int(c) for c in best_clf.classes_] != [int(d) for d in Decision]:
            raise RuntimeError(f"Unexpected class order from classifier: {best_clf.classes_}")
        self._classifier = best_clf
        _, _, device = self._get_encoder()
        n_features = len(CATEGORICAL_FEATURES) + len(train_candidates[0].features.numeric_values()) + int(train_emb.shape[1])
        return FitReport(
            val_macro_f1=best_score,
            details={
                "bert_model_name": self._bert_model_name,
                "pooling": self._pooling,
                "max_length": self._max_length,
                "best_depth": best_depth,
                "best_iteration": int(best_clf.get_best_iteration()),
                "val_macro_f1_by_depth": scores,
                "n_features": n_features,
                "device": device,
            },
        )

    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]:
        """Predict class probability distributions for candidates."""
        from catboost import Pool

        if self._classifier is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' is not fitted or loaded")
        if not candidates:
            return []
        embeddings = self._encode_texts([c.review.text for c in candidates])
        pool = Pool(self._build_rows(candidates, embeddings), cat_features=_CAT_INDICES)
        probabilities = self._classifier.predict_proba(pool)
        return [
            Prediction.from_scores(candidate.candidate_id, row.tolist())
            for candidate, row in zip(candidates, probabilities)
        ]

    def save(self, store: ModelArtifactStore) -> None:
        """Persist the fitted CatBoost model and BERT encoder metadata."""
        if self._classifier is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' has nothing to save; call fit first")
        directory = store.directory_for(self.name)
        self._classifier.save_model(str(directory / _MODEL_ARTIFACT))
        metadata = {
            "bert_model_name": self._bert_model_name,
            "max_length": self._max_length,
            "batch_size": self._batch_size,
            "pooling": self._pooling,
            "device": self._device_preference,
        }
        (directory / _META_ARTIFACT).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def load(self, store: ModelArtifactStore) -> None:
        """Restore the CatBoost model and encoder metadata from artifact storage."""
        from catboost import CatBoostClassifier

        directory = store.directory_for(self.name)
        model_path = directory / _MODEL_ARTIFACT
        meta_path = directory / _META_ARTIFACT
        if not model_path.exists() or not meta_path.exists():
            raise ModelArtifactMissingError(
                f"No saved artifacts for '{self.name}' at {directory}. Run `bc train {self.name}` first."
            )
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self._bert_model_name = str(metadata["bert_model_name"])
        self._max_length = int(metadata["max_length"])
        self._batch_size = int(metadata["batch_size"])
        self._pooling = str(metadata["pooling"])
        self._device_preference = str(metadata.get("device", "auto"))
        self._encoder = None
        clf = CatBoostClassifier()
        clf.load_model(str(model_path))
        self._classifier = clf
