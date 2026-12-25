"""M1 (classical): [TF-IDF text + scaled numeric + one-hot categorical] -> calibrated Linear SVM."""

from __future__ import annotations

from typing import Any, Sequence

from benchmark_candidate.application.errors import ModelArtifactMissingError
from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.domain.model.candidate import Candidate, LabeledCandidate
from benchmark_candidate.domain.model.decision import Decision
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.training_summary import FitReport
from benchmark_candidate.domain.services.metrics import macro_f1

_ARTIFACT = "model.joblib"


class M1TfidfSvmModel:
    def __init__(
        self,
        name: str = "m1",
        c_grid: Sequence[float] = (0.1, 0.3, 1.0, 3.0),
        ngram_range: Sequence[int] = (1, 2),
        min_df: int = 2,
        calibration_cv: int = 5,
        seed: int = 42,
    ) -> None:
        self.name = name
        self._c_grid = tuple(float(c) for c in c_grid)
        self._ngram_range = (int(ngram_range[0]), int(ngram_range[1]))
        self._min_df = int(min_df)
        self._calibration_cv = int(calibration_cv)
        self._seed = int(seed)
        self._state: dict[str, Any] | None = None

    # ------------------------------------------------------------------ features
    def _matrix(self, candidates: Sequence[Candidate], state: dict[str, Any], fit: bool):
        import numpy as np
        from scipy import sparse

        texts = [c.review.text for c in candidates]
        numeric = np.array([c.features.numeric_values() for c in candidates], dtype=float)
        categorical = np.array([c.features.categorical_values() for c in candidates], dtype=object)

        if fit:
            text_part = state["vectorizer"].fit_transform(texts)
            numeric_part = state["scaler"].fit_transform(numeric)
            categorical_part = state["encoder"].fit_transform(categorical)
        else:
            text_part = state["vectorizer"].transform(texts)
            numeric_part = state["scaler"].transform(numeric)
            categorical_part = state["encoder"].transform(categorical)
        return sparse.hstack(
            [text_part, sparse.csr_matrix(numeric_part), sparse.csr_matrix(categorical_part)]
        ).tocsr()

    # ------------------------------------------------------------------ training
    def fit(self, train: Sequence[LabeledCandidate], val: Sequence[LabeledCandidate]) -> FitReport:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.svm import LinearSVC

        state: dict[str, Any] = {
            "vectorizer": TfidfVectorizer(
                ngram_range=self._ngram_range, min_df=self._min_df, sublinear_tf=True, lowercase=True
            ),
            "scaler": StandardScaler(),
            "encoder": OneHotEncoder(handle_unknown="ignore"),
        }
        x_train = self._matrix([item.candidate for item in train], state, fit=True)
        y_train = [int(item.decision) for item in train]
        x_val = self._matrix([item.candidate for item in val], state, fit=False)
        y_val = [int(item.decision) for item in val]

        best_score, best_c, best_clf = -1.0, None, None
        scores: dict[str, float] = {}
        for c in self._c_grid:
            svm = LinearSVC(C=c, class_weight="balanced", max_iter=20000, random_state=self._seed)
            clf = CalibratedClassifierCV(svm, cv=self._calibration_cv, method="sigmoid")
            clf.fit(x_train, y_train)
            score = macro_f1(y_val, [int(p) for p in clf.predict(x_val)])
            scores[str(c)] = round(score, 4)
            if score > best_score:  # ties keep the smaller C (more regularised)
                best_score, best_c, best_clf = score, c, clf

        assert best_clf is not None
        if [int(c) for c in best_clf.classes_] != [int(d) for d in Decision]:
            raise RuntimeError(f"Unexpected class order from classifier: {best_clf.classes_}")
        state["classifier"] = best_clf
        state["best_c"] = best_c
        self._state = state
        return FitReport(
            val_macro_f1=best_score,
            details={"best_c": best_c, "val_macro_f1_by_c": scores, "n_features": int(x_train.shape[1])},
        )

    # ----------------------------------------------------------------- inference
    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]:
        if self._state is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' is not fitted or loaded")
        if not candidates:
            return []
        matrix = self._matrix(candidates, self._state, fit=False)
        probabilities = self._state["classifier"].predict_proba(matrix)
        return [
            Prediction.from_scores(candidate.candidate_id, row.tolist())
            for candidate, row in zip(candidates, probabilities)
        ]

    # --------------------------------------------------------------- persistence
    def save(self, store: ModelArtifactStore) -> None:
        import joblib

        if self._state is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' has nothing to save; call fit first")
        joblib.dump(self._state, store.directory_for(self.name) / _ARTIFACT)

    def load(self, store: ModelArtifactStore) -> None:
        import joblib

        path = store.directory_for(self.name) / _ARTIFACT
        if not path.exists():
            raise ModelArtifactMissingError(
                f"No saved artifacts for '{self.name}' at {path}. Run `bc train {self.name}` first."
            )
        self._state = joblib.load(path)
