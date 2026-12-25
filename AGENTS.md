# AGENTS.md

Guidelines for coding agents working in `BENCHMARK-CANDIDATE` — a multimodal (14 tabular features + 1 English mentor review text) benchmark for end-of-internship candidate evaluation (`End_No_Offer`, `Extend_Internship`, `Convert_Fulltime`).

## 1. Mandatory Agent Rules

1. **No `.env` or secret/environment config access**
   - Never read, write, create, or print `.env`, `.env.*` (including `.env.example`), `*.pem`, `*.key`, `credentials*`, `secrets*`, token/auth files, or environment variables that may contain secrets.
   - Non-secret project configuration files (`configs/*.yaml`, `pyproject.toml`) are allowed.
2. **Always plan before implementing**
   - Present a concise plan and wait for explicit user approval before modifying any code, model config, or data pipeline file — even for small fixes.
   - Read-only questions, codebase inspection, and explanations do not require prior approval.
3. **Minimal function-level comments only**
   - Write brief one-line docstrings or comments stating what a function/class does.
   - Do not write verbose business-logic comments or narrate why a change was made inside source files.
   - Apply this rule to new or modified code; do not bulk-edit existing comments unless asked.
4. **Always log decisions to `DECISION_HISTORY.md`**
   - Whenever a substantive decision is made (architecture, data/pairing rules, model choice, hyperparameters, evaluation protocol, dependencies, or workflow rules), update `DECISION_HISTORY.md` in English: add it to the relevant section and append a timestamped entry (`- **YYYY-MM-DD HH:MM:** ...`) to the Changelog.
   - Keep existing Vietnamese history in `DECISION_HISTORY.md` intact unless asked to translate it.
   - Trivial formatting or typo fixes do not need to be logged.

## 2. Architecture Overview (Hexagonal / Ports & Adapters)

Dependency rule (strictly one-way): **`adapters -> application -> domain`**.
The `bootstrap/` composition root is the only module allowed to import both ports and concrete adapters.

```text
  Driving Adapter                   Application Layer                    Domain Core (Pure Python)
+------------------+    calls     +--------------------+    uses     +-----------------------------+
| CLI (`bc`)       | -----------> | Inbound Ports      | ----------> | model/                      |
| adapters/driving |              | TrainModelUseCase  |             |  Candidate (no labels)      |
+------------------+              | PredictCandidate   |             |  LabeledCandidate, Decision |
                                  | RunBenchmark       |             |  Prediction, FeatureSchema  |
  Composition Root                +--------------------+             |  EvaluationContext, Split   |
+------------------+                        ^                        |  EvaluationReport, Metrics  |
| bootstrap/       |                        | implements             +-----------------------------+
| container.py     |              +--------------------+    calls    | services/                   |
| model_registry   |              | Use Cases          | ----------> |  evaluator.py               |
| settings.py      |              | TrainModelService  |             |  metrics.py (Macro-F1, CI)  |
+------------------+              | PredictService     |             |  slicing.py (by profile)    |
        | wires                   | RunBenchmarkSvc    |             +-----------------------------+
        v                         +--------------------+
  Driven Adapters                           | calls
+------------------+                        v
| adapters/driven/ |              +--------------------+
| models/          |  implements  | Outbound Ports     |
| persistence/     | -----------> | ScoringModel       |
| artifacts/       |              | Trainable          |
| reporting/       |              | ModelCatalog       |
| tracking/        |              | CandidateRepo      |
+------------------+              | Artifact/PredStore |
                                  | ReportWriter       |
                                  | ExperimentTracker  |
                                  +--------------------+
```

## 3. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `src/benchmark_candidate/domain/model/` | Frozen dataclasses, `Decision` class order (`0, 1, 2`), `feature_schema.py` (single source of truth for 3 categorical + 11 numeric + 1 text feature), `PairingProfile`, `EvaluationContext`, `Prediction`, `EvaluationReport`, `Split`, `TrainingSummary`. |
| `src/benchmark_candidate/domain/services/` | Pure-Python evaluation (`evaluator.py`), classification metrics & bootstrap Macro-F1 CI (`metrics.py`), and `pairing_profile` slicing (`slicing.py`). |
| `src/benchmark_candidate/application/ports/inbound/` | `TrainModelUseCase`, `PredictCandidateUseCase`, `RunBenchmarkUseCase` (`BenchmarkResult`). |
| `src/benchmark_candidate/application/ports/outbound/` | `ScoringModel`, `Trainable`, `ModelCatalog`, `CandidateRepository`, `ModelArtifactStore`, `PredictionStore`, `ReportWriter`, `ExperimentTracker`. |
| `src/benchmark_candidate/application/usecases/` | `TrainModelService`, `PredictService`, `RunBenchmarkService`, `_model_loading.py` (`load_ready_model`). |
| `src/benchmark_candidate/adapters/driving/cli/` | `bc` CLI (`main.py`, `candidate_json.py`). Talks to application only through inbound ports. |
| `src/benchmark_candidate/adapters/driven/models/` | `ConfiguredModelCatalog` (`catalog.py`), `M1TfidfSvmModel` (`m1_tfidf_svm.py`), `PrecomputedPredictionsModel` (`precomputed_predictions.py`). |
| `src/benchmark_candidate/adapters/driven/persistence/` | `CsvCandidateRepository` (`{train,val,test}.csv` + `lineage_and_audit.csv`), `CsvPredictionStore`, `prediction_columns.py`. |
| `src/benchmark_candidate/adapters/driven/artifacts/` | `FsModelArtifactStore` (`<runs>/artifacts/<model>/`). |
| `src/benchmark_candidate/adapters/driven/reporting/` | `MarkdownReportWriter` (`<runs>/reports/benchmark_<split>.md`). |
| `src/benchmark_candidate/adapters/driven/tracking/` | `JsonExperimentTracker` (append-only `<runs>/experiments.jsonl`). |
| `src/benchmark_candidate/bootstrap/` | `settings.py` (loads YAML relative to project root), `model_registry.py` (`MODEL_FACTORIES`), `container.py` (`build_container`). |
| `src/build_dataset.py` | Standalone dataset cleaning and pairing script (`SEED = 42`), intentionally outside `benchmark_candidate`. |
| `configs/benchmark.yaml` | Local run config (`paths`, `seed`, `bootstrap.resamples`, `models`). |
| `datasets/raw/` | Read-only source CSVs used by `src/build_dataset.py`. |
| `datasets/processed/` | Cleaned, merged multimodal dataset consumed by `benchmark_candidate` (991 records). |
| `runs/` | Generated runtime outputs: `artifacts/`, `predictions/`, `reports/`, `experiments.jsonl`. |

## 4. Architectural & Data Invariants

- **Pure Python domain:** Never import `sklearn`, `torch`, `numpy`, `scipy`, `pandas`, or `transformers` inside `domain/` or `application/`.
- **No label leakage by type:** `ScoringModel.predict()` accepts only `Sequence[Candidate]` (no `Decision`, no `EvaluationContext`, no `nine_box_category`, no `pairing_profile`). Only `evaluator.py` receives `EvaluationContext` from `lineage_and_audit.csv`.
- **ISP model split:** Keep `ScoringModel` (`predict`) separate from `Trainable` (`fit`, `save`, `load`) so models trained on Colab participate via `precomputed`.
- **Model-specific preprocessing stays in adapters:** Tokenizers, TF-IDF vectorizers, scalers, encoders, and table-to-text serializers belong inside their model adapter, never in `domain/`.
- **Lazy imports & optional extras:** Import heavy ML libraries inside model factories or adapter methods. Keep dependency groups separated in `pyproject.toml` (`classic`, `bert`, `deep`, `llm`, `dev`) so M1 never pulls in `torch`.
- **Data boundary:** Treat `datasets/raw/` as read-only; `benchmark_candidate` reads only `datasets/processed/`. Keep `src/build_dataset.py` separate unless explicitly asked to refactor it.

## 5. Dataset & Reference Docs

- **`datasets/processed/`** already contains the cleaned, merged dataset built from multiple raw datasets (654 train / 116 val / 221 test = 991 unique records).
- Do not duplicate dataset schemas or historical rationale here — read these sources of truth when needed:
  - [`datasets/processed/DATASET_CARD.md`](datasets/processed/DATASET_CARD.md) — 19-column data dictionary, split counts, department and `pairing_profile` distributions.
  - [`datasets/processed/dataset_summary.json`](datasets/processed/dataset_summary.json) — machine-readable summary statistics.
  - [`DECISION_HISTORY.md`](DECISION_HISTORY.md) — project scope, dataset citations, pairing criteria, 4-model benchmark plan (`M1`–`M4`), and decision log.

## 6. CLI & Extension Workflow

- **CLI entry point** (declared in `pyproject.toml`; `--config` defaults to `configs/benchmark.yaml` or `BC_CONFIG`):
  - `bc train <model>`
  - `bc benchmark --models m1,m2 --split test` (`train` | `val` | `test`)
  - `bc predict --model <model> --candidate-json <path>`
- **Adding a new model** (do not modify `domain/` or `application/`):
  1. Add an adapter under `src/benchmark_candidate/adapters/driven/models/` implementing `ScoringModel` (and `Trainable` if trained locally).
  2. Register its lazy factory in `MODEL_FACTORIES` inside `src/benchmark_candidate/bootstrap/model_registry.py`.
  3. Add its entry under `models:` in `configs/benchmark.yaml` (or use `adapter: precomputed` with exported prediction CSVs).

## 7. Current Status & Known Gaps

- Implemented: Hexagonal skeleton, `src/build_dataset.py`, `bc` CLI, `m1_tfidf_svm`, and `precomputed` (`PrecomputedPredictionsModel`).
- Not yet implemented:
  - `M2` (`m2_bert_catboost`), `M3` (`m3_deberta_gmu`), and `M4` (`m4_tabllm_lora`) adapters (commented placeholders in `MODEL_FACTORIES`).
  - `configs/colab.yaml` (referenced in `configs/benchmark.yaml` comments, not yet created).
  - `tests/` directory (`pyproject.toml` sets `testpaths = ["tests"]`, not yet created).
