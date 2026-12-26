"""M4 (SOTA #2): TabLLM table-to-text serialization + LoRA fine-tuned causal LLM."""

from __future__ import annotations

import copy
import json
import math
import random
from typing import Any, Mapping, Sequence

from benchmark_candidate.application.errors import ModelArtifactMissingError
from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.domain.model.candidate import Candidate, LabeledCandidate
from benchmark_candidate.domain.model.decision import N_CLASSES
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.training_summary import FitReport
from benchmark_candidate.domain.services.metrics import macro_f1

_ADAPTER_DIR = "adapter"
_META_ARTIFACT = "metadata.json"
_LABEL_TEXTS_SPACE = (" A", " B", " C")
_LABEL_TEXTS_PLAIN = ("A", "B", "C")
_RUBRIC_BLOCK = (
    "Evaluation guidelines:\n"
    "- Balance both execution performance (KPI, completion time, attendance) "
    "and growth potential (tasks completed, training hours, job involvement).\n"
    "- Do not rely only on polite phrasing or isolated harsh remarks when objective metrics disagree.\n"
    "- Choose A when performance or potential is insufficient; B for steady contributors with moderate "
    "metrics or developing high-potential interns; C only when metrics clearly show both high "
    "performance and strong potential.\n\n"
)


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    """Compute sample mean and standard deviation with safe non-zero floor."""
    mean = sum(values) / max(len(values), 1)
    if len(values) < 2:
        return mean, 1.0
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return mean, max(math.sqrt(var), 1e-6)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Compute a simple index-based quantile on pre-sorted values."""
    idx = min(max(int(q * len(sorted_values)), 0), len(sorted_values) - 1)
    return float(sorted_values[idx])


def _fit_hint_stats(train: Sequence[LabeledCandidate]) -> dict[str, float]:
    """Fit rating-vs-KPI z-score statistics on the training split only."""
    kpis = [float(item.candidate.features.kpi_execution_score) for item in train]
    ratings = [float(item.candidate.features.mentor_rating) for item in train]
    kpi_mean, kpi_std = _mean_and_std(kpis)
    rating_mean, rating_std = _mean_and_std(ratings)
    gaps = sorted(
        (r - rating_mean) / rating_std - (k - kpi_mean) / kpi_std
        for k, r in zip(kpis, ratings)
    )
    return {
        "kpi_mean": round(kpi_mean, 4),
        "kpi_std": round(kpi_std, 4),
        "rating_mean": round(rating_mean, 4),
        "rating_std": round(rating_std, 4),
        "gap_low": round(_quantile(gaps, 0.10), 4),
        "gap_high": round(_quantile(gaps, 0.90), 4),
    }


def _format_hint_block(candidate: Candidate, hint_stats: Mapping[str, float]) -> str:
    """Format attendance tier and train-normalized rating-vs-KPI discrepancy lines."""
    f = candidate.features
    att = float(f.attendance_rate)
    if att < 60.0:
        att_tier = "Critical (<60%)"
    elif att < 75.0:
        att_tier = "Warning (60-74.99%)"
    else:
        att_tier = "Acceptable (>=75%)"
    z_kpi = (float(f.kpi_execution_score) - hint_stats["kpi_mean"]) / hint_stats["kpi_std"]
    z_rating = (float(f.mentor_rating) - hint_stats["rating_mean"]) / hint_stats["rating_std"]
    z_gap = z_rating - z_kpi
    if z_gap >= hint_stats["gap_high"]:
        gap_status = "rating notably higher than KPI"
    elif z_gap <= hint_stats["gap_low"]:
        gap_status = "rating notably lower than KPI"
    else:
        gap_status = "aligned"
    return (
        "Quantitative summary:\n"
        f"- Attendance tier: {att_tier}\n"
        f"- Rating vs KPI gap (z-score): {z_gap:+.2f} ({gap_status})\n\n"
    )


def serialize_candidate(
    candidate: Candidate,
    hint_stats: Mapping[str, float] | None = None,
    include_rubric: bool = False,
) -> str:
    """Format a candidate's 14 tabular features and review text as a TabLLM prompt."""
    f = candidate.features
    rubric_block = _RUBRIC_BLOCK if include_rubric else ""
    hint_block = _format_hint_block(candidate, hint_stats) if hint_stats is not None else ""
    return (
        "Evaluate the end-of-internship candidate and choose one decision:\n"
        "A) End_No_Offer\n"
        "B) Extend_Internship\n"
        "C) Convert_Fulltime\n\n"
        f"{rubric_block}"
        "Candidate profile:\n"
        f"- Department: {f.department}\n"
        f"- Education level: {f.education_level}\n"
        f"- Work mode: {f.work_mode}\n"
        f"- Work hours per week: {f.work_hours_per_week:.1f}\n"
        f"- Remote work percentage: {f.remote_work_pct:.1f}%\n"
        f"- Tasks completed (3 months): {f.tasks_completed_3m:.0f}\n"
        f"- Completion time: {f.completion_time:.2f}\n"
        f"- Attendance rate: {f.attendance_rate:.2f}%\n"
        f"- Sick days (3 months): {f.sick_days_3m:.0f}\n"
        f"- Training hours (3 months): {f.training_hours_3m:.1f}\n"
        f"- Job involvement (1-4): {f.job_involvement:.0f}\n"
        f"- Teamwork satisfaction (1-4): {f.teamwork_satisfaction:.0f}\n"
        f"- Mentor rating (1-5): {f.mentor_rating:.2f}\n"
        f"- KPI execution score (0-100): {f.kpi_execution_score:.2f}\n"
        f"- Mentor review: {candidate.review.text}\n\n"
        f"{hint_block}"
        "Decision (answer with a single letter A, B, or C):"
    )


def _seed_everything(seed: int) -> None:
    """Set Python and PyTorch random seeds for reproducibility."""
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_label_token_ids(tokenizer: Any) -> list[int]:
    """Resolve three distinct single-token IDs representing classes A, B, and C."""
    for variants in (_LABEL_TEXTS_SPACE, _LABEL_TEXTS_PLAIN):
        ids: list[int] = []
        valid = True
        for text in variants:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) != 1:
                valid = False
                break
            ids.append(int(encoded[0]))
        if valid and len(set(ids)) == N_CLASSES:
            return ids
    raise ValueError("Tokenizer does not encode A/B/C labels as three distinct single tokens.")


class M4TabLlmLoraModel:
    """TabLLM adapter scoring serialized candidate prompts with LoRA verbalizer logits."""

    def __init__(
        self,
        name: str = "m4",
        llm_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        max_length: int = 512,
        batch_size: int = 4,
        grad_accum_steps: int = 4,
        epochs: int = 6,
        patience: int = 2,
        lr: float = 1.5e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        label_smoothing: float = 0.05,
        focal_gamma: float = 0.0,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        target_modules: Sequence[str] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        use_4bit: bool = True,
        gradient_checkpointing: bool = True,
        include_feature_hints: bool = False,
        include_rubric: bool = False,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing ({label_smoothing}) must be in [0.0, 1.0).")
        if focal_gamma < 0.0:
            raise ValueError(f"focal_gamma ({focal_gamma}) must be >= 0.0.")
        self.name = name
        self._llm_model_name = str(llm_model_name)
        self._max_length = int(max_length)
        self._batch_size = int(batch_size)
        self._grad_accum_steps = max(int(grad_accum_steps), 1)
        self._epochs = int(epochs)
        self._patience = int(patience)
        self._lr = float(lr)
        self._weight_decay = float(weight_decay)
        self._warmup_ratio = float(warmup_ratio)
        self._max_grad_norm = float(max_grad_norm)
        self._label_smoothing = float(label_smoothing)
        self._focal_gamma = float(focal_gamma)
        self._lora_r = int(lora_r)
        self._lora_alpha = int(lora_alpha)
        self._lora_dropout = float(lora_dropout)
        self._target_modules = tuple(str(m) for m in target_modules)
        self._use_4bit = bool(use_4bit)
        self._gradient_checkpointing = bool(gradient_checkpointing)
        self._include_feature_hints = bool(include_feature_hints)
        self._include_rubric = bool(include_rubric)
        self._seed = int(seed)
        self._device_preference = str(device)
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._label_token_ids: list[int] | None = None
        self._hint_stats: dict[str, float] | None = None
        self._resolved_device_cache: str | None = None

    def _resolve_device(self) -> str:
        """Select CUDA when requested as auto and available, otherwise CPU."""
        import torch

        if self._resolved_device_cache is None:
            if self._device_preference == "auto":
                self._resolved_device_cache = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._resolved_device_cache = self._device_preference
        return self._resolved_device_cache

    def _load_tokenizer(self) -> Any:
        """Load the causal LLM tokenizer with right padding and a valid pad token."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self._llm_model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        return tokenizer

    def _load_base_model(self, device: str) -> Any:
        """Load the causal LLM backbone in 4-bit NF4 on CUDA when enabled."""
        import torch
        from transformers import AutoModelForCausalLM

        if self._use_4bit and device.startswith("cuda"):
            from transformers import BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            return AutoModelForCausalLM.from_pretrained(
                self._llm_model_name,
                quantization_config=bnb_config,
                device_map={"": 0},
            )
        model = AutoModelForCausalLM.from_pretrained(self._llm_model_name)
        return model.to(device)

    def _build_loader(
        self,
        candidates: Sequence[Candidate],
        labels: Sequence[int] | None,
        shuffle: bool,
    ):
        """Tokenize serialized TabLLM prompts into a dynamically padded DataLoader."""
        prompts = [
            serialize_candidate(c, hint_stats=self._hint_stats, include_rubric=self._include_rubric)
            for c in candidates
        ]
        return self._make_dynamic_loader(prompts, labels=labels, shuffle=shuffle)

    def _make_dynamic_loader(
        self,
        prompts: Sequence[str],
        labels: Sequence[int] | None,
        shuffle: bool,
    ):
        """Build a DataLoader that dynamically pads each mini-batch to its own max length."""
        import torch
        from torch.utils.data import DataLoader, Dataset

        assert self._tokenizer is not None
        encoded = self._tokenizer(
            list(prompts),
            padding=False,
            truncation=True,
            max_length=self._max_length,
        )
        all_ids = encoded["input_ids"]
        all_masks = encoded["attention_mask"]
        pad_id = int(self._tokenizer.pad_token_id)

        class _PromptDataset(Dataset):
            def __len__(self) -> int:
                return len(all_ids)

            def __getitem__(self, idx: int):
                if labels is None:
                    return all_ids[idx], all_masks[idx]
                return all_ids[idx], all_masks[idx], int(labels[idx])

        def _collate(batch):
            max_len = max(len(item[0]) for item in batch)
            ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
            masks = torch.zeros((len(batch), max_len), dtype=torch.long)
            for row_idx, item in enumerate(batch):
                seq = item[0]
                m = item[1]
                ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                masks[row_idx, : len(m)] = torch.tensor(m, dtype=torch.long)
            if labels is None:
                return ids, masks
            y = torch.tensor([item[2] for item in batch], dtype=torch.long)
            return ids, masks, y

        return DataLoader(_PromptDataset(), batch_size=self._batch_size, shuffle=shuffle, collate_fn=_collate)

    def _extract_class_logits(self, input_ids, attention_mask):
        """Compute A/B/C verbalizer logits at the last non-pad position only."""
        import torch

        assert self._model is not None and self._label_token_ids is not None
        last_pos = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        token_ids = torch.tensor(self._label_token_ids, dtype=torch.long, device=input_ids.device)

        causal_lm = self._model
        if hasattr(causal_lm, "base_model") and hasattr(causal_lm.base_model, "model"):
            causal_lm = causal_lm.base_model.model
        backbone = getattr(causal_lm, "model", None) or getattr(causal_lm, "transformer", None)
        lm_head = getattr(causal_lm, "lm_head", None)
        if backbone is not None and lm_head is not None:
            hidden_states = backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            last_hidden = hidden_states[batch_indices, last_pos]
            last_logits = lm_head(last_hidden)
            return last_logits.index_select(dim=-1, index=token_ids).float()

        outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
        last_logits = outputs.logits[batch_indices, last_pos]
        return last_logits.index_select(dim=-1, index=token_ids).float()

    def _predict_loader(self, loader, device: str) -> list[list[float]]:
        """Compute softmax probabilities over A/B/C classes for every item in a loader."""
        import torch

        assert self._model is not None
        self._model.eval()
        all_probs: list[list[float]] = []
        with torch.no_grad():
            for batch in loader:
                input_ids, attention_mask = (t.to(device) for t in batch[:2])
                cls_logits = self._extract_class_logits(input_ids, attention_mask)
                probs = torch.softmax(cls_logits, dim=-1)
                all_probs.extend(probs.cpu().tolist())
        return all_probs

    def _trainable_state_dict(self) -> dict[str, Any]:
        """Snapshot only trainable LoRA parameters on CPU for compact checkpointing."""
        assert self._model is not None
        return {
            k: copy.deepcopy(v.detach().cpu())
            for k, v in self._model.named_parameters()
            if v.requires_grad
        }

    def _restore_trainable_state_dict(self, state: dict[str, Any]) -> None:
        """Load a saved snapshot of trainable LoRA parameters back into the model."""
        assert self._model is not None
        param_map = dict(self._model.named_parameters())
        for name, tensor in state.items():
            param_map[name].data.copy_(tensor.to(param_map[name].device, dtype=param_map[name].dtype))

    def fit(self, train: Sequence[LabeledCandidate], val: Sequence[LabeledCandidate]) -> FitReport:
        """Fine-tune QLoRA adapter on verbalizer logits and select best epoch by val Macro-F1."""
        import math

        import torch
        import torch.nn as nn
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import get_cosine_schedule_with_warmup

        _seed_everything(self._seed)
        device = self._resolve_device()
        train_candidates = [item.candidate for item in train]
        val_candidates = [item.candidate for item in val]
        y_train = [int(item.decision) for item in train]
        y_val = [int(item.decision) for item in val]

        tokenizer = self._load_tokenizer()
        self._tokenizer = tokenizer
        self._label_token_ids = _resolve_label_token_ids(tokenizer)

        self._hint_stats = _fit_hint_stats(train) if self._include_feature_hints else None
        train_loader = self._build_loader(train_candidates, y_train, shuffle=True)
        val_loader = self._build_loader(val_candidates, y_val, shuffle=False)

        base_model = self._load_base_model(device)
        base_model.config.use_cache = False
        if self._use_4bit and device.startswith("cuda"):
            base_model = prepare_model_for_kbit_training(
                base_model, use_gradient_checkpointing=self._gradient_checkpointing
            )
        elif self._gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()

        lora_config = LoraConfig(
            r=self._lora_r,
            lora_alpha=self._lora_alpha,
            lora_dropout=self._lora_dropout,
            target_modules=list(self._target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_config)
        self._model = model

        counts = [y_train.count(cls_idx) for cls_idx in range(N_CLASSES)]
        total = len(y_train)
        weights = [total / (N_CLASSES * max(c, 1)) for c in counts]
        class_weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
        if self._focal_gamma > 0.0:
            gamma = self._focal_gamma
            smoothing = self._label_smoothing

            def criterion(logits, targets):
                """Compute class-weighted focal loss using true target probabilities."""
                ce_loss = nn.functional.cross_entropy(
                    logits,
                    targets,
                    weight=class_weight_tensor,
                    reduction="none",
                    label_smoothing=smoothing,
                )
                log_probs = nn.functional.log_softmax(logits, dim=-1)
                pt = log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1).exp().clamp(1e-6, 1.0)
                denom = class_weight_tensor.index_select(0, targets).sum().clamp(min=1e-6)
                return (((1.0 - pt) ** gamma) * ce_loss).sum() / denom
        else:
            criterion = nn.CrossEntropyLoss(
                weight=class_weight_tensor,
                label_smoothing=self._label_smoothing,
            )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=self._lr, weight_decay=self._weight_decay)
        steps_per_epoch = max(math.ceil(len(train_loader) / self._grad_accum_steps), 1)
        total_steps = steps_per_epoch * self._epochs
        warmup_steps = int(total_steps * self._warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        best_score = -1.0
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        epochs_without_improve = 0
        history: list[dict[str, float]] = []
        n_trainable = sum(p.numel() for p in trainable_params)
        print(
            f"[{self.name}] device={device} use_4bit={self._use_4bit and device.startswith('cuda')} "
            f"grad_ckpt={self._gradient_checkpointing} feature_hints={self._include_feature_hints} "
            f"rubric={self._include_rubric} focal_gamma={self._focal_gamma} "
            f"trainable={n_trainable:,} batches/epoch={len(train_loader)} epochs={self._epochs}",
            flush=True,
        )

        import time

        for epoch in range(1, self._epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_batches = 0
            for batch_idx, batch in enumerate(train_loader, start=1):
                input_ids, attention_mask, y = (t.to(device) for t in batch)
                cls_logits = self._extract_class_logits(input_ids, attention_mask)
                raw_loss = criterion(cls_logits, y)
                if not torch.isfinite(raw_loss):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {batch_idx}.")
                loss = raw_loss / self._grad_accum_steps
                loss.backward()
                loss_sum += float(raw_loss.detach().cpu().item())
                n_batches += 1

                if batch_idx % self._grad_accum_steps == 0 or batch_idx == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, self._max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if epoch == 1 and (batch_idx % 25 == 0 or batch_idx == len(train_loader)):
                    elapsed = time.perf_counter() - epoch_start
                    print(
                        f"[{self.name}] epoch {epoch}/{self._epochs} batch {batch_idx}/{len(train_loader)} "
                        f"loss={loss_sum / n_batches:.4f} elapsed={elapsed:.1f}s",
                        flush=True,
                    )

            val_probs = self._predict_loader(val_loader, device)
            val_preds = [max(range(N_CLASSES), key=lambda i: (row[i], -i)) for row in val_probs]
            val_score = macro_f1(y_val, val_preds)
            epoch_sec = time.perf_counter() - epoch_start
            train_loss = loss_sum / max(n_batches, 1)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "val_macro_f1": round(val_score, 4),
                    "epoch_seconds": round(epoch_sec, 1),
                }
            )
            marker = ""
            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                best_state = self._trainable_state_dict()
                epochs_without_improve = 0
                marker = " *best*"
            else:
                epochs_without_improve += 1
            print(
                f"[{self.name}] epoch {epoch}/{self._epochs} train_loss={train_loss:.4f} "
                f"val_macro_f1={val_score:.4f} time={epoch_sec:.1f}s{marker}",
                flush=True,
            )
            if epochs_without_improve >= self._patience:
                break

        assert best_state is not None
        self._restore_trainable_state_dict(best_state)
        model.eval()
        return FitReport(
            val_macro_f1=best_score,
            details={
                "llm_model_name": self._llm_model_name,
                "max_length": self._max_length,
                "use_4bit": self._use_4bit and device.startswith("cuda"),
                "lora_r": self._lora_r,
                "lora_alpha": self._lora_alpha,
                "trainable_params": n_trainable,
                "best_epoch": best_epoch,
                "epochs_ran": len(history),
                "label_token_ids": self._label_token_ids,
                "focal_gamma": self._focal_gamma,
                "include_feature_hints": self._include_feature_hints,
                "include_rubric": self._include_rubric,
                "hint_stats": self._hint_stats,
                "device": device,
                "history": history,
            },
        )

    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]:
        """Predict class probability distributions for candidates from verbalizer logits."""
        if self._model is None or self._tokenizer is None or self._label_token_ids is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' is not fitted or loaded")
        if not candidates:
            return []
        device = self._resolve_device()
        loader = self._build_loader(candidates, labels=None, shuffle=False)
        probabilities = self._predict_loader(loader, device)
        return [
            Prediction.from_scores(candidate.candidate_id, row)
            for candidate, row in zip(candidates, probabilities)
        ]

    def save(self, store: ModelArtifactStore) -> None:
        """Persist trained LoRA adapter weights and metadata."""
        if self._model is None or self._label_token_ids is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' has nothing to save; call fit first")
        directory = store.directory_for(self.name)
        adapter_dir = directory / _ADAPTER_DIR
        self._model.save_pretrained(str(adapter_dir))
        metadata = {
            "llm_model_name": self._llm_model_name,
            "max_length": self._max_length,
            "batch_size": self._batch_size,
            "grad_accum_steps": self._grad_accum_steps,
            "label_smoothing": self._label_smoothing,
            "focal_gamma": self._focal_gamma,
            "lora_r": self._lora_r,
            "lora_alpha": self._lora_alpha,
            "lora_dropout": self._lora_dropout,
            "target_modules": list(self._target_modules),
            "use_4bit": self._use_4bit,
            "gradient_checkpointing": self._gradient_checkpointing,
            "include_feature_hints": self._include_feature_hints,
            "include_rubric": self._include_rubric,
            "hint_stats": self._hint_stats,
            "seed": self._seed,
            "device": self._device_preference,
            "label_token_ids": self._label_token_ids,
        }
        (directory / _META_ARTIFACT).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def load(self, store: ModelArtifactStore) -> None:
        """Restore the base causal LLM and trained LoRA adapter from artifact storage."""
        from peft import PeftModel

        directory = store.directory_for(self.name)
        adapter_dir = directory / _ADAPTER_DIR
        meta_path = directory / _META_ARTIFACT
        if not adapter_dir.exists() or not meta_path.exists():
            raise ModelArtifactMissingError(
                f"No saved artifacts for '{self.name}' at {directory}. Run `bc train {self.name}` first."
            )
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self._llm_model_name = str(metadata["llm_model_name"])
        self._max_length = int(metadata["max_length"])
        self._batch_size = int(metadata["batch_size"])
        self._grad_accum_steps = int(metadata.get("grad_accum_steps", 4))
        self._label_smoothing = float(metadata.get("label_smoothing", 0.0))
        self._focal_gamma = float(metadata.get("focal_gamma", 0.0))
        self._lora_r = int(metadata["lora_r"])
        self._lora_alpha = int(metadata["lora_alpha"])
        self._lora_dropout = float(metadata["lora_dropout"])
        self._target_modules = tuple(str(m) for m in metadata["target_modules"])
        self._use_4bit = bool(metadata.get("use_4bit", True))
        self._gradient_checkpointing = bool(metadata.get("gradient_checkpointing", True))
        self._include_feature_hints = bool(metadata.get("include_feature_hints", False))
        self._include_rubric = bool(metadata.get("include_rubric", False))
        raw_hint_stats = metadata.get("hint_stats")
        self._hint_stats = (
            {str(k): float(v) for k, v in raw_hint_stats.items()}
            if isinstance(raw_hint_stats, dict)
            else None
        )
        self._seed = int(metadata.get("seed", 42))
        self._device_preference = str(metadata.get("device", "auto"))
        self._resolved_device_cache = None
        self._tokenizer = self._load_tokenizer()
        self._label_token_ids = [int(i) for i in metadata["label_token_ids"]]

        device = self._resolve_device()
        base_model = self._load_base_model(device)
        base_model.config.use_cache = False
        if self._use_4bit and device.startswith("cuda"):
            from peft import prepare_model_for_kbit_training

            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        model.eval()
        self._model = model
