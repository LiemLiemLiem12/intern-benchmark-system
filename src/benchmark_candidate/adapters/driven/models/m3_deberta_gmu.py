"""M3 (SOTA #1): DeBERTa-v3 + FT-Transformer + Gated Multimodal Unit (GMU)."""

from __future__ import annotations

import copy
import json
import math
import random
from typing import Any, Sequence

from benchmark_candidate.application.errors import ModelArtifactMissingError
from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.domain.model.candidate import Candidate, LabeledCandidate
from benchmark_candidate.domain.model.decision import N_CLASSES
from benchmark_candidate.domain.model.feature_schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.training_summary import FitReport
from benchmark_candidate.domain.services.metrics import macro_f1

_MODEL_ARTIFACT = "model.pt"
_META_ARTIFACT = "metadata.json"
_N_NUM = len(NUMERIC_FEATURES)
_N_CAT = len(CATEGORICAL_FEATURES)


class _TabularPreprocessor:
    """Fits numeric standardization and categorical vocabularies on training data only."""

    def __init__(
        self,
        num_mean: list[float] | None = None,
        num_std: list[float] | None = None,
        cat_vocabs: list[dict[str, int]] | None = None,
    ) -> None:
        self.num_mean = num_mean or []
        self.num_std = num_std or []
        self.cat_vocabs = cat_vocabs or []

    @property
    def vocab_sizes(self) -> list[int]:
        """Return embedding table sizes including index 0 reserved for unseen categories."""
        return [len(vocab) + 1 for vocab in self.cat_vocabs]

    def fit(self, candidates: Sequence[Candidate]) -> None:
        """Compute per-column numeric mean/std and categorical value-to-id mappings."""
        n = len(candidates)
        if n == 0:
            raise ValueError("Cannot fit tabular preprocessor on empty training data")
        num_rows = [c.features.numeric_values() for c in candidates]
        means: list[float] = []
        stds: list[float] = []
        for col in range(_N_NUM):
            values = [row[col] for row in num_rows]
            mean = sum(values) / n
            var = sum((v - mean) ** 2 for v in values) / n
            std = math.sqrt(var)
            means.append(mean)
            stds.append(std if std > 1e-6 else 1.0)
        vocabs: list[dict[str, int]] = []
        for col in range(_N_CAT):
            uniques = sorted({c.features.categorical_values()[col] for c in candidates})
            vocabs.append({value: idx + 1 for idx, value in enumerate(uniques)})
        self.num_mean = means
        self.num_std = stds
        self.cat_vocabs = vocabs

    def transform(self, candidates: Sequence[Candidate]) -> tuple[list[list[float]], list[list[int]]]:
        """Convert candidates into standardized numeric lists and integer categorical IDs."""
        num_out: list[list[float]] = []
        cat_out: list[list[int]] = []
        for candidate in candidates:
            raw_num = candidate.features.numeric_values()
            raw_cat = candidate.features.categorical_values()
            num_out.append([(raw_num[i] - self.num_mean[i]) / self.num_std[i] for i in range(_N_NUM)])
            cat_out.append([self.cat_vocabs[i].get(raw_cat[i], 0) for i in range(_N_CAT)])
        return num_out, cat_out

    def to_dict(self) -> dict[str, Any]:
        """Serialize preprocessor state to a JSON-compatible dictionary."""
        return {
            "num_mean": self.num_mean,
            "num_std": self.num_std,
            "cat_vocabs": self.cat_vocabs,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "_TabularPreprocessor":
        """Restore preprocessor state from a serialized dictionary."""
        return cls(
            num_mean=[float(v) for v in payload["num_mean"]],
            num_std=[float(v) for v in payload["num_std"]],
            cat_vocabs=[{str(k): int(v) for k, v in vocab.items()} for vocab in payload["cat_vocabs"]],
        )


def _seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_network(
    text_model_name: str,
    vocab_sizes: Sequence[int],
    ft_d_token: int,
    ft_n_heads: int,
    ft_n_layers: int,
    ft_ff_mult: int,
    d_fusion: int,
    dropout: float,
    freeze_layers: int,
    pretrained_text: bool,
    text_modality_dropout: float = 0.0,
    use_aux_tab_head: bool = False,
):
    """Build the DeBERTa-v3 + FT-Transformer + GMU PyTorch module."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class _FTTransformer(nn.Module):
        """Lightweight Feature Tokenizer + Transformer encoder for mixed tabular inputs."""

        def __init__(self) -> None:
            super().__init__()
            self.num_weight = nn.Parameter(torch.empty(_N_NUM, ft_d_token))
            self.num_bias = nn.Parameter(torch.zeros(_N_NUM, ft_d_token))
            nn.init.xavier_uniform_(self.num_weight)
            self.cat_embeddings = nn.ModuleList([nn.Embedding(size, ft_d_token) for size in vocab_sizes])
            self.cls_token = nn.Parameter(torch.zeros(1, 1, ft_d_token))
            layer = nn.TransformerEncoderLayer(
                d_model=ft_d_token,
                nhead=ft_n_heads,
                dim_feedforward=ft_d_token * ft_ff_mult,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=ft_n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(ft_d_token)

        def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
            batch_size = x_num.size(0)
            num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
            cat_tokens = torch.stack(
                [emb(x_cat[:, idx]) for idx, emb in enumerate(self.cat_embeddings)],
                dim=1,
            )
            cls = self.cls_token.expand(batch_size, -1, -1)
            tokens = torch.cat([cls, num_tokens, cat_tokens], dim=1)
            encoded = self.encoder(tokens)
            return self.norm(encoded[:, 0])

    class _GatedMultimodalUnit(nn.Module):
        """Gated fusion layer balancing text and tabular representations per candidate."""

        def __init__(self, text_dim: int, tab_dim: int) -> None:
            super().__init__()
            self.text_norm = nn.LayerNorm(text_dim)
            self.tab_norm = nn.LayerNorm(tab_dim)
            self.text_proj = nn.Linear(text_dim, d_fusion)
            self.tab_proj = nn.Linear(tab_dim, d_fusion)
            self.gate = nn.Linear(text_dim + tab_dim, d_fusion)
            self.dropout = nn.Dropout(dropout)

        def forward(self, h_text: torch.Tensor, h_tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            t_in = self.text_norm(h_text)
            v_in = self.tab_norm(h_tab)
            t_feat = torch.tanh(self.text_proj(self.dropout(t_in)))
            v_feat = torch.tanh(self.tab_proj(self.dropout(v_in)))
            z = torch.sigmoid(self.gate(torch.cat([t_in, v_in], dim=-1)))
            fused = z * t_feat + (1.0 - z) * v_feat
            return fused, z

    class _DebertaFtGmuNet(nn.Module):
        """End-to-end multimodal classifier combining DeBERTa-v3, FT-Transformer, and GMU."""

        def __init__(self) -> None:
            super().__init__()
            if pretrained_text:
                self.text_encoder = AutoModel.from_pretrained(text_model_name).float()
            else:
                config = AutoConfig.from_pretrained(text_model_name)
                self.text_encoder = AutoModel.from_config(config).float()
            if freeze_layers > 0:
                self._freeze_text_bottom(freeze_layers)
            text_dim = int(self.text_encoder.config.hidden_size)
            self.tabular_encoder = _FTTransformer()
            self.gmu = _GatedMultimodalUnit(text_dim=text_dim, tab_dim=ft_d_token)
            self.classifier = nn.Sequential(
                nn.LayerNorm(d_fusion),
                nn.Dropout(dropout),
                nn.Linear(d_fusion, N_CLASSES),
            )
            self.tab_aux_head = nn.Linear(ft_d_token, N_CLASSES) if use_aux_tab_head else None

        def _freeze_text_bottom(self, num_layers: int) -> None:
            if hasattr(self.text_encoder, "embeddings"):
                for param in self.text_encoder.embeddings.parameters():
                    param.requires_grad = False
            if hasattr(self.text_encoder, "encoder") and hasattr(self.text_encoder.encoder, "layer"):
                for layer in self.text_encoder.encoder.layer[:num_layers]:
                    for param in layer.parameters():
                        param.requires_grad = False

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            x_num: torch.Tensor,
            x_cat: torch.Tensor,
            return_tab_logits: bool = False,
        ):
            outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            h_text = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            if self.training and text_modality_dropout > 0.0:
                keep = (torch.rand(h_text.size(0), 1, device=h_text.device) >= text_modality_dropout).to(h_text.dtype)
                h_text = h_text * keep
            h_tab = self.tabular_encoder(x_num, x_cat)
            fused, gate = self.gmu(h_text, h_tab)
            logits = self.classifier(fused)
            if return_tab_logits and self.tab_aux_head is not None:
                return logits, gate, self.tab_aux_head(h_tab)
            return logits, gate

    return _DebertaFtGmuNet()


class M3DebertaGmuModel:
    """Deep cross-modal adapter using DeBERTa-v3, FT-Transformer, and a Gated Multimodal Unit."""

    def __init__(
        self,
        name: str = "m3",
        text_model_name: str = "microsoft/deberta-v3-base",
        max_length: int = 256,
        batch_size: int = 16,
        epochs: int = 10,
        patience: int = 4,
        text_lr: float = 2e-5,
        head_lr: float = 3e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        ft_d_token: int = 64,
        ft_n_heads: int = 4,
        ft_n_layers: int = 2,
        ft_ff_mult: int = 2,
        d_fusion: int = 128,
        dropout: float = 0.2,
        freeze_layers: int = 0,
        label_smoothing: float = 0.0,
        aux_tab_loss_weight: float = 0.0,
        text_modality_dropout: float = 0.0,
        amp: str = "off",
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        if amp not in ("off", "fp16", "bf16"):
            raise ValueError(f"Unsupported amp mode: {amp!r}. Expected 'off', 'fp16', or 'bf16'.")
        if ft_d_token % ft_n_heads != 0:
            raise ValueError(f"ft_d_token ({ft_d_token}) must be divisible by ft_n_heads ({ft_n_heads}).")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing ({label_smoothing}) must be in [0.0, 1.0).")
        if aux_tab_loss_weight < 0.0:
            raise ValueError(f"aux_tab_loss_weight ({aux_tab_loss_weight}) must be >= 0.0.")
        if not (0.0 <= text_modality_dropout < 1.0):
            raise ValueError(f"text_modality_dropout ({text_modality_dropout}) must be in [0.0, 1.0).")
        self.name = name
        self._text_model_name = str(text_model_name)
        self._max_length = int(max_length)
        self._batch_size = int(batch_size)
        self._epochs = int(epochs)
        self._patience = int(patience)
        self._text_lr = float(text_lr)
        self._head_lr = float(head_lr)
        self._weight_decay = float(weight_decay)
        self._warmup_ratio = float(warmup_ratio)
        self._max_grad_norm = float(max_grad_norm)
        self._ft_d_token = int(ft_d_token)
        self._ft_n_heads = int(ft_n_heads)
        self._ft_n_layers = int(ft_n_layers)
        self._ft_ff_mult = int(ft_ff_mult)
        self._d_fusion = int(d_fusion)
        self._dropout = float(dropout)
        self._freeze_layers = int(freeze_layers)
        self._label_smoothing = float(label_smoothing)
        self._aux_tab_loss_weight = float(aux_tab_loss_weight)
        self._text_modality_dropout = float(text_modality_dropout)
        self._amp = str(amp)
        self._seed = int(seed)
        self._device_preference = str(device)
        self._preprocessor: _TabularPreprocessor | None = None
        self._tokenizer: Any | None = None
        self._net: Any | None = None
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

    def _get_tokenizer(self) -> Any:
        """Lazily load and cache the DeBERTa tokenizer."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self._text_model_name)
        return self._tokenizer

    def _amp_context(self, device: str):
        """Return the configured autocast context for CUDA or a no-op context."""
        from contextlib import nullcontext

        import torch

        if device.startswith("cuda") and self._amp != "off":
            dtype = torch.float16 if self._amp == "fp16" else torch.bfloat16
            return torch.amp.autocast("cuda", dtype=dtype)
        return nullcontext()

    def _build_loader(
        self,
        candidates: Sequence[Candidate],
        labels: Sequence[int] | None,
        shuffle: bool,
    ):
        """Tokenize text and tabular inputs into a PyTorch DataLoader."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        assert self._preprocessor is not None
        tokenizer = self._get_tokenizer()
        encoded = tokenizer(
            [c.review.text for c in candidates],
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        num_rows, cat_rows = self._preprocessor.transform(candidates)
        x_num = torch.tensor(num_rows, dtype=torch.float32)
        x_cat = torch.tensor(cat_rows, dtype=torch.long)
        if labels is None:
            dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], x_num, x_cat)
        else:
            y = torch.tensor(labels, dtype=torch.long)
            dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], x_num, x_cat, y)
        return DataLoader(dataset, batch_size=self._batch_size, shuffle=shuffle)

    def _predict_loader(self, loader, device: str) -> tuple[list[list[float]], float]:
        """Run inference over a loader and return probabilities plus mean text gate."""
        import torch

        assert self._net is not None
        self._net.eval()
        all_probs: list[list[float]] = []
        gate_sum = 0.0
        n_items = 0
        with torch.no_grad():
            for batch in loader:
                input_ids, attention_mask, x_num, x_cat = (t.to(device) for t in batch[:4])
                with self._amp_context(device):
                    logits, gate = self._net(input_ids, attention_mask, x_num, x_cat)
                    probs = torch.softmax(logits.float(), dim=-1)
                all_probs.extend(probs.cpu().tolist())
                gate_sum += float(gate.float().mean(dim=-1).sum().cpu().item())
                n_items += int(input_ids.size(0))
        mean_gate = gate_sum / n_items if n_items else 0.0
        return all_probs, mean_gate

    def _optimizer_groups(self, net) -> list[dict[str, Any]]:
        """Create differential learning rate and weight decay parameter groups."""
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias")
        text_decay, text_nodecay, head_decay, head_nodecay = [], [], [], []
        for param_name, param in net.named_parameters():
            if not param.requires_grad:
                continue
            is_text = param_name.startswith("text_encoder.")
            skip_wd = any(key in param_name for key in no_decay)
            if is_text and skip_wd:
                text_nodecay.append(param)
            elif is_text:
                text_decay.append(param)
            elif skip_wd:
                head_nodecay.append(param)
            else:
                head_decay.append(param)
        groups = [
            {"params": text_decay, "lr": self._text_lr, "weight_decay": self._weight_decay},
            {"params": text_nodecay, "lr": self._text_lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": self._head_lr, "weight_decay": self._weight_decay},
            {"params": head_nodecay, "lr": self._head_lr, "weight_decay": 0.0},
        ]
        return [group for group in groups if group["params"]]

    def fit(self, train: Sequence[LabeledCandidate], val: Sequence[LabeledCandidate]) -> FitReport:
        """Train DeBERTa-v3 + FT-Transformer + GMU and select best checkpoint by val Macro-F1."""
        import torch
        import torch.nn as nn
        from transformers import get_cosine_schedule_with_warmup

        _seed_everything(self._seed)
        device = self._resolve_device()
        train_candidates = [item.candidate for item in train]
        val_candidates = [item.candidate for item in val]
        y_train = [int(item.decision) for item in train]
        y_val = [int(item.decision) for item in val]

        preprocessor = _TabularPreprocessor()
        preprocessor.fit(train_candidates)
        self._preprocessor = preprocessor

        train_loader = self._build_loader(train_candidates, y_train, shuffle=True)
        val_loader = self._build_loader(val_candidates, y_val, shuffle=False)

        net = _build_network(
            text_model_name=self._text_model_name,
            vocab_sizes=preprocessor.vocab_sizes,
            ft_d_token=self._ft_d_token,
            ft_n_heads=self._ft_n_heads,
            ft_n_layers=self._ft_n_layers,
            ft_ff_mult=self._ft_ff_mult,
            d_fusion=self._d_fusion,
            dropout=self._dropout,
            freeze_layers=self._freeze_layers,
            pretrained_text=True,
            text_modality_dropout=self._text_modality_dropout,
            use_aux_tab_head=self._aux_tab_loss_weight > 0.0,
        ).to(device)
        self._net = net

        counts = [y_train.count(cls_idx) for cls_idx in range(N_CLASSES)]
        total = len(y_train)
        weights = [total / (N_CLASSES * max(c, 1)) for c in counts]
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device),
            label_smoothing=self._label_smoothing,
        )

        optimizer = torch.optim.AdamW(self._optimizer_groups(net), eps=1e-6)
        total_steps = max(len(train_loader) * self._epochs, 1)
        warmup_steps = int(total_steps * self._warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        use_scaler = device.startswith("cuda") and self._amp == "fp16"
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_score = -1.0
        best_epoch = 0
        best_gate = 0.0
        best_state: dict[str, Any] | None = None
        epochs_without_improve = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, self._epochs + 1):
            net.train()
            loss_sum = 0.0
            n_batches = 0
            for batch_idx, batch in enumerate(train_loader, start=1):
                input_ids, attention_mask, x_num, x_cat, y = (t.to(device) for t in batch)
                optimizer.zero_grad(set_to_none=True)
                with self._amp_context(device):
                    if self._aux_tab_loss_weight > 0.0:
                        logits, _, tab_logits = net(
                            input_ids, attention_mask, x_num, x_cat, return_tab_logits=True
                        )
                        loss = criterion(logits.float(), y) + self._aux_tab_loss_weight * criterion(
                            tab_logits.float(), y
                        )
                    else:
                        logits, _ = net(input_ids, attention_mask, x_num, x_cat)
                        loss = criterion(logits.float(), y)
                if not torch.isfinite(loss):
                    text_dtype = next(net.text_encoder.parameters()).dtype
                    logits_finite = bool(torch.isfinite(logits).all().item())
                    raise RuntimeError(
                        f"Non-finite training loss at epoch {epoch}, batch {batch_idx} "
                        f"(amp={self._amp}, text_dtype={text_dtype}, logits_finite={logits_finite})."
                    )
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), self._max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), self._max_grad_norm)
                    optimizer.step()
                scheduler.step()
                loss_sum += float(loss.detach().cpu().item())
                n_batches += 1

            val_probs, val_gate = self._predict_loader(val_loader, device)
            val_preds = [max(range(N_CLASSES), key=lambda i: (row[i], -i)) for row in val_probs]
            val_score = macro_f1(y_val, val_preds)
            train_loss = loss_sum / max(n_batches, 1)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "val_macro_f1": round(val_score, 4),
                    "val_mean_text_gate": round(val_gate, 4),
                }
            )
            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                best_gate = val_gate
                best_state = {k: copy.deepcopy(v.detach().cpu()) for k, v in net.state_dict().items()}
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= self._patience:
                    break

        assert best_state is not None
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        net.eval()
        return FitReport(
            val_macro_f1=best_score,
            details={
                "text_model_name": self._text_model_name,
                "max_length": self._max_length,
                "best_epoch": best_epoch,
                "epochs_ran": len(history),
                "val_mean_text_gate": round(best_gate, 4),
                "freeze_layers": self._freeze_layers,
                "label_smoothing": self._label_smoothing,
                "aux_tab_loss_weight": self._aux_tab_loss_weight,
                "text_modality_dropout": self._text_modality_dropout,
                "amp": self._amp,
                "device": device,
                "history": history,
            },
        )

    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]:
        """Predict calibrated class probability distributions for candidates."""
        if self._net is None or self._preprocessor is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' is not fitted or loaded")
        if not candidates:
            return []
        device = self._resolve_device()
        loader = self._build_loader(candidates, labels=None, shuffle=False)
        probabilities, _ = self._predict_loader(loader, device)
        return [
            Prediction.from_scores(candidate.candidate_id, row)
            for candidate, row in zip(candidates, probabilities)
        ]

    def save(self, store: ModelArtifactStore) -> None:
        """Persist trained PyTorch weights, tabular preprocessor, and model metadata."""
        import torch

        if self._net is None or self._preprocessor is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' has nothing to save; call fit first")
        directory = store.directory_for(self.name)
        torch.save(self._net.state_dict(), directory / _MODEL_ARTIFACT)
        metadata = {
            "text_model_name": self._text_model_name,
            "max_length": self._max_length,
            "batch_size": self._batch_size,
            "ft_d_token": self._ft_d_token,
            "ft_n_heads": self._ft_n_heads,
            "ft_n_layers": self._ft_n_layers,
            "ft_ff_mult": self._ft_ff_mult,
            "d_fusion": self._d_fusion,
            "dropout": self._dropout,
            "freeze_layers": self._freeze_layers,
            "label_smoothing": self._label_smoothing,
            "aux_tab_loss_weight": self._aux_tab_loss_weight,
            "text_modality_dropout": self._text_modality_dropout,
            "amp": self._amp,
            "seed": self._seed,
            "device": self._device_preference,
            "preprocessor": self._preprocessor.to_dict(),
        }
        (directory / _META_ARTIFACT).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def load(self, store: ModelArtifactStore) -> None:
        """Restore trained weights, tabular preprocessor, and metadata from artifact storage."""
        import torch

        directory = store.directory_for(self.name)
        model_path = directory / _MODEL_ARTIFACT
        meta_path = directory / _META_ARTIFACT
        if not model_path.exists() or not meta_path.exists():
            raise ModelArtifactMissingError(
                f"No saved artifacts for '{self.name}' at {directory}. Run `bc train {self.name}` first."
            )
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self._text_model_name = str(metadata["text_model_name"])
        self._max_length = int(metadata["max_length"])
        self._batch_size = int(metadata["batch_size"])
        self._ft_d_token = int(metadata["ft_d_token"])
        self._ft_n_heads = int(metadata["ft_n_heads"])
        self._ft_n_layers = int(metadata["ft_n_layers"])
        self._ft_ff_mult = int(metadata["ft_ff_mult"])
        self._d_fusion = int(metadata["d_fusion"])
        self._dropout = float(metadata["dropout"])
        self._freeze_layers = int(metadata.get("freeze_layers", 0))
        self._label_smoothing = float(metadata.get("label_smoothing", 0.0))
        self._aux_tab_loss_weight = float(metadata.get("aux_tab_loss_weight", 0.0))
        self._text_modality_dropout = float(metadata.get("text_modality_dropout", 0.0))
        self._amp = str(metadata.get("amp", "off"))
        self._seed = int(metadata.get("seed", 42))
        self._device_preference = str(metadata.get("device", "auto"))
        self._resolved_device_cache = None
        self._tokenizer = None
        self._preprocessor = _TabularPreprocessor.from_dict(metadata["preprocessor"])

        device = self._resolve_device()
        net = _build_network(
            text_model_name=self._text_model_name,
            vocab_sizes=self._preprocessor.vocab_sizes,
            ft_d_token=self._ft_d_token,
            ft_n_heads=self._ft_n_heads,
            ft_n_layers=self._ft_n_layers,
            ft_ff_mult=self._ft_ff_mult,
            d_fusion=self._d_fusion,
            dropout=self._dropout,
            freeze_layers=self._freeze_layers,
            pretrained_text=False,
            text_modality_dropout=self._text_modality_dropout,
            use_aux_tab_head=self._aux_tab_loss_weight > 0.0,
        )
        state = torch.load(model_path, map_location=device, weights_only=True)
        net.load_state_dict(state, strict=True)
        net.to(device)
        net.eval()
        self._net = net
