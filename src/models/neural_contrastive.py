"""Контрастивный трансформер-энкодер для совместной атрибуции авторства и датировки.

Поддерживает переключение бэкбонов по короткому имени или Hugging Face ID:
- `ruroberta`        -> `ai-forever/ruRoberta-large`
- `embeddinggemma-2` -> `google/embeddinggemma-2` (текстовая башня 270M, без vision/audio)
- `mmbert`           -> `jhu-clsp/mmBERT-base`
- `gemma-4`          -> `google/gemma-4-12B`

Реализует:
- Supervised Contrastive Loss (Khosla et al., 2020) в духе LUAR (Rivera-Soto et al., 2021).
- Автоматический подбор LoRA target_modules (RoBERTa, ModernBERT/mmBERT, Gemma/EmbeddingGemma2).
- Multi-Task голову: классификация автора (Cross-Entropy) + регрессия года написания (HuberLoss).
- Интерактивный tqdm прогресс-бар по эпохам и батчам с живым выводом loss, ce, supcon и ETA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


BACKBONE_PRESETS: Dict[str, str] = {
    "ruroberta": "ai-forever/ruRoberta-large",
    "embeddinggemma-2": "google/embeddinggemma-2",
    "embeddinggemma": "google/embeddinggemma-2",
    "mmbert": "jhu-clsp/mmBERT-base",
    "gemma-4": "google/gemma-4-12B"
}


def resolve_backbone(name_or_id: str) -> str:
    """Преобразует короткий псевдоним (например, 'embeddinggemma-2', 'mmBERT') в Hugging Face repo ID."""
    key = name_or_id.strip().lower()
    return BACKBONE_PRESETS.get(key, name_or_id.strip())


@dataclass
class NeuralConfig:
    backbone: str = "ai-forever/ruRoberta-large"
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    max_length: int = 384
    batch_size: int = 16
    learning_rate: float = 2e-4
    epochs: int = 8
    supcon_temperature: float = 0.07
    lambda_supcon: float = 0.5
    lambda_dating: float = 0.25
    seed: int = 42


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        return torch, nn, F
    except ImportError as exc:
        raise ImportError(
            "Для запуска нейросетевого энкодера установите torch, transformers и peft: "
            "pip install -r requirements.txt"
        ) from exc


def _infer_lora_targets(backbone) -> List[str]:
    """Автоматически определяет имена attention-проекций для LoRA под любую архитектуру."""
    module_names = {name.split(".")[-1] for name, _ in backbone.named_modules()}
    if {"q_proj", "k_proj", "v_proj"}.issubset(module_names):
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if "Wqkv" in module_names:
        return ["Wqkv", "Wo"]
    return ["query", "key", "value"]


def _get_hidden_size(config) -> int:
    """Извлекает выходную размерность энкодера (для EmbeddingGemma2 это embedding_dim=768)."""
    if hasattr(config, "embedding_dim") and config.embedding_dim is not None:
        return int(config.embedding_dim)
    if hasattr(config, "hidden_size") and config.hidden_size is not None:
        return int(config.hidden_size)
    if hasattr(config, "text_config") and hasattr(config.text_config, "hidden_size"):
        return int(config.text_config.hidden_size)
    raise ValueError(f"Не удалось определить hidden_size для конфига {type(config).__name__}")


class SupervisedContrastiveLoss:
    """Supervised Contrastive Loss (SupCon) для сближения фрагментов одного автора."""

    def __init__(self, temperature: float = 0.07) -> None:
        self.temperature = temperature

    def __call__(self, features, labels):
        torch, _, F = _require_torch()
        feats = F.normalize(features.float(), p=2, dim=1)
        sim = torch.matmul(feats, feats.T) / self.temperature

        logits_max, _ = torch.max(sim, dim=1, keepdim=True)
        logits = sim - logits_max.detach()

        batch_size = labels.shape[0]
        device = labels.device
        self_mask = torch.eye(batch_size, dtype=torch.bool, device=device)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~self_mask)

        exp_logits = torch.exp(logits) * (~self_mask).float()
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_counts[valid].float()
        return -mean_log_prob_pos.mean()


class MultiTaskStylometryEncoder:
    """Обёртка над PyTorch/Transformers энкодером с fit/predict_proba/predict_year."""

    def __init__(self, config: NeuralConfig, n_classes: int) -> None:
        self.config = config
        self.backbone_id_ = resolve_backbone(config.backbone)
        self.n_classes = n_classes
        self.year_mean_: float = 1900.0
        self.year_std_: float = 30.0
        self.model_ = None
        self.tokenizer_ = None

    def _build_model(self):
        torch, nn, _ = _require_torch()
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        model_id = self.backbone_id_
        is_gemma4_family = ("embeddinggemma-2" in model_id.lower()) or ("gemma-4" in model_id.lower())
        is_causal_gemma4 = ("gemma-4" in model_id.lower()) and ("embeddinggemma" not in model_id.lower())

        self.tokenizer_ = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer_.pad_token is None and self.tokenizer_.eos_token is not None:
            self.tokenizer_.pad_token = self.tokenizer_.eos_token
        if is_causal_gemma4:
            self.tokenizer_.padding_side = "right"

        if is_gemma4_family:
            hf_cfg = AutoConfig.from_pretrained(model_id)
            if hasattr(hf_cfg, "vision_config"):
                hf_cfg.vision_config = None
            if hasattr(hf_cfg, "audio_config"):
                hf_cfg.audio_config = None
            if hasattr(hf_cfg, "text_config") and hasattr(hf_cfg.text_config, "use_cache"):
                hf_cfg.text_config.use_cache = False
            if hasattr(hf_cfg, "use_cache"):
                hf_cfg.use_cache = False
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
            backbone = AutoModel.from_pretrained(model_id, config=hf_cfg, torch_dtype=dtype)
        else:
            backbone = AutoModel.from_pretrained(model_id)

        if is_causal_gemma4 and hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable()

        if self.config.use_lora:
            from peft import LoraConfig, get_peft_model

            targets = _infer_lora_targets(backbone)
            lora_cfg = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=targets,
                bias="none",
                use_dora=True,
            )
            backbone = get_peft_model(backbone, lora_cfg)

        backbone.eval()
        with torch.no_grad():
            dev = next(backbone.parameters()).device
            dummy_ids = torch.ones((1, 2), dtype=torch.long, device=dev)
            dummy_mask = torch.ones((1, 2), dtype=torch.long, device=dev)
            hidden_size = int(
                backbone(input_ids=dummy_ids, attention_mask=dummy_mask).last_hidden_state.shape[-1]
            )
        backbone.train()

        class _Net(nn.Module):
            def __init__(self, enc, hidden_dim: int, n_cls: int, causal: bool) -> None:
                super().__init__()
                self.enc = enc
                self.causal = causal
                self.proj = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 256),
                )
                self.author_head = nn.Linear(hidden_dim, n_cls)
                self.dating_head = nn.Linear(hidden_dim, 1)

            def forward(self, input_ids, attention_mask):
                out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
                hs = out.last_hidden_state.float()
                if self.causal:
                    # Последний не-pad токен видит весь текст стихотворения целиком
                    last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1
                    pooled = hs[torch.arange(hs.size(0), device=hs.device), last_idx]
                else:
                    mask = attention_mask.unsqueeze(-1).float()
                    pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                emb = self.proj(pooled)
                logits = self.author_head(pooled)
                year_pred = self.dating_head(pooled).squeeze(-1)
                return logits, emb, year_pred

        return _Net(backbone, hidden_size, self.n_classes, causal=is_causal_gemma4)

    def fit(
        self,
        texts: Sequence[str],
        y_author: np.ndarray,
        y_year: Optional[np.ndarray] = None,
    ) -> "MultiTaskStylometryEncoder":
        torch, nn, _ = _require_torch()
        from torch.utils.data import DataLoader, Dataset
        from tqdm.auto import tqdm

        torch.manual_seed(self.config.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            
        self.model_ = self._build_model().to(device)
        print(f"  [Neural] Backbone: {self.backbone_id_} | Device: {device}", flush=True)

        has_years = y_year is not None and not np.all(np.isnan(y_year))
        if has_years:
            valid_years = y_year[~np.isnan(y_year)]
            self.year_mean_ = float(valid_years.mean())
            self.year_std_ = float(max(valid_years.std(), 1.0))

        class _TextDS(Dataset):
            def __init__(self, xs, ya, yy):
                self.xs = list(xs)
                self.ya = ya
                self.yy = yy

            def __len__(self):
                return len(self.xs)

            def __getitem__(self, idx):
                yr = float(self.yy[idx]) if (self.yy is not None and not np.isnan(self.yy[idx])) else float("nan")
                return self.xs[idx], int(self.ya[idx]), yr

        ds = _TextDS(texts, y_author, y_year)

        def _collate(batch):
            b_texts, b_auth, b_yr = zip(*batch)
            enc = self.tokenizer_(
                list(b_texts),
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            return enc, torch.tensor(b_auth, dtype=torch.long), torch.tensor(b_yr, dtype=torch.float32)

        loader = DataLoader(ds, batch_size=self.config.batch_size, shuffle=True, collate_fn=_collate, pin_memory=(device.type=="cuda"))
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.config.learning_rate, weight_decay=0.01)
        ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        supcon_fn = SupervisedContrastiveLoss(temperature=self.config.supcon_temperature)
        huber_fn = nn.HuberLoss(delta=1.0)

        self.model_.train()
        for epoch in range(1, self.config.epochs + 1):
            pbar = tqdm(
                loader,
                desc=f"Neural Epoch {epoch}/{self.config.epochs}",
                leave=True,
                dynamic_ncols=True,
            )
            running_loss, running_ce, running_sc = 0.0, 0.0, 0.0
            for step, (enc, b_auth, b_yr) in enumerate(pbar, start=1):
                enc = {k: v.to(device) for k, v in enc.items()}
                b_auth = b_auth.to(device)
                b_yr = b_yr.to(device)

                optimizer.zero_grad()
                logits, emb, year_pred = self.model_(enc["input_ids"], enc["attention_mask"])
                ce_val = ce_loss_fn(logits, b_auth)
                sc_val = supcon_fn(emb, b_auth)
                loss = ce_val + self.config.lambda_supcon * sc_val

                if has_years:
                    valid_mask = ~torch.isnan(b_yr)
                    if valid_mask.any():
                        target_norm = (b_yr[valid_mask] - self.year_mean_) / self.year_std_
                        loss = loss + self.config.lambda_dating * huber_fn(year_pred[valid_mask], target_norm)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()

                running_loss += float(loss.item())
                running_ce += float(ce_val.item())
                running_sc += float(sc_val.item())
                pbar.set_postfix(
                    loss=f"{running_loss / step:.4f}",
                    ce=f"{running_ce / step:.4f}",
                    supcon=f"{running_sc / step:.4f}",
                )
        return self

    def predict_proba_and_years(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        torch, _, F = _require_torch()
        device = next(self.model_.parameters()).device
        self.model_.eval()

        probs_list: List[np.ndarray] = []
        years_list: List[np.ndarray] = []
        bs = self.config.batch_size * 2
        with torch.no_grad():
            for start in range(0, len(texts), bs):
                batch_texts = list(texts[start : start + bs])
                enc = self.tokenizer_(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                logits, _, year_norm = self.model_(enc["input_ids"], enc["attention_mask"])
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                years = year_norm.cpu().numpy() * self.year_std_ + self.year_mean_
                probs_list.append(probs)
                years_list.append(years)

        return np.vstack(probs_list), np.concatenate(years_list)
