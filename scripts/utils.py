import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torch import nn
from torch.optim import AdamW
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .dataset import make_loader, read_dishes, split_dishes


class CalorieModel(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        self.image_encoder = timm.create_model(
            cfg["image_model"], pretrained=pretrained, num_classes=0
        )
        if pretrained:
            self.text_encoder = AutoModel.from_pretrained(cfg["text_model"])
        else:
            text_config = AutoConfig.from_pretrained(cfg["text_model"])
            self.text_encoder = AutoModel.from_config(text_config)

        hidden = cfg["hidden_dim"]
        self.image_projection = nn.Linear(self.image_encoder.num_features, hidden)
        self.text_projection = nn.Linear(self.text_encoder.config.hidden_size, hidden)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1)
        )

    def forward(self, photos, tokens):
        image = self.image_projection(self.image_encoder(photos))
        sequence = self.text_encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        # Не учитываем padding при усреднении эмбеддингов токенов.
        text = (sequence * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        text = self.text_projection(text)
        return self.head(torch.cat((image, text), dim=1)).squeeze(-1)


def load_config(config_path):
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    # Относительные пути считаются от каталога конфига.
    for key in ("data_dir", "checkpoint", "history"):
        cfg[key] = str(config_path.parent / cfg[key])
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, device, scale, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.L1Loss()
    results = []

    with torch.set_grad_enabled(training):
        for photos, tokens, target, ids in loader:
            photos = photos.to(device)
            tokens = {name: tensor.to(device) for name, tensor in tokens.items()}
            target_device = target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            # На GPU используем mixed precision, чтобы занимать меньше памяти.
            amp = torch.autocast(device_type="cuda", dtype=torch.float16) if scaler is not None else nullcontext()
            with amp:
                estimates = model(photos, tokens).float()
                loss = loss_fn(estimates, target_device / scale)

            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            # Возвращаем предсказания к исходной шкале (ккал).
            predicted = (estimates.detach() * scale).cpu().numpy()
            results.extend(zip(ids, target.numpy(), predicted))

    frame = pd.DataFrame(results, columns=["dish_id", "actual", "prediction"])
    frame["abs_error"] = (frame["prediction"] - frame["actual"]).abs()
    return float(frame["abs_error"].mean()), frame


def train(config_path):
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device()

    splits = split_dishes(
        read_dishes(cfg["data_dir"]), cfg["val_fraction"], cfg["seed"]
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg["text_model"])
    train_loader = make_loader(splits["train"], cfg, tokenizer, device, training=True)
    val_loader = make_loader(splits["validation"], cfg, tokenizer, device)

    # Масштаб цели определяем только по train.
    scale = max(1.0, float(splits["train"]["total_calories"].mean()))
    model = CalorieModel(cfg).to(device)
    optimizer = AdamW([
        {"params": model.image_encoder.parameters(), "lr": cfg["image_lr"]},
        {"params": model.text_encoder.parameters(), "lr": cfg["text_lr"]},
        {"params": model.image_projection.parameters(), "lr": cfg["head_lr"]},
        {"params": model.text_projection.parameters(), "lr": cfg["head_lr"]},
        {"params": model.head.parameters(), "lr": cfg["head_lr"]},
    ])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    checkpoint = Path(cfg["checkpoint"])
    history_path = Path(cfg["history"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Устройство: {device} | train: {len(splits['train'])} | validation: {len(splits['validation'])}",
          flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    median = splits["train"]["total_calories"].median()
    baseline_mae = (splits["validation"]["total_calories"] - median).abs().mean()
    print(f"MAE медианного бейзлайна на validation: {baseline_mae:.2f} ккал", flush=True)

    best_mae, best_epoch = float("inf"), 0
    history = []

    for epoch in range(1, cfg["epochs"] + 1):
        train_mae, _ = run_epoch(model, train_loader, device, scale, optimizer, scaler)
        val_mae, _ = run_epoch(model, val_loader, device, scale)
        if not np.isfinite(train_mae) or not np.isfinite(val_mae):
            raise RuntimeError(f"На эпохе {epoch} получено некорректное значение MAE.")

        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
        print(f"Эпоха {epoch:2d} | train MAE {train_mae:.2f} | validation MAE {val_mae:.2f}",
              flush=True)

        # Сохраняем лучшие веса, test для выбора модели не используется.
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            temporary_path = checkpoint.with_suffix(".tmp")
            torch.save({
                "weights": model.state_dict(),
                "scale": scale,
                "epoch": epoch,
                "val_mae": val_mae,
                "config": cfg,
            }, temporary_path)
            temporary_path.replace(checkpoint)

        # В Colab сохраняем историю после каждой эпохи на Google Drive.
        pd.DataFrame(history).to_csv(history_path, index=False)

        if epoch - best_epoch >= cfg["patience"]:
            print("Ранняя остановка: validation MAE больше не улучшается.")
            break
        schedule.step()

    print(f"Лучшее validation MAE: {best_mae:.2f} ккал | эпоха {best_epoch}")
    print(f"Веса: {checkpoint}")
    return pd.DataFrame(history)


def evaluate_test(config_path):
    cfg = load_config(config_path)
    saved = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=True)
    model_cfg = saved["config"]
    device = get_device()
    model = CalorieModel(model_cfg, pretrained=False)
    model.load_state_dict(saved["weights"])
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["text_model"])
    dishes = read_dishes(cfg["data_dir"])
    test = dishes[dishes["split"] == "test"].reset_index(drop=True)
    loader = make_loader(test, model_cfg, tokenizer, device)
    mae, predictions = run_epoch(model, loader, device, saved["scale"])
    if not np.isfinite(predictions["prediction"]).all():
        raise RuntimeError("В предсказаниях есть NaN или бесконечные значения.")
    return mae, predictions.merge(test, on="dish_id", validate="one_to_one")
