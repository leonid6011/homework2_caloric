import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def ingredient_id(value):
    match = re.fullmatch(r"(?:ingr_)?(\d+)", str(value).strip())
    if not match:
        raise ValueError(f"Некорректный ID ингредиента: {value!r}")
    return int(match.group(1))


def read_dishes(data_dir):
    root = Path(data_dir)
    dishes = pd.read_csv(root / "dish.csv", dtype={"dish_id": str, "ingredients": str})
    ingredients = pd.read_csv(root / "ingredients.csv", dtype={"id": str})
    ingredients["id"] = ingredients["id"].map(ingredient_id)
    if ingredients["id"].duplicated().any() or dishes["dish_id"].duplicated().any():
        raise ValueError("ID ингредиентов и блюд должны быть уникальными.")
    if dishes["dish_id"].isna().any() or ingredients["ingr"].isna().any():
        raise ValueError("В таблицах есть пропуски в ID блюда или названии ингредиента.")
    names = ingredients.set_index("id")["ingr"].astype(str).str.strip().to_dict()
    unknown = Counter()

    def decode(value):
        keys = [ingredient_id(part) for part in value.split(";") if part.strip()]
        unknown.update(key for key in keys if key not in names)
        return [names.get(key, "unknown ingredient") for key in keys]

    dishes["ingredient_names"] = dishes["ingredients"].fillna("").map(decode)
    dishes["ingredient_text"] = dishes["ingredient_names"].map(
        lambda values: ", ".join(values) or "ingredients not listed"
    )
    dishes["split"] = dishes["split"].astype(str).str.strip().str.lower()
    if set(dishes["split"]) != {"train", "test"}:
        raise ValueError("Ожидаются два официальных сплита: train и test.")
    dishes["total_calories"] = pd.to_numeric(dishes["total_calories"], errors="raise")
    if not np.isfinite(dishes["total_calories"]).all() or (dishes["total_calories"] < 0).any():
        raise ValueError("Калорийность должна быть конечной и неотрицательной.")
    # Масса нужна для анализа, но не подаётся в модель.
    dishes["total_mass"] = pd.to_numeric(dishes["total_mass"], errors="coerce")
    dishes.loc[(~np.isfinite(dishes["total_mass"])) | (dishes["total_mass"] <= 0),
               "total_mass"] = np.nan

    dishes["image_path"] = [root / "images" / dish_id / "rgb.png" for dish_id in dishes["dish_id"]]
    missing = [str(path) for path in dishes["image_path"] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Не найдено {len(missing)} фото. Пример: {missing[0]}")
    if unknown:
        print(f"Не сопоставлено упоминаний ингредиентов: {sum(unknown.values())}. "
              f"Частые ID: {unknown.most_common(5)}")
    return dishes


def split_dishes(dishes, val_fraction, seed):
    pool = dishes[dishes["split"] == "train"].sort_values("dish_id")
    if len(pool) < 2 or not 0 < val_fraction < 1:
        raise ValueError("Для выделения validation нужен train из двух или более блюд.")
    count = min(len(pool) - 1, max(1, round(len(pool) * val_fraction)))
    validation = pool.sample(n=count, random_state=seed)
    return {
        "train": pool.drop(validation.index).reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": dishes[dishes["split"] == "test"].reset_index(drop=True),
    }


class DishDataset(Dataset):
    def __init__(self, rows, size, training=False):
        self.rows = rows.reset_index(drop=True)
        operations = [transforms.Resize((size, size), antialias=True)]
        if training:
            operations += [transforms.RandomHorizontalFlip(),
                           transforms.ColorJitter(brightness=0.12, contrast=0.12)]
        operations += [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
        self.transform = transforms.Compose(operations)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(row.image_path) as image:
            photo = self.transform(image.convert("RGB"))
        return photo, row.ingredient_text, float(row.total_calories), row.dish_id


class DishCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, examples):
        photos, texts, calories, dish_ids = zip(*examples)
        tokens = self.tokenizer(list(texts), truncation=True, padding=True,
                                max_length=self.max_length, return_tensors="pt")
        return torch.stack(photos), dict(tokens), torch.tensor(calories, dtype=torch.float32), dish_ids


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(rows, cfg, tokenizer, device, training=False):
    return DataLoader(
        DishDataset(rows, cfg["image_size"], training),
        batch_size=cfg["batch_size"], shuffle=training,
        num_workers=cfg["workers"], pin_memory=device.type == "cuda",
        persistent_workers=cfg["workers"] > 0,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        worker_init_fn=seed_worker,
        collate_fn=DishCollator(tokenizer, cfg["max_length"]),
    )
