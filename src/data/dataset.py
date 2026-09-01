"""PyTorch Dataset for the split CSVs written by data preparation.

Each split CSV has the columns:
    image_id, image_path, lesion_id, dx, dx_type, age, sex, localization, age_imputed

The dataset returns (image_tensor, label_index, image_id). Class labels follow
the order of dataset.class_names in the config.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config import PROJECT_ROOT


class HAM10000Dataset(Dataset):
    def __init__(self, csv_path, class_names, transform=None,
                 image_col="image_path", label_col="dx"):
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.image_col = image_col
        self.label_col = label_col

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        # Normalise Windows-style backslashes in the paths.
        self.df[self.image_col] = (
            self.df[self.image_col].astype(str).str.replace("\\", "/", regex=False)
        )

        self.class_names = list(class_names)
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

    def __len__(self):
        return len(self.df)

    def _load_image(self, row):
        img_path = Path(row[self.image_col])
        if not img_path.is_absolute():
            # Split CSVs keep paths relative to the project root.
            img_path = PROJECT_ROOT / img_path
        return Image.open(img_path).convert("RGB")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self._load_image(row)

        label_str = str(row[self.label_col]).strip()
        if label_str not in self.class_to_idx:
            raise ValueError(
                f"Unknown label '{label_str}' for {row[self.image_col]}. "
                f"Known classes: {self.class_names}"
            )
        label = self.class_to_idx[label_str]

        if self.transform is not None:
            image = self.transform(image)

        return image, label, str(row["image_id"])


def class_weights_from_json(weights_path):
    """Load class weights saved by the prep step as a torch tensor."""
    import json

    with open(weights_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Tolerate either {"class_weights": {...}} or the dict directly.
    weights = data.get("class_weights", data)
    values = [weights[k] for k in weights if isinstance(weights[k], (int, float))]
    return torch.tensor(values, dtype=torch.float32)
