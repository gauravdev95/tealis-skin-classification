"""Build torchvision transforms from the dataset config.

- build_train_transform: augmentations used only while training
- build_eval_transform:  plain resize + normalize for val/test

The augmentations are kept mild on purpose (medical images).
"""

from torchvision import transforms


def build_eval_transform(cfg):
    """Resize to image_size, then to tensor, then normalize."""
    pp = cfg["preprocessing"]
    size = tuple(int(x) for x in pp["image_size"])
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=pp["mean"], std=pp["std"]),
    ])


def build_train_transform(cfg):
    """Random augmentations, followed by the same resize + normalize."""
    aug = cfg.get("augmentation", {})
    t = []

    if aug.get("enabled", True):
        hf = aug.get("horizontal_flip", {})
        if hf.get("enabled"):
            t.append(transforms.RandomHorizontalFlip(p=hf.get("p", 0.5)))

        vf = aug.get("vertical_flip", {})
        if vf.get("enabled"):
            t.append(transforms.RandomVerticalFlip(p=vf.get("p", 0.5)))

        rot = aug.get("random_rotation", {})
        if rot.get("enabled"):
            t.append(transforms.RandomRotation(degrees=rot.get("degrees", 15)))

        crop = aug.get("random_crop", {})
        if crop.get("enabled"):
            size = tuple(int(x) for x in cfg["preprocessing"]["image_size"])
            t.append(transforms.RandomResizedCrop(
                size=size,
                scale=tuple(crop.get("scale", [0.9, 1.0])),
                ratio=tuple(crop.get("ratio", [0.9, 1.1])),
            ))

        cj = aug.get("color_jitter", {})
        if cj.get("enabled"):
            t.append(transforms.ColorJitter(
                brightness=cj.get("brightness", 0.15),
                contrast=cj.get("contrast", 0.15),
                saturation=cj.get("saturation", 0.1),
                hue=cj.get("hue", 0.02),
            ))

    # Resize is added first unless a random crop already resized the image.
    pp = cfg["preprocessing"]
    size = tuple(int(x) for x in pp["image_size"])
    if not any(isinstance(x, transforms.RandomResizedCrop) for x in t):
        t.append(transforms.Resize(
            size, interpolation=transforms.InterpolationMode.BILINEAR))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean=pp["mean"], std=pp["std"]))
    return transforms.Compose(t)
