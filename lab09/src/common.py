
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms


# ============================================================
# MODEL CONFIGURATION
# ============================================================

FINAL_MODEL = "cnn"

DATA_DIR = Path("data")


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# CNN MODEL
# Fashion-MNIST: 1 channel, 28 x 28 images, 10 classes
# ============================================================

class FashionCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# CREATE MODEL
# ============================================================

def new_model(model_name=FINAL_MODEL):

    if model_name.lower() in ("cnn", "fashioncnn"):
        return FashionCNN()

    raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# LOAD TRAINED MODEL CHECKPOINT
# ============================================================

def load_variant(model_name=FINAL_MODEL):

    model = new_model(model_name)

    checkpoint_paths = [
        Path("checkpoints") / f"{model_name}.pth",
        Path("models") / f"{model_name}.pth",
        Path("results_lab7") / f"{model_name}.pth",
        Path("results_lab8") / f"{model_name}.pth",
        Path("best_cnn.pth"),
        Path("best_model.pth"),
        Path("cnn.pth"),
        Path("model.pth")
    ]

    for path in checkpoint_paths:

        if path.exists():

            checkpoint = torch.load(
                path,
                map_location="cpu"
            )

            if isinstance(checkpoint, nn.Module):
                model = checkpoint

            else:
                if isinstance(checkpoint, dict):
                    state_dict = checkpoint.get(
                        "model_state_dict",
                        checkpoint.get("state_dict", checkpoint)
                    )
                else:
                    raise ValueError(
                        f"Unsupported checkpoint format: {path}"
                    )

                model.load_state_dict(state_dict)

            model.eval()
            print(f"Loaded trained model from: {path}")
            return model

    raise SystemExit(
        "No trained CNN checkpoint found. "
        "The benchmark will need a trained model checkpoint."
    )


# ============================================================
# COUNT MODEL PARAMETERS
# ============================================================

def count_params(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ============================================================
# LOAD FASHION-MNIST DATASET
# ============================================================

def load_fashion(train=True):

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=train,
        download=True,
        transform=transform
    )

    images = dataset.data.float().unsqueeze(1) / 255.0

    images = (images - 0.2860) / 0.3530

    labels = dataset.targets.long()

    return images, labels


# ============================================================
# EXPORT MODEL TO ONNX
# ============================================================

def export_onnx(model, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.cpu()
    model.eval()

    dummy_input = torch.randn(1, 1, 28, 28)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        opset_version=17
    )

    return output_path
