from pathlib import Path
from typing import Sized, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001
SAMPLE_COUNT = 12

CLASS_NAMES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "charts"


class SimpleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, len(CLASS_NAMES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data() -> tuple[DataLoader, DataLoader]:
    to_tensor = transforms.ToTensor()
    train_set = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=to_tensor)
    test_set = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=to_tensor)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


def dataset_size(loader: DataLoader) -> int:
    return len(cast(Sized, loader.dataset))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += int((outputs.argmax(dim=1) == labels).sum().item())
        total += len(labels)
    return total_loss / total, correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_predictions: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += loss_fn(outputs, labels).item() * len(labels)
            all_predictions.append(outputs.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    predictions = np.concatenate(all_predictions)
    true_labels = np.concatenate(all_labels)
    accuracy = float((predictions == true_labels).mean())
    return total_loss / len(true_labels), accuracy, predictions, true_labels


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def plot_history(history: dict[str, list[float]], path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(epochs, history["train_loss"], marker="o", label="Train")
    ax_loss.plot(epochs, history["test_loss"], marker="o", label="Test")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_acc.plot(epochs, history["train_acc"], marker="o", label="Train")
    ax_acc.plot(epochs, history["test_acc"], marker="o", label="Test")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    for ax in (ax_loss, ax_acc):
        ax.set_xticks(list(epochs))
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix on the test set")
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] > threshold else "black"
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center", color=color, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predictions(model: nn.Module, loader: DataLoader, device: torch.device, path: Path) -> None:
    images, labels = next(iter(loader))
    images, labels = images[:SAMPLE_COUNT], labels[:SAMPLE_COUNT]
    model.eval()
    with torch.no_grad():
        predictions = model(images.to(device)).argmax(dim=1).cpu()

    columns = 6
    rows = SAMPLE_COUNT // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.8, rows * 2.6))
    for ax, image, label, prediction in zip(axes.ravel(), images, labels, predictions):
        ax.imshow(image.squeeze().numpy(), cmap="gray")
        correct = int(label) == int(prediction)
        ax.set_title(
            f"{CLASS_NAMES[int(prediction)]}\n(true: {CLASS_NAMES[int(label)]})",
            fontsize=8,
            color="green" if correct else "red",
        )
        ax.axis("off")
    fig.suptitle("Predictions on the first test images (green = correct)")
    fig.tight_layout(h_pad=2.0)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(SEED)
    device = get_device()
    print(f"Device: {device}")

    train_loader, test_loader = load_data()
    print(f"Training images: {dataset_size(train_loader)}, test images: {dataset_size(test_loader)}")

    model = SimpleCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history: dict[str, list[float]] = {
        "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [],
    }
    predictions = np.array([], dtype=int)
    labels = np.array([], dtype=int)
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        test_loss, test_acc, predictions, labels = evaluate(model, test_loader, loss_fn, device)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        print(
            f"Epoch {epoch}/{EPOCHS}  "
            f"train loss {train_loss:.3f} acc {train_acc:.3f}  "
            f"test loss {test_loss:.3f} acc {test_acc:.3f}"
        )

    matrix = confusion_matrix(labels, predictions)
    per_class = matrix.diagonal() / matrix.sum(axis=1)
    print()
    print("Accuracy per class")
    for name, value in zip(CLASS_NAMES, per_class):
        print(f"  {name:<11} {value:.3f}")

    MODELS_DIR.mkdir(exist_ok=True)
    CHARTS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "fashion_cnn.pt")
    plot_history(history, CHARTS_DIR / "training_history.png")
    plot_confusion_matrix(matrix, CHARTS_DIR / "confusion_matrix.png")
    plot_predictions(model, test_loader, device, CHARTS_DIR / "predictions.png")
    print()
    print(f"Model saved to {MODELS_DIR / 'fashion_cnn.pt'}")
    print(f"Charts saved to {CHARTS_DIR}")


if __name__ == "__main__":
    main()