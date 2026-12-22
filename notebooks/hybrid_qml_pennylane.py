# %% [markdown]
# # Hybrid quantum–classical image and data classifier (PyTorch + PennyLane)
#
# This notebook trains a **hybrid model**: a classical network extracts
# features, and a **simulated quantum circuit** makes the final prediction.
#
# ```
# input ──► classical backbone ──► Linear(·, n_qubits) ──► quantum circuit ──► Linear(n_qubits, classes) ──► prediction
#           (ResNet18 / CNN / MLP)     (compress)          (angle embedding +       (read-out)
#                                                           entangling layers,
#                                                           ⟨Z⟩ per qubit)
# ```
#
# Choose one of three open datasets in the configuration cell:
#
# | `DATASET` | Task | Classical part |
# | --- | --- | --- |
# | `"coco128"` | Does the photo contain a person? (COCO128, 128 images) | pretrained ResNet18, frozen |
# | `"mnist"` | Tell two handwritten digits apart (default 3 vs 5) | small CNN |
# | `"breast_cancer"` | Malignant or benign tumour (30 measurements) | small MLP |
#
# Everything runs on the free Colab tier. Set **Runtime → Change runtime type
# → GPU** to speed up the classical part; the quantum circuit is simulated on
# the CPU.

# %%
# Install PennyLane (Colab already has PyTorch, torchvision, scikit-learn and matplotlib).
import importlib.metadata
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("pennylane") is None:
    _numpy_before = importlib.metadata.version("numpy")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pennylane"])
    if "numpy" in sys.modules and importlib.metadata.version("numpy") != _numpy_before:
        print("NumPy was upgraded during installation: use Runtime → Restart session, then run all cells again.")

# %%
import copy
import os
import random
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from PIL import Image
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, models, transforms

print("torch", torch.__version__, "| pennylane", qml.version())

# %% [markdown]
# ## 1. Configuration
#
# Change the values here and re-run the notebook from top to bottom.

# %%
@dataclass
class Config:
    dataset: str = "coco128"        # "coco128", "mnist" or "breast_cancer"
    n_qubits: int = 4               # width of the quantum layer
    q_depth: int = 3                # number of entangling layers in the circuit
    quantum: bool = True            # False swaps the circuit for a classical layer (baseline)
    epochs: int = 15
    batch_size: int = 16
    lr: float = 0.01
    weight_decay: float = 1e-4
    val_fraction: float = 0.2
    seed: int = 42
    mnist_digits: tuple = (3, 5)    # the two digits to separate
    mnist_train_size: int = 1000    # subsample MNIST to keep the circuit simulation quick
    mnist_test_size: int = 400
    data_dir: str = "./data"
    out_dir: str = "./runs"


cfg = Config()
# Quick overrides from environment variables, e.g. QML_DATASET=mnist QML_EPOCHS=5
cfg.dataset = os.environ.get("QML_DATASET", cfg.dataset)
cfg.epochs = int(os.environ.get("QML_EPOCHS", cfg.epochs))
cfg.quantum = os.environ.get("QML_QUANTUM", str(cfg.quantum)).lower() in ("1", "true", "yes")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(asdict(cfg), "| classical device:", DEVICE)


def set_seed(seed: int) -> None:
    """Make runs repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(cfg.seed)

# %% [markdown]
# ## 2. Data loading
#
# Each loader returns `train_loader, val_loader, class_names, kind`, where
# `kind` tells the model builder which classical backbone to use.

# %%
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def download_coco128(root: Path) -> Path:
    """Download and unpack COCO128 (128 COCO images with YOLO-format labels)."""
    target = root / "coco128"
    if not target.exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "coco128.zip"
        print("downloading COCO128 ...")
        urllib.request.urlretrieve(COCO128_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
    return target


class Coco128Person(Dataset):
    """COCO128 as a binary task: label 1 if any object of class 0 (person) is in the image."""

    def __init__(self, root: Path, transform=None):
        image_dir = root / "images" / "train2017"
        label_dir = root / "labels" / "train2017"
        self.items = []
        for img in sorted(image_dir.glob("*.jpg")):
            label_file = label_dir / (img.stem + ".txt")
            has_person = False
            if label_file.exists():
                has_person = any(line.split()[0] == "0" for line in label_file.read_text().splitlines() if line.strip())
            self.items.append((img, int(has_person)))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    @property
    def labels(self):
        return [label for _, label in self.items]


def load_coco128(cfg: Config):
    root = download_coco128(Path(cfg.data_dir))
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    base = Coco128Person(root)
    idx = np.arange(len(base))
    train_idx, val_idx = train_test_split(idx, test_size=cfg.val_fraction, random_state=cfg.seed,
                                          stratify=base.labels)
    train_set = Subset(Coco128Person(root, train_tf), train_idx)
    val_set = Subset(Coco128Person(root, eval_tf), val_idx)
    return train_set, val_set, ["no person", "person"], "resnet"


def load_mnist(cfg: Config):
    a, b = cfg.mnist_digits
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    def pick(train: bool, size: int):
        ds = datasets.MNIST(cfg.data_dir, train=train, download=True, transform=tf)
        keep = torch.where((ds.targets == a) | (ds.targets == b))[0].numpy()
        rng = np.random.default_rng(cfg.seed)
        keep = rng.choice(keep, size=min(size, len(keep)), replace=False)
        ds.targets = (ds.targets == b).long()       # relabel: digit a -> 0, digit b -> 1
        return Subset(ds, keep)

    return pick(True, cfg.mnist_train_size), pick(False, cfg.mnist_test_size), [str(a), str(b)], "cnn"


def load_breast_cancer_data(cfg: Config):
    data = load_breast_cancer()
    X_train, X_val, y_train, y_val = train_test_split(data.data, data.target, test_size=cfg.val_fraction,
                                                      random_state=cfg.seed, stratify=data.target)
    scaler = StandardScaler().fit(X_train)             # fit on training data only
    to_ds = lambda X, y: TensorDataset(torch.tensor(scaler.transform(X), dtype=torch.float32),  # noqa: E731
                                       torch.tensor(y, dtype=torch.long))
    return to_ds(X_train, y_train), to_ds(X_val, y_val), list(data.target_names), "mlp"


def get_dataloaders(cfg: Config):
    loaders = {"coco128": load_coco128, "mnist": load_mnist, "breast_cancer": load_breast_cancer_data}
    if cfg.dataset not in loaders:
        raise ValueError(f"unknown dataset {cfg.dataset!r}; choose from {list(loaders)}")
    train_set, val_set, class_names, kind = loaders[cfg.dataset](cfg)
    class_names = [str(c) for c in class_names]
    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, generator=g, num_workers=2,
                              drop_last=len(train_set) % cfg.batch_size == 1)  # BatchNorm needs 2+ samples
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, num_workers=2)
    in_features = train_set[0][0].numel() if kind == "mlp" else None
    print(f"{cfg.dataset}: {len(train_set)} train / {len(val_set)} validation samples, classes = {class_names}")
    return train_loader, val_loader, class_names, kind, in_features


train_loader, val_loader, class_names, kind, in_features = get_dataloaders(cfg)

# %%
# Look at a few training samples.
def show_batch(loader, class_names, kind, n=8):
    if kind == "mlp":
        print("tabular data: first rows\n", next(iter(loader))[0][:3])
        return
    images, labels = next(iter(loader))
    fig, axes = plt.subplots(1, min(n, len(images)), figsize=(2 * min(n, len(images)), 2.4))
    for ax, img, lab in zip(axes, images, labels):
        img = img.permute(1, 2, 0).numpy()
        if img.shape[2] == 3:
            img = np.clip(img * IMAGENET_STD + IMAGENET_MEAN, 0, 1)
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(class_names[lab])
        ax.axis("off")
    plt.tight_layout()
    plt.show()


show_batch(train_loader, class_names, kind)

# %% [markdown]
# ## 3. The quantum layer
#
# The circuit encodes each of the `n_qubits` input features as a rotation
# angle, applies `q_depth` layers of trainable rotations and CNOT
# entanglers, and returns the expectation value ⟨Z⟩ of every qubit, a number
# between −1 and 1. `qml.qnn.TorchLayer` turns the circuit into an ordinary
# `torch.nn.Module`, so PyTorch computes its gradients by backpropagation
# through the simulator.

# %%
def make_quantum_layer(n_qubits: int, depth: int) -> nn.Module:
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    weight_shapes = {"weights": qml.StronglyEntanglingLayers.shape(n_layers=depth, n_wires=n_qubits)}
    return qml.qnn.TorchLayer(circuit, weight_shapes), circuit


_qlayer, _circuit = make_quantum_layer(cfg.n_qubits, cfg.q_depth)
print(qml.draw(_circuit, decimals=None)(torch.zeros(cfg.n_qubits), torch.zeros(
    qml.StronglyEntanglingLayers.shape(n_layers=cfg.q_depth, n_wires=cfg.n_qubits))))

# %% [markdown]
# ## 4. The hybrid model
#
# Classical backbone → compress to `n_qubits` features → normalise → squash to angles in
# [−π/2, π/2] → quantum circuit → linear read-out to class scores.

# %%
def load_pretrained_resnet18() -> nn.Module:
    """ResNet18 with ImageNet weights from torchvision, falling back to the same weights on Hugging Face."""
    try:
        return models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception as err:  # e.g. the torchvision download host is blocked
        print("torchvision weights unavailable (", type(err).__name__, "), trying Hugging Face ...")
        from safetensors.torch import load_file
        url = "https://huggingface.co/timm/resnet18.a1_in1k/resolve/main/model.safetensors"
        path = Path(cfg.data_dir) / "resnet18_a1_in1k.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        net = models.resnet18()
        net.load_state_dict(load_file(str(path)))
        return net


def make_backbone(kind: str, in_features: int | None):
    """Return (backbone, number of output features)."""
    if kind == "resnet":
        net = load_pretrained_resnet18()
        for p in net.parameters():            # freeze: 128 images are far too few to fine-tune
            p.requires_grad = False
        feats = net.fc.in_features
        net.fc = nn.Identity()
        return net, feats
    if kind == "cnn":
        net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
        )
        return net, 64
    if kind == "mlp":
        return nn.Sequential(nn.Linear(in_features, 32), nn.ReLU()), 32
    raise ValueError(kind)


class HybridModel(nn.Module):
    def __init__(self, kind, in_features, n_classes, n_qubits, depth, quantum=True):
        super().__init__()
        self.backbone, feats = make_backbone(kind, in_features)
        # BatchNorm keeps the features near zero so tanh does not saturate and gradients reach the backbone.
        self.compress = nn.Sequential(nn.Dropout(0.2), nn.Linear(feats, n_qubits), nn.BatchNorm1d(n_qubits))
        self.quantum = quantum
        if quantum:
            self.qlayer, _ = make_quantum_layer(n_qubits, depth)
        else:                                  # classical baseline of the same width
            self.qlayer = nn.Sequential(nn.Linear(n_qubits, n_qubits), nn.Tanh())
        self.head = nn.Linear(n_qubits, n_classes)

    def forward(self, x):
        z = self.backbone(x)
        angles = torch.tanh(self.compress(z)) * (np.pi / 2)
        if self.quantum:
            # The circuit is simulated on the CPU; move the batch there and back.
            q = self.qlayer(angles.cpu().float()).to(angles.device, angles.dtype)
        else:
            q = self.qlayer(angles)
        return self.head(q)


def build_model(cfg, kind, in_features, n_classes):
    model = HybridModel(kind, in_features, n_classes, cfg.n_qubits, cfg.q_depth, cfg.quantum).to(DEVICE)
    if cfg.quantum:
        model.qlayer.to("cpu")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    quantum_params = sum(p.numel() for p in model.qlayer.parameters()) if cfg.quantum else 0
    print(f"trainable parameters: {trainable} (quantum circuit: {quantum_params})")
    return model


model = build_model(cfg, kind, in_features, len(class_names))

# %% [markdown]
# ## 5. Loss, training and evaluation functions

# %%
def train_one_epoch(model, loader, loss_fn, optimizer):
    """One pass over the training data. Returns (mean loss, accuracy)."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        seen += len(y)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    """Loss and accuracy on held-out data, without updating the model."""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        seen += len(y)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader):
    """Predicted class, class probabilities and true label for every sample."""
    model.eval()
    preds, probs, targets = [], [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(DEVICE)), dim=1).cpu()
        probs.append(p)
        preds.append(p.argmax(1))
        targets.append(y)
    return torch.cat(preds).numpy(), torch.cat(probs).numpy(), torch.cat(targets).numpy()


def fit(model, train_loader, val_loader, cfg):
    """Train for cfg.epochs, keep the weights with the best validation accuracy."""
    loss_fn = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
        va_loss, va_acc = evaluate(model, val_loader, loss_fn)
        scheduler.step()
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        if va_acc > best_acc:
            best_acc, best_state = va_acc, copy.deepcopy(model.state_dict())
        print(f"epoch {epoch:2d}/{cfg.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.3f} | {time.time() - start:.1f}s")
    model.load_state_dict(best_state)
    print(f"best validation accuracy: {best_acc:.3f}")
    return history

# %% [markdown]
# ## 6. Train

# %%
history = fit(model, train_loader, val_loader, cfg)

# %% [markdown]
# ## 7. Results

# %%
def plot_history(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="validation")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy loss")
    ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="validation")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.set_ylim(0, 1.02)
    ax2.legend()
    plt.tight_layout()
    plt.show()


plot_history(history)

preds, probs, targets = predict(model, val_loader)
print(classification_report(targets, preds, target_names=class_names, digits=3, zero_division=0))
print("confusion matrix (rows = true, columns = predicted):")
print(confusion_matrix(targets, preds))

# %% [markdown]
# ## 8. Save the model and predict on new data

# %%
out = Path(cfg.out_dir)
out.mkdir(parents=True, exist_ok=True)
ckpt = out / f"hybrid_{cfg.dataset}_{'quantum' if cfg.quantum else 'classical'}.pt"
torch.save({"config": asdict(cfg), "classes": class_names, "state_dict": model.state_dict(), "history": history}, ckpt)
print("saved", ckpt)

# Reload into a fresh model and predict one validation sample.
restored = build_model(cfg, kind, in_features, len(class_names))
restored.load_state_dict(torch.load(ckpt, map_location=DEVICE)["state_dict"])
restored.eval()  # inference mode: fixed BatchNorm statistics, no dropout
x, y = val_loader.dataset[0]
with torch.no_grad():
    p = torch.softmax(restored(x.unsqueeze(0).to(DEVICE)), dim=1)[0].cpu()
print(f"true: {class_names[y]} | predicted: {class_names[int(p.argmax())]} | probabilities: "
      + ", ".join(f"{c}={v:.2f}" for c, v in zip(class_names, p.tolist())))

# %% [markdown]
# ## 9. Next steps
#
# * Compare with a classical head of the same size: set `quantum=False` in
#   `Config` and re-run. Report both numbers.
# * Try `n_qubits` = 2, 4, 6 and `q_depth` = 1–5 to see how circuit size affects accuracy.
# * Switch `DATASET` to `"mnist"` or `"breast_cancer"`.
# * For faster simulation install `pennylane-lightning` and change
#   `"default.qubit"` to `"lightning.qubit"` with `diff_method="adjoint"`.
# * Add shot noise with `qml.device("default.qubit", wires=n, shots=1000)` and
#   `diff_method="parameter-shift"` to mimic real quantum hardware.
