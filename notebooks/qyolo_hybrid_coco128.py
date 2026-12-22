# %% [markdown]
# # QYOLO: a hybrid classical–quantum object detector on COCO128
#
# **PyTorch + PennyLane + Qiskit, ready for Google Colab.**
#
# ```
# image ─► CSPDarknet ─► PAFPN neck ─► decoupled anchor-free head
#          backbone      P3 P4 P5      ├─ box branch → where the object is      (classical)
#                                      ├─ objectness → whether there is one     (classical)
#                                      └─ 6 angles ─► 6-qubit circuit ─► class  (quantum)
# ```
#
# The classical network finds **where** objects are; a parameterised quantum
# circuit decides **what** each object is: person, car, chair, cup, book or
# another object. Both parts train together by backpropagation, with PennyLane
# simulating the circuit inside PyTorch. Qiskit then runs the trained circuit on
# a noisy IBM device model and, if you give an API key, on a real IBM quantum
# computer.
#
# The backbone, neck, box and objectness branches start from the open-source
# **YOLOX** weights (Apache-2.0), pretrained on COCO train2017; the model code
# is written out in this notebook. Testing uses COCO **val2017** photos, which
# those weights never saw.
#
# | Step | Section |
# | --- | --- |
# | Settings (epochs, image size, quantum on/off) | 1 |
# | Load COCO128, split train/validation; download unseen COCO val2017 test photos | 2 |
# | Quantum classifier (PennyLane), backbone, neck and head | 3–4 |
# | Loss functions and label assignment | 5 |
# | Train for the chosen number of epochs; `best.pt` and `last.pt` saved automatically | 6–7 |
# | Accuracy on the unseen test photos | 8 |
# | Predict, live inference on every test photo (≥ 100), webcam and uploads | 9 |
# | Qiskit: noisy IBM device model and a real IBM QPU | 10–11 |
# | Export to `.pt`, ONNX and OpenQASM 3, re-check accuracy with ONNX Runtime | 12 |
#
# **Runtime:** choose **Runtime → Change runtime type → T4 GPU**, then
# **Runtime → Run all**. With the defaults, training took 37 minutes on a 4-core CPU;
# a T4 GPU is much faster.

# %%
# Install what Colab does not already have.
import importlib.metadata
import importlib.util
import subprocess
import sys

if any(importlib.util.find_spec(m) is None
       for m in ("pennylane", "qiskit", "qiskit_aer", "qiskit_ibm_runtime", "onnxscript",
                 "onnxruntime")):
    _numpy_before = importlib.metadata.version("numpy")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pennylane", "qiskit",
                           "qiskit-aer", "qiskit-ibm-runtime", "onnx", "onnxscript",
                           "onnxruntime"])
    if "numpy" in sys.modules and importlib.metadata.version("numpy") != _numpy_before:
        print("NumPy was upgraded: use Runtime → Restart session, then run all cells again.")

# %%
import csv
import json
import math
import os
import random
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pennylane as qml
import qiskit
import qiskit.qasm3
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import clear_output
from PIL import Image, ImageDraw, ImageFont
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import FakeTorino
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.ops import complete_box_iou_loss, nms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print(f"torch {torch.__version__} | pennylane {qml.version()} | qiskit {qiskit.__version__} | "
      f"device {DEVICE}")
if DEVICE.type == "cpu":
    print("No GPU: training will be slow. Use Runtime → Change runtime type → T4 GPU.")

# %% [markdown]
# ## 1. Settings
#
# Set the values in the form, then run all cells. `EPOCHS` sets the training
# length. The other options are in `Config`.

# %%
# @title Settings { display-mode: "both" }
EPOCHS = 30  # @param {type:"slider", min:1, max:150, step:1}
MODEL = "yolox_m"  # @param ["yolox_s", "yolox_m", "yolox_l", "yolox_x"]
IMG_SIZE = 640  # @param [416, 512, 640] {type:"raw"}
BATCH_SIZE = 8  # @param [4, 8, 16] {type:"raw"}
USE_QUANTUM = True  # @param {type:"boolean"}
TEST_PHOTOS = 150  # @param {type:"slider", min:100, max:500, step:10}


@dataclass
class Config:
    # data
    classes: tuple = ("person", "car", "chair", "cup", "book")  # most frequent in COCO128
    img_size: int = IMG_SIZE          # multiple of 32
    val_fraction: float = 0.2         # share of COCO128 held out to pick the best epoch
    test_images: int = TEST_PHOTOS    # unseen COCO val2017 photos for the final accuracy
    # model
    backbone: str = MODEL             # YOLOX size: s 9 M, m 25 M, l 54 M, x 99 M parameters
    pretrained: bool = True           # start from the COCO-pretrained YOLOX weights
    n_qubits: int = 6
    q_layers: int = 3
    quantum: bool = USE_QUANTUM       # False = classical layer of the same width (baseline)
    # training
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    head_lr: float = 1e-4             # pretrained head (gentle: it already detects COCO objects)
    new_lr: float = 2e-3              # new angle layer
    q_lr: float = 1e-2                # quantum circuit weights and read-out
    train_backbone: bool = False      # True also fine-tunes backbone and neck (needs more data)
    backbone_lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_epochs: int = 1
    mosaic_prob: float = 0.5
    close_mosaic: int = 5             # no mosaic in the last N epochs
    ema_tau: float = 200.0
    w_box: float = 2.0
    w_obj: float = 1.0
    w_cls: float = 1.0
    # inference
    nms_iou: float = 0.6
    max_det: int = 100
    conf: float = 0.3                 # score threshold for drawn boxes and presence accuracy
    # quantum hardware (IBM free plan: 10 QPU minutes per month)
    hw_images: int = 16
    hw_topk: int = 8                  # candidate objects per image sent to the device
    shots: int = 1024
    max_qpu_seconds: float = 90.0
    backend_name: str = ""            # empty = least busy IBM device you can use
    run_on_hardware: bool = False     # switched on when an API key is given in section 1b
    # housekeeping
    seed: int = 0
    workers: int = 2
    data_dir: str = "./data"
    out_dir: str = "./runs/qyolo"
    save_to_drive: bool = False       # also copy the run folder to Google Drive


cfg = Config()
# Overrides for scripted runs, e.g. QY_EPOCHS=5 QY_IMG=320
for _key, _env in [("epochs", "QY_EPOCHS"), ("img_size", "QY_IMG"), ("batch_size", "QY_BATCH"),
                   ("test_images", "QY_TEST_IMAGES"), ("workers", "QY_WORKERS")]:
    if _env in os.environ:
        setattr(cfg, _key, int(os.environ[_env]))
cfg.backbone = os.environ.get("QY_BACKBONE", cfg.backbone)
cfg.quantum = os.environ.get("QY_QUANTUM", str(cfg.quantum)).lower() in ("1", "true", "yes")
assert cfg.img_size % 32 == 0, "img_size must be a multiple of 32"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(cfg.seed)
OUT = Path(cfg.out_dir)
(OUT / "weights").mkdir(parents=True, exist_ok=True)
print(asdict(cfg))

# %% [markdown]
# ## 1b. Connect to IBM Quantum (optional)
#
# To use a real IBM quantum computer in section 11, give your IBM Quantum API
# key in **one** of these ways:
# 1. paste it into the box that appears when this cell runs (nothing is saved);
# 2. store it as a Colab secret named `IBM_QUANTUM_TOKEN` (key icon, left sidebar);
# 3. paste it into `IBM_QUANTUM_API_KEY` below, **only in a private copy**.
#
# To use simulators only, press Enter on the empty box. Never share a notebook
# that contains your key. If a key leaks, delete it at
# <https://quantum.cloud.ibm.com> and create a new one.

# %%
IBM_QUANTUM_API_KEY = ""   # private copies only; leave empty to be asked


def get_secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return os.environ.get(name)


def ask_for_key():
    if "google.colab" not in sys.modules:
        return None
    from getpass import getpass
    return getpass("IBM Quantum API key (press Enter to skip the real QPU): ").strip() or None


_token = IBM_QUANTUM_API_KEY.strip() or get_secret("IBM_QUANTUM_TOKEN") or ask_for_key()
service = backend = None
if _token:
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=_token,
                                   instance=get_secret("IBM_QUANTUM_INSTANCE") or None)
    _left = service.usage().get("usage_remaining_seconds")
    backend = (service.backend(cfg.backend_name) if cfg.backend_name else
               service.least_busy(operational=True, simulator=False, min_num_qubits=cfg.n_qubits))
    cfg.run_on_hardware = True
    print(f"connected: {backend.name} ({backend.num_qubits} qubits), "
          f"queue {backend.status().pending_jobs}, QPU time left: "
          f"{f'{_left:.0f}s' if _left is not None else 'unknown'}")
else:
    print("no API key: the quantum part runs on simulators only")
del _token

# %% [markdown]
# ## 2. Data: COCO128 for training, COCO val2017 photos for testing
#
# * **COCO128**: the first 128 images of COCO train2017 with YOLO-format labels.
#   80% train, 20% validation (used to pick the best epoch).
# * **Test set**: `test_images` photos from COCO **val2017** that contain at
#   least one of the chosen classes. The model never sees them during training,
#   so the reported accuracy is honest.
#
# Objects of the 75 other COCO classes are kept with the label **other**: the
# detector still learns to find them, and the quantum classifier learns to tell
# them apart from the 5 named classes.

# %%
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"]
ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}.jpg"
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{}.pth"
CLASS_IDS = [COCO_NAMES.index(c) for c in cfg.classes]
K = len(cfg.classes)               # named classes; index K is "other"
NAMES = list(cfg.classes) + ["other"]


def fetch(url, dest):
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def prepare_coco128():
    root = Path(cfg.data_dir)
    if not (root / "coco128").exists():
        print("downloading COCO128 ...")
        with zipfile.ZipFile(fetch(ASSETS + "coco128.zip", root / "coco128.zip")) as zf:
            zf.extractall(root)
    images = sorted((root / "coco128/images/train2017").glob("*.jpg"))
    return [(p, root / "coco128/labels/train2017" / f"{p.stem}.txt") for p in images]


def prepare_test_set():
    root = Path(cfg.data_dir) / "coco2017"
    label_dir, image_dir = root / "labels/val2017", root / "images/val2017"
    if not label_dir.exists():
        print("downloading COCO 2017 labels ...")
        archive = fetch(ASSETS + "coco2017labels.zip", Path(cfg.data_dir) / "coco2017labels.zip")
        label_dir.mkdir(parents=True)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if member.startswith("coco/labels/val2017/") and member.endswith(".txt"):
                    (label_dir / Path(member).name).write_bytes(zf.read(member))
    stems = []
    for lp in sorted(label_dir.glob("*.txt")):
        present = {int(line.split()[0]) for line in lp.read_text().splitlines() if line.strip()}
        if present & set(CLASS_IDS):
            stems.append(lp.stem)
    chosen = sorted(random.Random(cfg.seed).sample(stems, min(cfg.test_images, len(stems))))
    print(f"downloading {len(chosen)} COCO val2017 test photos ...")
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda s: fetch(COCO_IMAGE_URL.format(s), image_dir / f"{s}.jpg"), chosen))
    return [(image_dir / f"{s}.jpg", label_dir / f"{s}.txt") for s in chosen]


def read_labels(path, size):
    """YOLO txt (class cx cy w h, normalised) -> (n, 5) array: class, x1, y1, x2, y2 in pixels.
    The named classes get 0..K-1, every other COCO class gets K ("other")."""
    w, h = size
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                c = CLASS_IDS.index(int(v[0])) if int(v[0]) in CLASS_IDS else K
                cx, cy, bw, bh = (float(t) for t in v[1:5])
                rows.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                             (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def to_input(img):
    """PIL RGB image -> float tensor (3, H, W) in the YOLOX convention: BGR, 0-255, no scaling."""
    bgr = np.ascontiguousarray(np.asarray(img, np.float32)[..., ::-1])
    return torch.from_numpy(bgr).permute(2, 0, 1)


def clip_filter(b, size, min_frac=0.3):
    """Clip boxes to the image; drop those that are tiny or mostly cut off."""
    if not len(b):
        return b
    area0 = (b[:, 3] - b[:, 1]).clip(0) * (b[:, 4] - b[:, 2]).clip(0)
    b[:, 1:] = b[:, 1:].clip(0, size)
    w, h = b[:, 3] - b[:, 1], b[:, 4] - b[:, 2]
    return b[(w > 2) & (h > 2) & (w * h >= min_frac * area0)]


def letterbox(img, boxes, s, train=False):
    """Place an image (long side s) on an s×s grey canvas; random scale and shift when training."""
    w, h = img.size
    sc = random.uniform(0.6, 1.25) if train else 1.0
    nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
    if sc != 1.0:
        img = img.resize((nw, nh), Image.BILINEAR)
    if train:
        dx = random.randint(min(0, s - nw), max(0, s - nw))
        dy = random.randint(min(0, s - nh), max(0, s - nh))
    else:
        dx, dy = (s - nw) // 2, (s - nh) // 2
    canvas = Image.new("RGB", (s, s), (114, 114, 114))
    canvas.paste(img, (dx, dy))
    boxes = boxes.copy()
    boxes[:, 1:] = boxes[:, 1:] * sc + np.array([dx, dy, dx, dy], dtype=np.float32)
    return canvas, clip_filter(boxes, s)


def resize_long(img, s):
    r = s / max(img.size)
    return img.resize((max(1, round(img.width * r)), max(1, round(img.height * r))),
                      Image.BILINEAR), r


class CocoDetection(Dataset):
    """Images cached in memory (long side = img_size). Training augmentation: mosaic, scale,
    shift, colour and horizontal flip."""

    def __init__(self, items, train):
        self.items, self.s, self.train, self.mosaic = items, cfg.img_size, train, train
        self.images, self.labels = [], []
        for img_path, label_path in items:
            im, _ = resize_long(Image.open(img_path).convert("RGB"), self.s)
            self.images.append(im)
            self.labels.append(read_labels(label_path, im.size))
        self.color = transforms.ColorJitter(0.3, 0.3, 0.4, 0.015)

    def __len__(self):
        return len(self.images)

    def load_mosaic(self, i):
        s = self.s
        idx = [i] + random.choices(range(len(self)), k=3)
        xc, yc = int(random.uniform(0.5 * s, 1.5 * s)), int(random.uniform(0.5 * s, 1.5 * s))
        canvas = Image.new("RGB", (2 * s, 2 * s), (114, 114, 114))
        boxes = []
        for k, j in enumerate(idx):
            im = self.images[j]
            ox, oy = [(xc - im.width, yc - im.height), (xc, yc - im.height),
                      (xc - im.width, yc), (xc, yc)][k]
            canvas.paste(im, (ox, oy))
            b = self.labels[j].copy()
            b[:, [1, 3]] += ox
            b[:, [2, 4]] += oy
            boxes.append(b)
        boxes = clip_filter(np.concatenate(boxes), 2 * s)
        ws = int(min(2 * s, s * random.uniform(0.9, 1.6)))
        x0 = random.randint(max(0, xc - ws), min(2 * s - ws, xc))
        y0 = random.randint(max(0, yc - ws), min(2 * s - ws, yc))
        img = canvas.crop((x0, y0, x0 + ws, y0 + ws)).resize((s, s), Image.BILINEAR)
        boxes[:, 1:] = (boxes[:, 1:] - np.array([x0, y0, x0, y0], dtype=np.float32)) * (s / ws)
        return img, clip_filter(boxes, s)

    def __getitem__(self, i):
        if self.train and self.mosaic and random.random() < cfg.mosaic_prob:
            img, boxes = self.load_mosaic(i)
        else:
            img, boxes = letterbox(self.images[i], self.labels[i], self.s, train=self.train)
        if self.train:
            img = self.color(img)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                boxes[:, [1, 3]] = self.s - boxes[:, [3, 1]]
        return to_input(img), torch.from_numpy(boxes), i


def collate(batch):
    images, targets, idx = zip(*batch)
    return torch.stack(images), list(targets), list(idx)


coco128 = prepare_coco128()
order = list(range(len(coco128)))
random.Random(cfg.seed).shuffle(order)
n_val = round(len(order) * cfg.val_fraction)
train_set = CocoDetection([coco128[i] for i in order[n_val:]], train=True)
val_set = CocoDetection([coco128[i] for i in order[:n_val]], train=False)
test_set = CocoDetection(prepare_test_set(), train=False)
for name, ds in [("train", train_set), ("validation", val_set), ("test (val2017)", test_set)]:
    counts = np.bincount(np.concatenate([lab[:, 0] for lab in ds.labels]).astype(int),
                         minlength=K + 1)
    print(f"{name:<15} {len(ds):4d} images | objects: "
          + ", ".join(f"{c} {n}" for c, n in zip(NAMES, counts)))

# Workers are re-created every epoch, so they see the mosaic switch-off near the end.
train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                          num_workers=cfg.workers, drop_last=True,
                          pin_memory=DEVICE.type == "cuda")

# %%
PALETTE = ["#2a6fdb", "#e8590c", "#2b8a3e", "#c2255c", "#7048e8", "#0b7285", "#5c940d"]
OTHER_COLOR = "#868e96"


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow < 10.1
        return ImageFont.load_default()


def draw(img, boxes, labels, scores=None):
    """Boxes with a filled label tag: class name and score."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    lw, f = max(2, round(max(img.size) / 300)), font(max(11, round(max(img.size) / 45)))
    for k, (b, c) in enumerate(zip(boxes, labels)):
        color = OTHER_COLOR if int(c) == K else PALETTE[int(c) % len(PALETTE)]
        x1, y1, x2, y2 = (float(v) for v in b)
        d.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        text = NAMES[int(c)] + (f" {scores[k]:.2f}" if scores is not None else "")
        left, top, right, bottom = d.textbbox((0, 0), text, font=f)
        tw, th = right - left, bottom - top
        ty = y1 - th - 6 if y1 >= th + 6 else y1
        d.rectangle([x1, ty, x1 + tw + 6, ty + th + 6], fill=color)
        d.text((x1 + 3 - left, ty + 3 - top), text, fill="white", font=f)
    return img


def to_image(x):
    return Image.fromarray(x.permute(1, 2, 0).numpy()[..., ::-1].clip(0, 255).astype(np.uint8))


fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
for ax in axes:
    x, b, _ = train_set[random.randrange(len(train_set))]
    ax.imshow(draw(to_image(x), b[:, 1:].numpy(), b[:, 0].numpy()))
    ax.axis("off")
plt.suptitle("augmented training samples: mosaic, scale, colour, flip (grey = other)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. The quantum classifier (PennyLane)
#
# Each candidate object arrives as 6 angles, loaded with RY rotations. Then come
# `q_layers` trainable layers: a general rotation `Rot(φ, θ, ω)` on every qubit,
# followed by a **chain** of CNOTs (0→1→…→5). A chain maps directly onto IBM's
# heavy-hex chips without extra SWAP gates, which keeps hardware noise low. The
# ⟨Z⟩ value of each qubit goes through a linear read-out to 6 class scores: the
# 5 named classes and "other".

# %%
def ansatz(weights, n_qubits):
    for layer in range(weights.shape[0]):
        for w in range(n_qubits):
            qml.Rot(weights[layer, w, 0], weights[layer, w, 1], weights[layer, w, 2], wires=w)
        for w in range(n_qubits - 1):
            qml.CNOT(wires=[w, w + 1])


class QuantumClassifier(nn.Module):
    """angles (N, n_qubits) -> class logits (N, K). The circuit is simulated on the CPU."""

    def __init__(self, n_qubits, layers, n_classes, quantum=True):
        super().__init__()
        self.n, self.is_quantum = n_qubits, quantum
        if quantum:
            dev = qml.device("default.qubit", wires=n_qubits)

            @qml.qnode(dev, interface="torch", diff_method="backprop")
            def circuit(inputs, weights):
                qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
                ansatz(weights, n_qubits)
                return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

            self.circuit = circuit
            self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (layers, n_qubits, 3)})
        else:
            self.qlayer = nn.Sequential(nn.Linear(n_qubits, n_qubits), nn.Tanh())
        self.readout = nn.Linear(n_qubits, n_classes)

    def expvals(self, angles):
        """⟨Z⟩ of every qubit (or the classical stand-in), on the device of `angles`."""
        if not self.is_quantum:
            return self.qlayer(angles)
        if len(angles) == 0:
            return angles.new_zeros((0, self.n))
        return self.qlayer(angles.float().cpu()).to(angles.device, torch.float32)

    def forward(self, angles):
        return self.readout(self.expvals(angles))


if cfg.quantum:
    _q = QuantumClassifier(cfg.n_qubits, cfg.q_layers, K + 1)
    print(qml.draw(_q.circuit, decimals=None)(torch.zeros(cfg.n_qubits),
                                              torch.zeros(cfg.q_layers, cfg.n_qubits, 3)))

# %% [markdown]
# ## 4. Backbone, neck and head
#
# The layout follows YOLOX, an anchor-free YOLO (Apache-2.0):
# * **Backbone**: CSPDarknet with a Focus stem, CSP stages and spatial pyramid
#   pooling. It gives features at strides 8, 16 and 32.
# * **Neck**: PAFPN, a top-down then bottom-up fusion of the three levels.
# * **Head**: decoupled. A regression branch predicts the box and objectness; a
#   classification branch predicts the 6 circuit angles that replace the usual
#   80-class layer.
#
# `MODEL` picks the size; `yolox_m` has 25 M parameters. Everything except the
# angle layer and the quantum classifier is loaded from the COCO-pretrained
# YOLOX weights.

# %%
YOLOX_SIZES = {"yolox_s": (0.33, 0.50), "yolox_m": (0.67, 0.75), "yolox_l": (1.0, 1.0),
               "yolox_x": (1.33, 1.25)}       # depth and width multipliers


class ConvBnAct(nn.Module):
    def __init__(self, c1, c2, k=1, s=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, (k - 1) // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Focus(nn.Module):
    """Space-to-depth stem: four pixel-shifted half-resolution copies, stacked, then a conv."""

    def __init__(self, c1, c2):
        super().__init__()
        self.conv = ConvBnAct(4 * c1, c2, 3)

    def forward(self, x):
        return self.conv(torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2],
                                    x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1))


class Bottleneck(nn.Module):
    def __init__(self, c, shortcut=True):
        super().__init__()
        self.conv1, self.conv2 = ConvBnAct(c, c, 1), ConvBnAct(c, c, 3)
        self.shortcut = shortcut

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.shortcut else y


class CSPLayer(nn.Module):
    """Cross-stage partial block: one half goes through bottlenecks, the other skips them."""

    def __init__(self, c1, c2, n=1, shortcut=True):
        super().__init__()
        h = c2 // 2
        self.conv1, self.conv2 = ConvBnAct(c1, h), ConvBnAct(c1, h)
        self.conv3 = ConvBnAct(2 * h, c2)
        self.m = nn.Sequential(*(Bottleneck(h, shortcut) for _ in range(n)))

    def forward(self, x):
        return self.conv3(torch.cat([self.m(self.conv1(x)), self.conv2(x)], 1))


class SPP(nn.Module):
    """Spatial pyramid pooling: max-pools of size 5, 9 and 13 side by side."""

    def __init__(self, c1, c2, ks=(5, 9, 13)):
        super().__init__()
        h = c1 // 2
        self.conv1 = ConvBnAct(c1, h)
        self.m = nn.ModuleList(nn.MaxPool2d(k, 1, k // 2) for k in ks)
        self.conv2 = ConvBnAct(h * (len(ks) + 1), c2)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [m(x) for m in self.m], 1))


class CSPDarknet(nn.Module):
    def __init__(self, depth, width):
        super().__init__()
        c, n = int(64 * width), max(round(3 * depth), 1)
        self.stem = Focus(3, c)
        self.dark2 = nn.Sequential(ConvBnAct(c, 2 * c, 3, 2), CSPLayer(2 * c, 2 * c, n))
        self.dark3 = nn.Sequential(ConvBnAct(2 * c, 4 * c, 3, 2), CSPLayer(4 * c, 4 * c, 3 * n))
        self.dark4 = nn.Sequential(ConvBnAct(4 * c, 8 * c, 3, 2), CSPLayer(8 * c, 8 * c, 3 * n))
        self.dark5 = nn.Sequential(ConvBnAct(8 * c, 16 * c, 3, 2), SPP(16 * c, 16 * c),
                                   CSPLayer(16 * c, 16 * c, n, shortcut=False))

    def forward(self, x):
        x3 = self.dark3(self.dark2(self.stem(x)))
        x4 = self.dark4(x3)
        return x3, x4, self.dark5(x4)


class PAFPN(nn.Module):
    """Backbone + neck. Returns P3, P4, P5 (strides 8, 16, 32)."""

    def __init__(self, depth, width):
        super().__init__()
        self.backbone = CSPDarknet(depth, width)
        c3, c4, c5 = int(256 * width), int(512 * width), int(1024 * width)
        n = round(3 * depth)
        self.lateral_conv0 = ConvBnAct(c5, c4)
        self.C3_p4 = CSPLayer(2 * c4, c4, n, False)
        self.reduce_conv1 = ConvBnAct(c4, c3)
        self.C3_p3 = CSPLayer(2 * c3, c3, n, False)
        self.bu_conv2 = ConvBnAct(c3, c3, 3, 2)
        self.C3_n3 = CSPLayer(2 * c3, c4, n, False)
        self.bu_conv1 = ConvBnAct(c4, c4, 3, 2)
        self.C3_n4 = CSPLayer(2 * c4, c5, n, False)
        self.channels = [c3, c4, c5]

    def forward(self, x):
        x3, x4, x5 = self.backbone(x)
        f5 = self.lateral_conv0(x5)
        f4 = self.reduce_conv1(self.C3_p4(torch.cat([F.interpolate(f5, scale_factor=2.0), x4], 1)))
        p3 = self.C3_p3(torch.cat([F.interpolate(f4, scale_factor=2.0), x3], 1))
        p4 = self.C3_n3(torch.cat([self.bu_conv2(p3), f4], 1))
        p5 = self.C3_n4(torch.cat([self.bu_conv1(p4), f5], 1))
        return p3, p4, p5


class DecoupledHead(nn.Module):
    def __init__(self, width, chs, n_qubits):
        super().__init__()
        c = int(256 * width)
        self.stems = nn.ModuleList(ConvBnAct(ch, c) for ch in chs)
        self.cls_convs = nn.ModuleList(nn.Sequential(ConvBnAct(c, c, 3), ConvBnAct(c, c, 3))
                                       for _ in chs)
        self.reg_convs = nn.ModuleList(nn.Sequential(ConvBnAct(c, c, 3), ConvBnAct(c, c, 3))
                                       for _ in chs)
        self.reg_preds = nn.ModuleList(nn.Conv2d(c, 4, 1) for _ in chs)
        self.obj_preds = nn.ModuleList(nn.Conv2d(c, 1, 1) for _ in chs)
        self.emb = nn.ModuleList(nn.Sequential(nn.Conv2d(c, n_qubits, 1), nn.BatchNorm2d(n_qubits))
                                 for _ in chs)       # new: circuit angles instead of 80 classes


class QYOLO(nn.Module):
    """image (B, 3, S, S), BGR 0-255 -> boxes xyxy (B, A, 4), objectness logits (B, A) and
    circuit angles (B, A, n_qubits), where A is the number of locations on the three levels."""

    strides = (8, 16, 32)

    def __init__(self, pretrained=True):
        super().__init__()
        depth, width = YOLOX_SIZES[cfg.backbone]
        self.backbone = PAFPN(depth, width)
        self.head = DecoupledHead(width, self.backbone.channels, cfg.n_qubits)
        self.quantum = QuantumClassifier(cfg.n_qubits, cfg.q_layers, K + 1, cfg.quantum)
        self._anchors = {}
        if pretrained:
            self.load_pretrained()

    def load_pretrained(self):
        path = fetch(YOLOX_URL.format(cfg.backbone), Path(cfg.data_dir) / f"{cfg.backbone}.pth")
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        result = self.load_state_dict(state, strict=False)
        new = sorted({".".join(k.split(".")[:2]) for k in result.missing_keys})
        dropped = sorted({".".join(k.split(".")[:2]) for k in result.unexpected_keys})
        print(f"loaded {len(state) - len(result.unexpected_keys)} pretrained tensors "
              f"({cfg.backbone}, COCO) | new: {new} | not used: {dropped}")

    def train(self, mode=True):
        super().train(mode)
        if mode:   # small batches cannot re-estimate the pretrained BatchNorm statistics
            for part in (self.backbone, self.head.stems, self.head.cls_convs, self.head.reg_convs):
                for m in part.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
        return self

    def forward(self, x):
        boxes, objs, angles = [], [], []
        for k, f in enumerate(self.backbone(x)):
            s, (B, _, H, W) = self.strides[k], f.shape
            f = self.head.stems[k](f)
            r = self.head.reg_convs[k](f)
            reg = self.head.reg_preds[k](r).float().permute(0, 2, 3, 1).reshape(B, -1, 4)
            ys, xs = torch.meshgrid(torch.arange(H, device=f.device),
                                    torch.arange(W, device=f.device), indexing="ij")
            grid = torch.stack([xs, ys], -1).reshape(1, -1, 2).float()
            xy, wh = (reg[..., :2] + grid) * s, reg[..., 2:].clamp(max=8.0).exp() * s
            boxes.append(torch.cat([xy - wh / 2, xy + wh / 2], -1))
            objs.append(self.head.obj_preds[k](r).reshape(B, -1))
            a = torch.tanh(self.head.emb[k](self.head.cls_convs[k](f))) * (math.pi / 2)
            angles.append(a.permute(0, 2, 3, 1).reshape(B, -1, cfg.n_qubits))
        return torch.cat(boxes, 1), torch.cat(objs, 1), torch.cat(angles, 1)

    def anchor_info(self, img_size, device):
        """Cell centre, stride and pyramid level of every location, in forward() order."""
        key = (img_size, str(device))
        if key not in self._anchors:
            pts, st, lv = [], [], []
            for lvl, s in enumerate(self.strides):
                n = img_size // s
                ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
                pts.append((torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5) * s)
                st.append(torch.full((n * n,), float(s)))
                lv.append(torch.full((n * n,), lvl))
            self._anchors[key] = tuple(torch.cat(t).to(device) for t in (pts, st, lv))
        return self._anchors[key]


def place(model):
    """Classical parts on the GPU (if there is one); the simulated circuit stays on the CPU."""
    model.to(DEVICE)
    if cfg.quantum:
        model.quantum.qlayer.to("cpu")
    return model


model = place(QYOLO(pretrained=cfg.pretrained))
n_params = sum(p.numel() for p in model.parameters())
n_qw = sum(p.numel() for p in model.quantum.qlayer.parameters()) if cfg.quantum else 0
print(f"{cfg.backbone}: {n_params / 1e6:.1f} M parameters, {n_qw} of them quantum circuit weights")

# %% [markdown]
# ## 5. Label assignment and loss functions
#
# **Assignment (ATSS).** For every ground-truth box, the 9 nearest locations on
# each pyramid level are candidates. A candidate becomes a positive if its anchor
# IoU is above the candidates' mean + standard deviation and its centre lies
# inside the box.
#
# **Losses:**
# * **box**: Complete-IoU loss between predicted and true boxes, on positives;
# * **objectness**: quality focal loss. The target is the predicted box's IoU at
#   positives and 0 elsewhere, so the score also reflects box quality;
# * **class**: cross-entropy of the **quantum** classifier over its 6 outputs
#   (5 named classes and "other"), on positives.
#
# Objects of every COCO class are positives for the box and objectness losses,
# as in the pretraining; only the class decides whether a detection is kept.

# %%
def box_iou(a, b):
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def pairwise_iou(a, b):
    lt, rb = torch.max(a[:, :2], b[:, :2]), torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / ((a[:, 2:] - a[:, :2]).prod(-1) + (b[:, 2:] - b[:, :2]).prod(-1) - inter + 1e-9)


@torch.no_grad()
def atss_assign(points, strides, levels, gt, topk=9):
    """Returns a positive mask (A,) and the index of the assigned ground truth (A,)."""
    A = points.shape[0]
    if len(gt) == 0:
        return (torch.zeros(A, dtype=torch.bool, device=points.device),
                torch.zeros(A, dtype=torch.long, device=points.device))
    centers = (gt[:, :2] + gt[:, 2:]) / 2
    dist = torch.cdist(centers, points)                                        # (G, A)
    anchor_boxes = torch.cat([points - 4 * strides[:, None], points + 4 * strides[:, None]], 1)
    ious = box_iou(gt, anchor_boxes)                                           # (G, A)
    cand = torch.zeros_like(ious, dtype=torch.bool)
    for lvl in levels.unique():
        idx = (levels == lvl).nonzero().squeeze(1)
        nearest = dist[:, idx].topk(min(topk, len(idx)), largest=False).indices
        cand.scatter_(1, idx[nearest], True)
    cand_iou = torch.where(cand, ious, torch.zeros_like(ious))
    n = cand.sum(1, keepdim=True)
    mean = cand_iou.sum(1, keepdim=True) / n
    var = torch.where(cand, (ious - mean) ** 2, torch.zeros_like(ious)).sum(1, keepdim=True) / n
    inside = ((points[None, :, 0] > gt[:, None, 0]) & (points[None, :, 0] < gt[:, None, 2])
              & (points[None, :, 1] > gt[:, None, 1]) & (points[None, :, 1] < gt[:, None, 3]))
    pos = cand & (ious >= mean + var.sqrt()) & inside
    empty = ~pos.any(1)                      # tiny boxes: fall back to the best candidate
    if empty.any():
        pos[empty, cand_iou[empty].argmax(1)] = True
    masked = torch.where(pos, ious, torch.full_like(ious, -1.0))
    return pos.any(0), masked.argmax(0)


def compute_loss(model, outputs, targets):
    boxes, obj, angles = (o.float() for o in outputs)
    pts, strides, levels = model.anchor_info(cfg.img_size, boxes.device)
    obj_target = torch.zeros_like(obj)
    pred_b, true_b, ang, cls = [], [], [], []
    for b, t in enumerate(targets):
        if len(t) == 0:
            continue
        t = t.to(boxes.device)
        pos, gi = atss_assign(pts, strides, levels, t[:, 1:])
        pb, tb = boxes[b, pos], t[gi[pos], 1:]
        obj_target[b, pos] = pairwise_iou(pb.detach(), tb).clamp(min=0.05)
        pred_b.append(pb)
        true_b.append(tb)
        ang.append(angles[b, pos])
        cls.append(t[gi[pos], 0].long())
    n_pos = max(sum(len(p) for p in pred_b), 1)
    p = obj.sigmoid()
    l_obj = (F.binary_cross_entropy_with_logits(obj, obj_target, reduction="none")
             * (obj_target - p).abs().pow(2)).sum() / n_pos
    if pred_b:
        l_box = complete_box_iou_loss(torch.cat(pred_b), torch.cat(true_b), reduction="sum") / n_pos
        l_cls = F.cross_entropy(model.quantum(torch.cat(ang)), torch.cat(cls), label_smoothing=0.05)
    else:
        l_box = l_cls = boxes.sum() * 0
    loss = cfg.w_box * l_box + cfg.w_obj * l_obj + cfg.w_cls * l_cls
    return loss, {"box": l_box.item(), "obj": l_obj.item(), "cls": l_cls.item()}

# %% [markdown]
# ## 6. Training, validation and evaluation functions
#
# * **What trains**: with only 102 training images, fine-tuning all 25 M
#   pretrained weights erases what they learned on COCO. So the backbone and
#   neck stay frozen (set `train_backbone = True` to fine-tune them too). The
#   pretrained head is adjusted gently. The new angle layer and the quantum
#   circuit learn fast.
# * **Optimiser**: AdamW with a learning rate per group, linear warm-up, then
#   cosine decay.
# * **EMA**: an exponential moving average of the weights; it is the copy that
#   is evaluated and saved.
# * **Inference** runs in two stages. The classical stage keeps the top
#   candidates after NMS. The quantum stage then classifies each one. The score
#   is objectness × the probability of the best named class, so objects the
#   circuit calls "other" fall below the threshold.
# * **Metrics**: COCO-style mAP50 and mAP50-95 (101-point), plus precision and
#   recall at confidence 0.25 and IoU 0.5.

# %%
class ModelEMA:
    def __init__(self, model):
        self.ema = place(QYOLO(pretrained=False))
        self.ema.load_state_dict(model.state_dict())
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = 0.9999 * (1 - math.exp(-self.updates / cfg.ema_tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach().to(v.device)
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1 - d)
            else:
                v.copy_(src)


def make_optimizer(model):
    groups = {"backbone": [], "head": [], "new": [], "quantum": []}
    for name, p in model.named_parameters():
        key = "new" if name.startswith("head.emb") else name.split(".")[0]
        groups[key].append(p)
    for p in groups["backbone"]:
        p.requires_grad_(cfg.train_backbone)
    opt = torch.optim.AdamW([
        {"params": groups["backbone"], "lr": cfg.backbone_lr},
        {"params": groups["head"], "lr": cfg.head_lr},
        {"params": groups["new"], "lr": cfg.new_lr},
        {"params": groups["quantum"], "lr": cfg.q_lr, "weight_decay": 0.0}],
        weight_decay=cfg.weight_decay)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    return opt


def set_lr(opt, it, total, warmup):
    """Linear warm-up, then cosine decay to 1% of the base learning rate."""
    if it < warmup:
        f = 0.1 + 0.9 * it / warmup
    else:
        f = 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (it - warmup) / max(1, total - warmup)))
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * f


def train_one_epoch(model, ema, loader, opt, scaler, epoch):
    model.train()
    sums, n = {"loss": 0.0, "box": 0.0, "obj": 0.0, "cls": 0.0}, 0
    total, warmup = cfg.epochs * len(loader), cfg.warmup_epochs * len(loader)
    for i, (imgs, targets, _) in enumerate(loader):
        set_lr(opt, epoch * len(loader) + i, total, warmup)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            outputs = model(imgs.to(DEVICE, non_blocking=True))
        loss, parts = compute_loss(model, outputs, targets)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        sums["loss"] += loss.item()
        for k, v in parts.items():
            sums[k] += v
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def get_candidates(model, imgs, conf=0.001, max_det=None):
    """Classical stage: boxes, objectness and circuit angles of the top candidates per image."""
    with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
        boxes, obj, angles = model(imgs.to(DEVICE))
    out = []
    for b in range(len(imgs)):
        s = obj[b].float().sigmoid()
        keep = (s > conf).nonzero().squeeze(1)
        keep = keep[s[keep].topk(min(len(keep), 1000)).indices]
        bx, sc, an = boxes[b, keep].float(), s[keep], angles[b, keep].float()
        k = nms(bx, sc, cfg.nms_iou)[:max_det or cfg.max_det]
        out.append({"boxes": bx[k].cpu(), "obj": sc[k].cpu(), "angles": an[k].cpu()})
    return out


@torch.no_grad()
def classify_candidates(model, cands, zvals=None):
    """Quantum stage: class probabilities from ⟨Z⟩ values, simulated here unless `zvals` (e.g.
    measured on a QPU) are given. Returns per image: boxes, scores, labels (0..K-1)."""
    sizes = [len(c["angles"]) for c in cands]
    if zvals is None:
        z = model.quantum.expvals(torch.cat([c["angles"] for c in cands]).to(DEVICE))
    else:
        z = torch.as_tensor(np.asarray(zvals), dtype=torch.float32, device=DEVICE)
    probs = torch.softmax(model.quantum.readout(z), 1).cpu()
    dets = []
    for c, p in zip(cands, probs.split(sizes)):
        pmax, label = p[:, :K].max(1)
        dets.append({"boxes": c["boxes"].numpy(), "scores": (c["obj"] * pmax).numpy(),
                     "labels": label.numpy()})
    return dets


def ap_101(tp, scores, n_gt):
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-scores, kind="stable")
    ctp, cfp = np.cumsum(tp[o]), np.cumsum(1 - tp[o])
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0).mean())


def compute_metrics(dets, gts, conf=0.25):
    """dets: list of dicts (boxes, scores, labels); gts: list of (n, 5) arrays. Only the
    named classes are scored; "other" ground truth is ignored."""
    thr = np.linspace(0.5, 0.95, 10)
    per_class = {c: {"tp": [], "scores": [], "n_gt": 0} for c in range(K)}
    for d, g in zip(dets, gts):
        g = np.asarray(g).reshape(-1, 5)
        for c in range(K):
            gb = g[g[:, 0] == c, 1:]
            o = np.argsort(-d["scores"][d["labels"] == c], kind="stable")
            db, ds = d["boxes"][d["labels"] == c][o], d["scores"][d["labels"] == c][o]
            per_class[c]["n_gt"] += len(gb)
            tp = np.zeros((len(db), len(thr)))
            if len(db) and len(gb):
                ious = box_iou(torch.as_tensor(db), torch.as_tensor(gb)).numpy()
                for t_i, t in enumerate(thr):
                    used = np.zeros(len(gb), bool)
                    for j in range(len(db)):
                        cand = np.where(~used & (ious[j] >= t), ious[j], -1)
                        k = cand.argmax()
                        if cand[k] >= 0:
                            used[k] = True
                            tp[j, t_i] = 1
            per_class[c]["tp"].append(tp)
            per_class[c]["scores"].append(ds)
    ap50, ap, n_tp, n_det, n_gt = {}, {}, 0, 0, 0
    for c, v in per_class.items():
        tp, sc = np.concatenate(v["tp"]), np.concatenate(v["scores"])
        ap50[c] = ap_101(tp[:, 0], sc, v["n_gt"])
        ap[c] = (np.mean([ap_101(tp[:, i], sc, v["n_gt"]) for i in range(len(thr))])
                 if v["n_gt"] else np.nan)
        keep = sc >= conf
        n_tp, n_det, n_gt = n_tp + tp[keep, 0].sum(), n_det + keep.sum(), n_gt + v["n_gt"]
    return {"mAP50": float(np.nanmean(list(ap50.values()))),
            "mAP50_95": float(np.nanmean(list(ap.values()))),
            "precision": float(n_tp / max(n_det, 1)), "recall": float(n_tp / max(n_gt, 1)),
            "AP50_per_class": {cfg.classes[c]: float(ap50[c]) for c in range(K)},
            "objects_per_class": {cfg.classes[c]: per_class[c]["n_gt"] for c in range(K)}}


def evaluate(model, dataset):
    loader = DataLoader(dataset, batch_size=cfg.batch_size, collate_fn=collate)
    dets, gts = [], []
    for imgs, targets, _ in loader:
        dets += classify_candidates(model, get_candidates(model, imgs))
        gts += [t.numpy() for t in targets]
    return compute_metrics(dets, gts), dets, gts


def save_checkpoint(path, ema_model, epoch, metrics, history):
    torch.save({"epoch": epoch, "model": ema_model.state_dict(), "config": asdict(cfg),
                "classes": list(cfg.classes), "metrics": metrics, "history": history}, path)

# %% [markdown]
# ## 7. Train
#
# Each epoch trains on the COCO128 training split, then evaluates the EMA model
# on the validation split. Weights are saved automatically:
# * `runs/qyolo/weights/last.pt` after every epoch;
# * `runs/qyolo/weights/best.pt` whenever validation fitness improves
#   (0.1 × mAP50 + 0.9 × mAP50-95, as in YOLO).
#
# `results.csv` holds the per-epoch losses and metrics.

# %%
opt = make_optimizer(model)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
ema = ModelEMA(model)
history, best_fit = [], -1.0
print(f"training {cfg.epochs} epochs on {len(train_set)} images "
      f"({len(train_loader)} batches per epoch)")
for epoch in range(cfg.epochs):
    train_set.mosaic = epoch < cfg.epochs - cfg.close_mosaic
    t0 = time.time()
    losses = train_one_epoch(model, ema, train_loader, opt, scaler, epoch)
    val, _, _ = evaluate(ema.ema, val_set)
    fit = 0.1 * val["mAP50"] + 0.9 * val["mAP50_95"]
    row = {"epoch": epoch + 1, **{k: round(v, 4) for k, v in losses.items()},
           "val_mAP50": round(val["mAP50"], 4), "val_mAP50_95": round(val["mAP50_95"], 4),
           "val_precision": round(val["precision"], 4), "val_recall": round(val["recall"], 4),
           "seconds": round(time.time() - t0, 1)}
    history.append(row)
    save_checkpoint(OUT / "weights/last.pt", ema.ema, epoch + 1, val, history)
    saved = ""
    if fit > best_fit:
        best_fit = fit
        save_checkpoint(OUT / "weights/best.pt", ema.ema, epoch + 1, val, history)
        saved = "  -> best.pt saved"
    with open(OUT / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(history)
    print(f"epoch {epoch + 1:3d}/{cfg.epochs} | loss {losses['loss']:.3f} "
          f"(box {losses['box']:.3f} obj {losses['obj']:.3f} cls {losses['cls']:.3f}) | "
          f"val mAP50 {val['mAP50']:.3f} mAP50-95 {val['mAP50_95']:.3f} | "
          f"{row['seconds']:.0f}s{saved}")

if cfg.save_to_drive:
    from google.colab import drive
    drive.mount("/content/drive")
    shutil.copytree(OUT, "/content/drive/MyDrive/qyolo_runs/" + time.strftime("%Y%m%d_%H%M%S"))

# %%
h = {k: [r[k] for r in history] for k in history[0]}
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
for k in ("box", "obj", "cls"):
    axes[0].plot(h["epoch"], h[k], label=k, lw=2)
axes[0].set_title("training losses")
axes[1].plot(h["epoch"], h["val_mAP50"], label="mAP50", lw=2)
axes[1].plot(h["epoch"], h["val_mAP50_95"], label="mAP50-95", lw=2)
axes[1].set_title("validation mAP")
axes[2].plot(h["epoch"], h["val_precision"], label="precision", lw=2)
axes[2].plot(h["epoch"], h["val_recall"], label="recall", lw=2)
axes[2].set_title("validation precision and recall (conf 0.25)")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.xaxis.get_major_locator().set_params(integer=True)
plt.tight_layout()
plt.savefig(OUT / "training_curves.png", dpi=120)
plt.show()

# %% [markdown]
# ## 8. Accuracy on the unseen test photos
#
# The best checkpoint is reloaded from disk and evaluated on the COCO val2017
# test photos:
# * **mAP50 / mAP50-95**: the standard COCO detection metrics;
# * **precision / recall** at confidence 0.25 and IoU 0.5;
# * **recognition accuracy**: for every true object, the location the detector
#   scores highest inside it is classified by the quantum circuit. How often is
#   the class right? It is given for the named classes and for all objects,
#   "other" included.

# %%
def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = place(QYOLO(pretrained=False))
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m, ckpt


@torch.no_grad()
def recognition_accuracy(model, dataset):
    pts, strides, levels = model.anchor_info(cfg.img_size, DEVICE)
    angles, labels = [], []
    for imgs, targets, _ in DataLoader(dataset, batch_size=cfg.batch_size, collate_fn=collate):
        _, obj, ang = model(imgs.to(DEVICE))
        for b, t in enumerate(targets):
            if not len(t):
                continue
            t = t.to(DEVICE)
            pos, gi = atss_assign(pts, strides, levels, t[:, 1:])
            for g in range(len(t)):
                m = (pos & (gi == g)).nonzero().squeeze(1)
                if len(m):
                    angles.append(ang[b, m[obj[b, m].argmax()]].float())
                    labels.append(int(t[g, 0]))
    if not angles:
        return float("nan"), float("nan"), np.zeros((K + 1, K + 1), int)
    pred = model.quantum(torch.stack(angles)).argmax(1).cpu().numpy()
    labels = np.array(labels)
    conf_mat = np.zeros((K + 1, K + 1), int)
    np.add.at(conf_mat, (labels, pred), 1)
    named = labels < K
    return float((pred[named] == labels[named]).mean()), float((pred == labels).mean()), conf_mat


best, ckpt = load_model(OUT / "weights/best.pt")
print(f"best.pt: epoch {ckpt['epoch']}, validation mAP50 {ckpt['metrics']['mAP50']:.3f}")
test_metrics, _, test_gts = evaluate(best, test_set)
rec_acc, rec_acc_all, conf_mat = recognition_accuracy(best, test_set)
test_metrics["recognition_accuracy"] = rec_acc
test_metrics["recognition_accuracy_with_other"] = rec_acc_all
n_obj = sum(test_metrics["objects_per_class"].values())
print(f"\nTEST: {len(test_set)} unseen COCO val2017 photos, {n_obj} objects")
print(f"  mAP50      {test_metrics['mAP50']:.3f}")
print(f"  mAP50-95   {test_metrics['mAP50_95']:.3f}")
print(f"  precision  {test_metrics['precision']:.3f}   recall {test_metrics['recall']:.3f}"
      "   (conf 0.25, IoU 0.5)")
print(f"  recognition accuracy ({'quantum' if cfg.quantum else 'classical'} classifier): "
      f"{rec_acc:.3f} on the named classes, {rec_acc_all:.3f} on all objects")
print("\n  class        objects   AP50")
for c in cfg.classes:
    print(f"  {c:<12} {test_metrics['objects_per_class'][c]:7d}   "
          f"{test_metrics['AP50_per_class'][c]:.3f}")
print("\nrecognition confusion matrix (rows = true class, columns = predicted):")
print("            " + " ".join(f"{c[:7]:>7}" for c in NAMES))
for c, row in zip(NAMES, conf_mat):
    print(f"  {c[:9]:<9} " + " ".join(f"{v:7d}" for v in row))
(OUT / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

# %% [markdown]
# ## 9. Predict, live inference and your own photos
#
# `predict(model, image)` takes a file path or a PIL image. It returns the boxes
# in the original image's pixels, plus the time spent in the classical and
# quantum stages.

# %%
def prepare_image(img):
    """PIL image -> letterboxed (1, 3, S, S) tensor, and the scale and offsets to undo."""
    s = cfg.img_size
    im, r = resize_long(img.convert("RGB"), s)
    dx, dy = (s - im.width) // 2, (s - im.height) // 2
    canvas = Image.new("RGB", (s, s), (114, 114, 114))
    canvas.paste(im, (dx, dy))
    return to_input(canvas)[None], r, dx, dy


def predict(model, img, conf=None):
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    x, r, dx, dy = prepare_image(img)
    t0 = time.perf_counter()
    cands = get_candidates(model, x)
    t1 = time.perf_counter()
    d = classify_candidates(model, cands)[0]
    t2 = time.perf_counter()
    keep = d["scores"] >= (cfg.conf if conf is None else conf)
    det = {"boxes": (d["boxes"][keep] - np.array([dx, dy, dx, dy])) / r,
           "scores": d["scores"][keep], "labels": d["labels"][keep]}
    return det, (t1 - t0, t2 - t1)


def show(img, det, ax=None, title=None):
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    keep = det["scores"] >= cfg.conf
    pic = draw(img.convert("RGB"), det["boxes"][keep], det["labels"][keep], det["scores"][keep])
    if ax is None:
        plt.figure(figsize=(8, 6))
        ax = plt.gca()
    ax.imshow(pic)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    return pic


fig, axes = plt.subplots(3, 4, figsize=(18, 12))
for ax, (path, label_path) in zip(axes.flat, test_set.items):
    det, _ = predict(best, path)
    truth = read_labels(label_path, (1, 1))[:, 0].astype(int)
    truth = truth[truth < K]
    classes, counts = np.unique(truth, return_counts=True)
    names = ", ".join(f"{cfg.classes[c]}×{n}" for c, n in zip(classes, counts))
    show(path, det, ax, f"truth: {names}")
plt.suptitle(f"predictions on unseen COCO val2017 photos (score ≥ {cfg.conf})")
plt.tight_layout()
plt.savefig(OUT / "test_predictions.png", dpi=100)
plt.show()

# %% [markdown]
# ### Live inference on every test photo
#
# Each photo goes through `predict` one at a time, as in a live stream: the
# classical stage, then the quantum stage. The accuracy is updated as it runs.
#
# **Presence accuracy** asks, for each photo and each class: is the class there,
# and did the model say so (score ≥ `conf`)? **Exact photos** are those where
# the set of predicted classes equals the true set.

# %%
live_dets, live_gts, thumbs, lat_c, lat_q = [], [], [], [], []
presence_hits, exact_hits = 0, 0
n_photos = len(test_set.items)
for i, (path, label_path) in enumerate(test_set.items):
    img = Image.open(path).convert("RGB")
    det, (tc, tq) = predict(best, img, conf=0.001)
    gt = read_labels(label_path, img.size)
    live_dets.append(det)
    live_gts.append(gt)
    lat_c.append(tc)
    lat_q.append(tq)
    shown = set(det["labels"][det["scores"] >= cfg.conf].tolist())
    true = set(gt[gt[:, 0] < K, 0].astype(int).tolist())
    presence_hits += sum((c in shown) == (c in true) for c in range(K))
    exact_hits += shown == true
    keep = det["scores"] >= cfg.conf
    thumb = draw(img, det["boxes"][keep], det["labels"][keep], det["scores"][keep])
    thumb.thumbnail((240, 240))
    thumbs.append(thumb)
    if (i + 1) % 10 == 0 or i + 1 == n_photos:
        run = compute_metrics(live_dets, live_gts)
        clear_output(wait=True)
        plt.figure(figsize=(7, 5.5))
        show(img, det, plt.gca(), f"live {i + 1}/{n_photos}: {path.name}")
        plt.show()
        print(f"{i + 1}/{n_photos} photos | running mAP50 {run['mAP50']:.3f} | "
              f"presence accuracy {presence_hits / ((i + 1) * K):.3f} | "
              f"{1 / (np.mean(lat_c) + np.mean(lat_q)):.1f} photos/s")

live = compute_metrics(live_dets, live_gts)
live.update({"photos": n_photos, "presence_accuracy": presence_hits / (n_photos * K),
             "exact_photo_accuracy": exact_hits / n_photos,
             "ms_classical": 1000 * float(np.mean(lat_c)),
             "ms_quantum": 1000 * float(np.mean(lat_q))})
print(f"\nLIVE INFERENCE on {n_photos} unseen photos ({DEVICE.type.upper()}):")
print(f"  mAP50 {live['mAP50']:.3f} | mAP50-95 {live['mAP50_95']:.3f} | "
      f"precision {live['precision']:.3f} | recall {live['recall']:.3f}")
print(f"  presence accuracy {live['presence_accuracy']:.3f} "
      f"({n_photos} photos × {K} classes)")
print(f"  exact photos      {live['exact_photo_accuracy']:.3f}")
print(f"  speed: classical {live['ms_classical']:.0f} ms + simulated quantum "
      f"{live['ms_quantum']:.0f} ms per photo")
print(f"  batched test in section 8 gave mAP50 {test_metrics['mAP50']:.3f}")
test_metrics["live"] = live
(OUT / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

# Contact sheet of all test photos with their predictions.
cols, cell = 10, 240
sheet = Image.new("RGB", (cols * cell, math.ceil(n_photos / cols) * cell), "white")
for k, t in enumerate(thumbs):
    sheet.paste(t, ((k % cols) * cell + (cell - t.width) // 2,
                    (k // cols) * cell + (cell - t.height) // 2))
sheet.save(OUT / "live_inference_all_photos.jpg", quality=85)
plt.figure(figsize=(18, 18 * sheet.height / sheet.width))
plt.imshow(sheet)
plt.axis("off")
plt.title(f"live inference on all {n_photos} test photos (score ≥ {cfg.conf})")
plt.show()

# %%
# Your own photos: a webcam snapshot (set USE_WEBCAM = True) or uploaded images (Colab).
USE_WEBCAM = False


def webcam_snapshot(filename="webcam.jpg"):
    from base64 import b64decode

    from google.colab.output import eval_js
    from IPython.display import Javascript, display
    display(Javascript("""
    async function snap() {
      const div = document.createElement('div');
      const btn = document.createElement('button'); btn.textContent = 'Capture';
      const video = document.createElement('video'); video.style.display = 'block';
      const stream = await navigator.mediaDevices.getUserMedia({video: true});
      document.body.appendChild(div); div.appendChild(video); div.appendChild(btn);
      video.srcObject = stream; await video.play();
      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
      await new Promise((resolve) => btn.onclick = resolve);
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth; canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      stream.getVideoTracks()[0].stop(); div.remove();
      return canvas.toDataURL('image/jpeg', 0.9);
    }"""))
    Path(filename).write_bytes(b64decode(eval_js("snap()").split(",")[1]))
    return filename


def report(name):
    det, _ = predict(best, name)
    show(name, det, title=f"{name}: {len(det['labels'])} objects")
    plt.show()
    for c, s, b in zip(det["labels"], det["scores"], det["boxes"]):
        print(f"  {cfg.classes[c]:<8} {s:.2f}  {np.round(b).astype(int).tolist()}")


if "google.colab" in sys.modules:
    from google.colab import files
    if USE_WEBCAM:
        report(webcam_snapshot())
    print("Upload photos with", ", ".join(cfg.classes), "(or cancel to skip):")
    for name in files.upload():
        report(name)

# %% [markdown]
# ## 10. Qiskit: rebuild the trained circuit and run it on a noisy IBM device model
#
# The trained PennyLane circuit is rebuilt gate by gate in Qiskit and checked
# against PennyLane. Then the top `hw_topk` candidate objects of the first
# `hw_images` test photos are classified three ways:
# * PennyLane exact simulation;
# * Qiskit on `FakeTorino`, a noisy local model of a 133-qubit IBM device;
# * a real IBM QPU, in section 11, if you gave an API key.
#
# All candidates go to a device as **one job**, with one row of parameter values
# per candidate.

# %%
def to_qiskit(weights, n):
    x = ParameterVector("x", n)
    qc = QuantumCircuit(n)
    for i in range(n):
        qc.ry(x[i], i)
    for layer in range(weights.shape[0]):
        for w in range(n):
            phi, theta, omega = (float(v) for v in weights[layer, w])
            qc.rz(phi, w)            # PennyLane Rot(φ, θ, ω) = RZ(ω) · RY(θ) · RZ(φ)
            qc.ry(theta, w)
            qc.rz(omega, w)
        for w in range(n - 1):
            qc.cx(w, w + 1)
    obs = [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=n) for i in range(n)]
    return qc, list(x), obs


def transpile_for(device_backend):
    isa = generate_preset_pass_manager(optimization_level=3, backend=device_backend).run(qk_circuit)
    used = isa.layout.final_index_layout()[:cfg.n_qubits]
    twoq = sum(v for k, v in isa.count_ops().items() if k in ("cz", "ecr", "cx"))
    print(f"{device_backend.name}: physical qubits {used}, depth {isa.depth()}, "
          f"two-qubit gates {twoq}")
    return isa, [o.apply_layout(isa.layout) for o in qk_obs]


def run_rows(estimator, isa, obs, angles):
    """One job: every row of `angles` is a parameter set; returns ⟨Z⟩ (rows, n_qubits)."""
    index = {p.name: k for k, p in enumerate(qk_inputs)}
    rows = np.array([[a[index[p.name]] for p in isa.parameters] for a in angles])[:, None, :]
    job = estimator.run([(isa, obs, rows)])
    return np.asarray(job.result()[0].data.evs), job


def subset_report(name, z):
    dets = classify_candidates(best, hw_cands, zvals=z)
    m = compute_metrics(dets, hw_gts)
    labels = np.concatenate([d["labels"] for d in dets])
    agree = float((labels == exact_labels).mean())
    err = float(np.abs(z - z_exact).mean())
    print(f"{name:<26} mAP50 {m['mAP50']:.3f} | class agrees with exact {agree:6.1%} | "
          f"mean |⟨Z⟩ − exact| {err:.3f}")
    return {"mAP50": m["mAP50"], "agreement": agree, "z_error": err}


quantum_results = {}
if cfg.quantum:
    q_weights = best.quantum.qlayer.weights.detach().cpu().numpy()
    qk_circuit, qk_inputs, qk_obs = to_qiskit(q_weights, cfg.n_qubits)
    print(qk_circuit.draw(fold=150))

    check = np.random.default_rng(0).uniform(-np.pi / 2, np.pi / 2, (8, cfg.n_qubits))
    z_pl = best.quantum.expvals(torch.tensor(check, dtype=torch.float32)).detach().numpy()
    z_qk = np.array([[Statevector(qk_circuit.assign_parameters(dict(zip(qk_inputs, a))))
                      .expectation_value(o).real for o in qk_obs] for a in check])
    print(f"Qiskit vs PennyLane: max |⟨Z⟩ difference| = {np.abs(z_pl - z_qk).max():.1e}")

    hw_subset = Subset(test_set, range(min(cfg.hw_images, len(test_set))))
    hw_cands, hw_gts = [], []
    for imgs, targets, _ in DataLoader(hw_subset, batch_size=cfg.batch_size, collate_fn=collate):
        hw_cands += get_candidates(best, imgs, max_det=cfg.hw_topk)
        hw_gts += [t.numpy() for t in targets]
    hw_angles = torch.cat([c["angles"] for c in hw_cands]).numpy().astype(float)
    print(f"{len(hw_subset)} photos -> {len(hw_angles)} candidate objects for the quantum stage")

    z_exact = best.quantum.expvals(torch.tensor(hw_angles, dtype=torch.float32))
    z_exact = z_exact.detach().numpy()
    exact_labels = np.concatenate([d["labels"] for d in
                                   classify_candidates(best, hw_cands, zvals=z_exact)])
    quantum_results["exact (PennyLane)"] = subset_report("exact (PennyLane)", z_exact)

    fake = FakeTorino()
    fake_isa, fake_obs = transpile_for(fake)
    noisy = AerEstimator.from_backend(fake)
    noisy.options.default_precision = 1 / math.sqrt(cfg.shots)
    z_noisy, _ = run_rows(noisy, fake_isa, fake_obs, hw_angles)
    quantum_results[f"noisy {fake.name}"] = subset_report(f"noisy {fake.name}", z_noisy)
else:
    print("cfg.quantum is False: there is no circuit to run on quantum devices.")

# %% [markdown]
# ## 11. Run the quantum stage on a real IBM quantum computer
#
# This runs automatically if you gave an API key in section 1b. It submits one
# job: every candidate object of the hardware subset, `shots` shots each. It
# checks your remaining QPU time and refuses to submit above `max_qpu_seconds`.
# It prints the job ID and the QPU seconds charged; results can be fetched again
# later from the job ID at no QPU cost.

# %%
def estimate_qpu_seconds(rows, shots):
    return 3.0 + rows * shots * 250e-6 * 1.3   # ~250 µs per shot, +30% for readout mitigation


if cfg.quantum and cfg.run_on_hardware:
    remaining = service.usage().get("usage_remaining_seconds")
    estimate = estimate_qpu_seconds(len(hw_angles), cfg.shots)
    if estimate > cfg.max_qpu_seconds or (remaining is not None and estimate > remaining):
        raise RuntimeError(f"estimated {estimate:.0f}s of QPU time is above the limit: "
                           "lower hw_images, hw_topk or shots")
    hw_isa, hw_obs = transpile_for(backend)
    hw_est = EstimatorV2(mode=backend)
    hw_est.options.default_shots = cfg.shots
    hw_est.options.resilience_level = 1        # readout-error mitigation
    print(f"submitting {len(hw_angles)} circuits × {cfg.shots} shots to {backend.name} "
          f"(≈ {estimate:.0f}s of QPU time); waiting in the queue ...")
    z_hw, job = run_rows(hw_est, hw_isa, hw_obs, hw_angles)
    print(f"job {job.job_id()} done; QPU time charged: {job.usage()}s")
    quantum_results[f"real {backend.name}"] = subset_report(f"real {backend.name}", z_hw)
    quantum_results["ibm_job"] = {"job_id": job.job_id(), "backend": backend.name,
                                  "qpu_seconds": job.usage()}
    np.savez(OUT / "hardware_results.npz", angles=hw_angles, exact=z_exact, noisy=z_noisy,
             hardware=z_hw)
elif cfg.quantum:
    print("Hardware run skipped: no API key was given in section 1b.")

if quantum_results:
    print(f"\nquantum stage on {len(hw_subset)} test photos ({len(hw_angles)} candidates):")
    for k, v in quantum_results.items():
        if "mAP50" in v:
            print(f"  {k:<26} mAP50 {v['mAP50']:.3f}   agreement with exact {v['agreement']:.1%}")
    (OUT / "quantum_results.json").write_text(json.dumps(quantum_results, indent=2, default=str))

# %% [markdown]
# ## 12. Export: `.pt`, ONNX and OpenQASM 3
#
# * `qyolo_best.pt`: the auto-saved best checkpoint. Reload it with `load_model`.
# * `qyolo_detector.onnx`: image → boxes, objectness and circuit angles at every
#   location.
# * `qyolo_quantum_head.onnx`: angles → probabilities of the 5 classes and
#   "other". After training the
#   circuit is a fixed unitary, so it is exported as an **exact PyTorch twin**
#   (the complex unitary as two real matrices), checked against PennyLane.
# * `quantum_circuit.qasm`: the trained circuit in OpenQASM 3.
#
# The cell then runs an **ONNX-only pipeline**, with ONNX Runtime and NumPy and
# no PyTorch or quantum library, on all test photos, and checks that it reaches
# the same accuracy.

# %%
class DetectorExport(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        boxes, obj, angles = self.m(x)
        return boxes, obj.sigmoid(), angles


class QuantumHeadTwin(nn.Module):
    """Exact twin of the trained circuit + read-out. RY encoding gives a real product state; the
    trained block is a fixed unitary U = Ur + i·Ui (PennyLane order: wire 0 = leftmost bit)."""

    def __init__(self, qc_module):
        super().__init__()
        n = qc_module.n
        w = qc_module.qlayer.weights.detach().cpu().numpy()
        U = qml.matrix(lambda: ansatz(w, n), wire_order=range(n))()
        k = torch.arange(2 ** n)
        bits = torch.stack([(k >> (n - 1 - i)) & 1 for i in range(n)], 1)
        self.register_buffer("Ur", torch.tensor(U.real, dtype=torch.float32))
        self.register_buffer("Ui", torch.tensor(U.imag, dtype=torch.float32))
        self.register_buffer("bits", bits.bool())
        self.register_buffer("zsign", (1 - 2 * bits).float())
        self.readout = qc_module.readout

    def forward(self, angles):
        c, s = torch.cos(angles / 2), torch.sin(angles / 2)
        amp = torch.where(self.bits, s[:, None, :], c[:, None, :]).prod(2)
        pr, pi = amp @ self.Ur.T, amp @ self.Ui.T
        return torch.softmax(self.readout((pr * pr + pi * pi) @ self.zsign), 1)


class ClassicalHead(nn.Module):
    def __init__(self, qc_module):
        super().__init__()
        self.q = qc_module

    def forward(self, angles):
        return torch.softmax(self.q(angles), 1)


export_dir = OUT / "export"
export_dir.mkdir(exist_ok=True)
best_cpu = QYOLO(pretrained=False)
best_cpu.load_state_dict(ckpt["model"])
best_cpu.eval()
head = (QuantumHeadTwin if cfg.quantum else ClassicalHead)(best_cpu.quantum).eval()
with torch.no_grad():
    probe = torch.empty(64, cfg.n_qubits).uniform_(-math.pi / 2, math.pi / 2)
    gap = (head(probe) - torch.softmax(best_cpu.quantum(probe), 1)).abs().max().item()
print(f"exported head vs PennyLane: max |probability difference| = {gap:.1e}")

S = cfg.img_size
torch.onnx.export(DetectorExport(best_cpu).eval(), (torch.zeros(1, 3, S, S),),
                  str(export_dir / "qyolo_detector.onnx"), input_names=["image"],
                  output_names=["boxes", "objectness", "angles"],
                  dynamic_shapes={"x": {0: torch.export.Dim("batch", max=64)}},
                  dynamo=True, external_data=False)
torch.onnx.export(head, (torch.zeros(4, cfg.n_qubits),),
                  str(export_dir / "qyolo_quantum_head.onnx"), input_names=["angles"], output_names=["probabilities"],
                  dynamic_shapes={"angles": {0: torch.export.Dim("n")}},
                  dynamo=True, external_data=False)
if cfg.quantum:
    (export_dir / "quantum_circuit.qasm").write_text(qiskit.qasm3.dumps(qk_circuit))
shutil.copy(OUT / "weights/best.pt", export_dir / "qyolo_best.pt")

det_sess = ort.InferenceSession(str(export_dir / "qyolo_detector.onnx"))
head_sess = ort.InferenceSession(str(export_dir / "qyolo_quantum_head.onnx"))


def nms_numpy(b, s, iou):
    order, keep = np.argsort(-s, kind="stable"), []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        lt, rb = np.maximum(b[i, :2], b[rest, :2]), np.minimum(b[i, 2:], b[rest, 2:])
        inter = np.prod(np.clip(rb - lt, 0, None), 1)
        union = np.prod(b[i, 2:] - b[i, :2]) + np.prod(b[rest, 2:] - b[rest, :2], 1) - inter
        order = rest[inter / (union + 1e-9) <= iou]
    return np.array(keep, dtype=int)


def onnx_detect(x, conf=0.001):
    """x: (B, 3, S, S) float32 -> list of dicts (boxes, scores, labels), like the PyTorch path."""
    boxes, obj, angles = det_sess.run(None, {"image": x})
    out = []
    for b in range(len(x)):
        idx = np.nonzero(obj[b] > conf)[0]
        idx = idx[np.argsort(-obj[b, idx], kind="stable")[:1000]]
        k = idx[nms_numpy(boxes[b, idx], obj[b, idx], cfg.nms_iou)[:cfg.max_det]]
        p = head_sess.run(None, {"angles": angles[b, k].astype(np.float32)})[0][:, :K]
        out.append({"boxes": boxes[b, k], "scores": obj[b, k] * p.max(1), "labels": p.argmax(1)})
    return out


onnx_dets = []
for imgs, _, _ in DataLoader(test_set, batch_size=cfg.batch_size, collate_fn=collate):
    onnx_dets += onnx_detect(imgs.numpy())
onnx_metrics = compute_metrics(onnx_dets, test_gts)
print(f"test mAP50: PyTorch {test_metrics['mAP50']:.3f} | ONNX Runtime {onnx_metrics['mAP50']:.3f}"
      f"   (mAP50-95 {test_metrics['mAP50_95']:.3f} vs {onnx_metrics['mAP50_95']:.3f})")

summary = {
    "config": asdict(cfg), "best_epoch": ckpt["epoch"], "test": test_metrics,
    "onnx_test_mAP50": onnx_metrics["mAP50"], "quantum": quantum_results,
    "onnx_io": {
        "detector": "image (B,3,S,S) float32: BGR, 0-255, long side resized to S and centred "
                    "on an S×S canvas of grey 114 -> boxes (B,A,4) xyxy pixels, "
                    "objectness (B,A), angles (B,A,n)",
        "quantum_head": "angles (N,n) -> probabilities (N,K+1): the named classes, then other",
        "classes": NAMES,
        "postprocess": "objectness > conf, NMS(IoU 0.6) on objectness, label = argmax of the "
                       "first K probabilities, score = objectness × that probability"}}
(export_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
for f in ("results.csv", "training_curves.png", "test_predictions.png",
          "live_inference_all_photos.jpg"):
    if (OUT / f).exists():
        shutil.copy(OUT / f, export_dir / f)
archive = shutil.make_archive(str(OUT / "qyolo_export"), "zip", export_dir)
for f in sorted(export_dir.iterdir()):
    print(f"  {f.name:<32} {f.stat().st_size / 1e6:7.2f} MB")
if "google.colab" in sys.modules:
    from google.colab import files
    files.download(archive)
else:
    print("archive:", archive)

# %% [markdown]
# ## 13. Next experiments
#
# * **Quantum vs classical**: untick `USE_QUANTUM` and run again. Compare the
#   test mAP50 and the recognition accuracy; the circuit and its classical
#   stand-in have the same width.
# * **Circuit size**: `n_qubits` 4, 6 or 8, and `q_layers` 1 to 5.
# * **Classes**: change `classes` in `Config` to any COCO class names.
# * **Model size**: `MODEL = "yolox_l"` or `"yolox_x"` for more accuracy, `"yolox_s"`
#   for speed.
# * **Pretraining**: set `pretrained = False` to see how much the COCO-pretrained
#   weights contribute when only 102 training images are available.
# * **Hardware**: compare `resilience_level` 0, 1 and 2 in section 11 on the
#   same candidates, and keep each job ID.
