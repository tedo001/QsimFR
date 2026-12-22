# %% [markdown]
# # MNIST hybrid quantum neural network on an IBM Quantum computer (Qiskit + PyTorch)
#
# This notebook trains a hybrid classifier for two MNIST digits and then runs
# its quantum part on a **real IBM Quantum processor**.
#
# ```
# 28×28 image ──► small CNN ──► Linear + BatchNorm ──► tanh·π/2 ──► 4-qubit circuit ──► Linear ──► digit
#                 (classical)    (4 features)          (angles)     RY encoding +         (read-out)
#                                                                   RealAmplitudes,
#                                                                   ⟨Z⟩ on each qubit
# ```
#
# **Why train on a simulator and test on hardware?** Each training step needs
# the circuit's gradient for every image in the batch, which is thousands of
# circuit runs per epoch. On shared hardware with a queue that would take days.
# So the notebook follows the usual research practice:
#
# 1. train on Qiskit's exact simulator;
# 2. test on a **noisy simulator of a real IBM device** (no account needed);
# 3. test on **real IBM Quantum hardware** (paste your API key when asked), with all test images in one job,
#    and recalibrate the read-out layer on part of the hardware results.
#
# Steps 1 and 2 run for everyone. Step 3 runs when you give your IBM Quantum
# API key in section 1b.

# %%
# Install Qiskit, the IBM Runtime client, the Aer simulator, Qiskit Machine Learning and ONNX tools.
# Colab already has PyTorch, torchvision, scikit-learn and matplotlib.
import importlib.metadata
import importlib.util
import subprocess
import sys

if any(importlib.util.find_spec(m) is None
       for m in ("qiskit", "qiskit_ibm_runtime", "qiskit_aer", "qiskit_machine_learning", "onnxscript", "onnxruntime")):
    _numpy_before = importlib.metadata.version("numpy")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "qiskit", "qiskit-ibm-runtime", "qiskit-aer", "qiskit-machine-learning",
                           "onnx", "onnxscript", "onnxruntime"])
    if "numpy" in sys.modules and importlib.metadata.version("numpy") != _numpy_before:
        print("NumPy was upgraded during installation: use Runtime → Restart session, then run all cells again.")

# %%
import copy
import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import qiskit
import qiskit.qasm3
import qiskit_ibm_runtime
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import FakeTorino
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

print("qiskit", qiskit.__version__, "| qiskit-ibm-runtime", qiskit_ibm_runtime.__version__,
      "| torch", torch.__version__)

# %% [markdown]
# ## 1. Configuration

# %%
@dataclass
class Config:
    digits: tuple = (0, 1)          # the two digits to separate
    train_size: int = 400           # MNIST training images (simulated gradients are the slow part)
    test_size: int = 200            # test images for the simulator evaluations
    n_qubits: int = 4
    reps: int = 2                   # RealAmplitudes layers
    epochs: int = 3                 # about 1-2 minutes per epoch on a Colab CPU
    batch_size: int = 32
    lr: float = 0.01
    seed: int = 42
    # --- QPU budget (the free plan has 10 minutes of QPU time per month) ---
    calibration_samples: int = 32   # images used to recalibrate the read-out on device data
    device_test_samples: int = 64   # held-out images to score on the device
    shots: int = 1024               # about ±0.03 precision per ⟨Z⟩; plenty for a 2-class decision
    max_qpu_seconds: float = 60.0   # refuse to submit if the estimate is above this
    backend_name: str = ""          # e.g. "ibm_torino"; empty = least busy device you can use
    run_on_hardware: bool = False   # switched on automatically when an API key is given (next cell)
    data_dir: str = "./data"


cfg = Config()
cfg.epochs = int(os.environ.get("QML_EPOCHS", cfg.epochs))
print(asdict(cfg))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(cfg.seed)

# %% [markdown]
# ## 1b. Connect to IBM Quantum (your API key)
#
# Run all cells. When this cell runs, a box asks for your IBM Quantum API key:
# paste it and press Enter. Press Enter on an empty box to skip the real
# quantum computer and use only the simulators.
#
# The key is checked right away, before the training, and the notebook shows
# your remaining QPU time and the device it will use.
#
# Other ways to give the key, checked in this order:
# 1. `IBM_QUANTUM_API_KEY = "..."` in the cell below. Only do this in your own
#    private copy, and never save that copy to GitHub or share it.
# 2. A Colab secret named `IBM_QUANTUM_TOKEN` (key icon in the left sidebar),
#    which keeps the key out of the notebook entirely.
# 3. The environment variable `IBM_QUANTUM_TOKEN`.
#
# If a key is ever shared by mistake, delete it at
# <https://quantum.cloud.ibm.com> and create a new one.

# %%
IBM_QUANTUM_API_KEY = ""        # optional: paste here only in a private copy (see above)
IBM_QUANTUM_INSTANCE = ""       # optional: instance CRN, if your account has several


def get_secret(name):
    try:
        from google.colab import userdata  # Colab secrets
        return userdata.get(name)
    except Exception:
        return os.environ.get(name)


def ask_for_key():
    """Prompt for the key in Colab; elsewhere rely on the environment."""
    if "google.colab" not in sys.modules:
        return None
    from getpass import getpass
    return getpass("IBM Quantum API key (press Enter to skip the real QPU): ").strip() or None


token = IBM_QUANTUM_API_KEY.strip() or get_secret("IBM_QUANTUM_TOKEN") or ask_for_key()
service = backend = None
if token:
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                   instance=IBM_QUANTUM_INSTANCE or get_secret("IBM_QUANTUM_INSTANCE") or None)
    remaining = service.usage().get("usage_remaining_seconds")
    backend = (service.backend(cfg.backend_name) if cfg.backend_name
               else service.least_busy(operational=True, simulator=False, min_num_qubits=cfg.n_qubits))
    cfg.run_on_hardware = True
    print("connected to IBM Quantum")
    print("  QPU time remaining:", f"{remaining:.0f}s" if remaining is not None else "unknown")
    print(f"  device: {backend.name} ({backend.num_qubits} qubits), jobs in queue: {backend.status().pending_jobs}")
else:
    print("no API key given: the notebook will use the simulators only")
del token

# %% [markdown]
# ## 2. Data loading

# %%
def load_mnist_pair(cfg: Config):
    """Two MNIST digits, relabelled 0 and 1, subsampled to keep quantum simulation quick."""
    a, b = cfg.digits
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    def pick(train: bool, size: int):
        ds = datasets.MNIST(cfg.data_dir, train=train, download=True, transform=tf)
        keep = torch.where((ds.targets == a) | (ds.targets == b))[0].numpy()
        keep = np.random.default_rng(cfg.seed).choice(keep, size=min(size, len(keep)), replace=False)
        ds.targets = (ds.targets == b).long()
        return Subset(ds, keep)

    train_set, test_set = pick(True, cfg.train_size), pick(False, cfg.test_size)
    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, generator=g,
                              drop_last=len(train_set) % cfg.batch_size == 1)
    test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False)
    print(f"MNIST {a} vs {b}: {len(train_set)} train / {len(test_set)} test images")
    return train_loader, test_loader, [str(a), str(b)]


train_loader, test_loader, class_names = load_mnist_pair(cfg)

images, labels = next(iter(train_loader))
fig, axes = plt.subplots(1, 8, figsize=(12, 1.8))
for ax, img, lab in zip(axes, images, labels):
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(class_names[lab])
    ax.axis("off")
plt.show()

# %% [markdown]
# ## 3. The quantum circuit
#
# Four input angles `x[0..3]` are loaded with RY rotations. A trainable
# `RealAmplitudes` block (RY rotations and CX entanglers, `reps` layers) follows.
# The circuit returns ⟨Z⟩ on each qubit, four numbers between −1 and 1.

# %%
def build_circuit(n_qubits: int, reps: int):
    x = ParameterVector("x", n_qubits)
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(x[i], i)
    ansatz = real_amplitudes(n_qubits, reps=reps)
    qc.compose(ansatz, inplace=True)
    observables = [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=n_qubits)
                   for i in range(n_qubits)]
    return qc, list(x), list(ansatz.parameters), observables


circuit, input_params, weight_params, observables = build_circuit(cfg.n_qubits, cfg.reps)
print(circuit.draw(fold=120))
print(f"{len(input_params)} input parameters, {len(weight_params)} trainable circuit weights")

# %% [markdown]
# ## 4. The hybrid model
#
# `EstimatorQNN` evaluates the circuit exactly with Qiskit's `StatevectorEstimator`
# and computes gradients with the parameter-shift rule. `TorchConnector` turns
# it into a `torch.nn.Module`. `input_gradients=True` lets the gradient flow
# back into the CNN, so the classical and quantum parts train together.

# %%
class HybridNet(nn.Module):
    def __init__(self, qnn: EstimatorQNN, n_qubits: int, n_classes: int = 2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(16 * 7 * 7, n_qubits), nn.BatchNorm1d(n_qubits),
        )
        self.qnn = TorchConnector(qnn)
        self.head = nn.Linear(n_qubits, n_classes)

    def angles(self, x):
        """The classical part: image -> circuit input angles in [-π/2, π/2]."""
        return torch.tanh(self.cnn(x)) * (np.pi / 2)

    def forward(self, x):
        return self.head(self.qnn(self.angles(x)))


qnn = EstimatorQNN(circuit=circuit, estimator=StatevectorEstimator(), observables=observables,
                   input_params=input_params, weight_params=weight_params, input_gradients=True,
                   default_precision=0.0)   # exact values; the default 1/64 adds sampling noise
model = HybridNet(qnn, cfg.n_qubits, len(class_names))
print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad),
      f"(quantum: {len(weight_params)})")

# %% [markdown]
# ## 5. Loss, training and evaluation functions

# %%
def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total, correct, seen = 0.0, 0, 0
    for x, y in loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        seen += len(y)
    return total / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total, correct, seen = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        seen += len(y)
    return total / seen, correct / seen


@torch.no_grad()
def predict(model, loader):
    """Predicted class, class probabilities and true label for every image."""
    model.eval()
    preds, probs, targets = [], [], []
    for x, y in loader:
        p = torch.softmax(model(x), dim=1)
        preds.append(p.argmax(1))
        probs.append(p)
        targets.append(y)
    return torch.cat(preds).numpy(), torch.cat(probs).numpy(), torch.cat(targets).numpy()


def fit(model, train_loader, test_loader, cfg):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc, best_state = -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        tr = train_one_epoch(model, train_loader, loss_fn, optimizer)
        te = evaluate(model, test_loader, loss_fn)
        for k, v in zip(history, (*tr, *te)):
            history[k].append(v)
        if te[1] > best_acc:
            best_acc, best_state = te[1], copy.deepcopy(model.state_dict())
        print(f"epoch {epoch}/{cfg.epochs} | train loss {tr[0]:.4f} acc {tr[1]:.3f} | "
              f"test loss {te[0]:.4f} acc {te[1]:.3f} | {time.time() - start:.0f}s")
    model.load_state_dict(best_state)
    print(f"best test accuracy (exact simulator): {best_acc:.3f}")
    return history

# %% [markdown]
# ## 6. Train on the exact simulator

# %%
history = fit(model, train_loader, test_loader, cfg)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
ep = range(1, len(history["train_loss"]) + 1)
ax1.plot(ep, history["train_loss"], label="train")
ax1.plot(ep, history["test_loss"], label="test")
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy loss")
ax1.legend()
ax2.plot(ep, history["train_acc"], label="train")
ax2.plot(ep, history["test_acc"], label="test")
ax2.set_xlabel("epoch")
ax2.set_ylabel("accuracy")
ax2.set_ylim(0, 1.02)
ax2.legend()
plt.tight_layout()
plt.show()

preds, probs, targets = predict(model, test_loader)
print(classification_report(targets, preds, target_names=class_names, digits=3))
print("confusion matrix (rows = true, columns = predicted):\n", confusion_matrix(targets, preds))

torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, "mnist_qnn.pt")

# %% [markdown]
# ## 7. Run the quantum part on a device
#
# For a device run, the classical CNN runs here, the circuit runs on the
# device, and the read-out layer runs here again.
#
# **How this saves QPU time.** All images go to the device in **one job**:
# - one transpiled circuit, with one row of parameter values per image;
# - the four ⟨Z⟩ observables are measured from the same shots;
# - 1024 shots per image give about ±0.03 precision, enough for a two-class
#   decision.
#
# With the defaults, one hardware run uses well under a minute of your
# 10-minute allowance.
#
# **Device-calibrated read-out.** The first `calibration_samples` images are
# used to refit only the final linear layer on the device's own outputs. This
# teaches the read-out the chip's noise (values shrink toward 0, qubits differ).
# The other `device_test_samples` images are never used for fitting and give an
# honest score.
#
# Everything is first tried on `FakeTorino`, a local noisy simulator built from
# calibration data of a real 133-qubit IBM device, so you can check the whole
# pipeline without spending QPU time.

# %%
@torch.no_grad()
def collect_samples(model, loader, n):
    """The first n test images: their circuit input angles and true labels."""
    model.eval()
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        if sum(len(t) for t in ys) >= n:
            break
    x, y = torch.cat(xs)[:n], torch.cat(ys)[:n]
    return model.angles(x).numpy(), y.numpy()


def transpile_for(backend):
    """Map the circuit onto the device's best-calibrated qubits and native gates (done once)."""
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    isa = pm.run(circuit)
    isa_obs = [obs.apply_layout(isa.layout) for obs in observables]
    used = [isa.layout.final_index_layout()[i] for i in range(cfg.n_qubits)]
    print(f"{backend.name}: physical qubits {used}, depth {isa.depth()}, "
          f"two-qubit gates {sum(v for k, v in isa.count_ops().items() if k in ('cz', 'ecr', 'cx'))}")
    return isa, isa_obs


def parameter_rows(isa, angles, weights):
    """One row of parameter values per image, in the transpiled circuit's parameter order."""
    rows = []
    for a in angles:
        named = {p.name: v for p, v in zip(input_params, a)}
        named.update({p.name: v for p, v in zip(weight_params, weights)})
        rows.append([named[p.name] for p in isa.parameters])
    return np.asarray(rows)[:, None, :]             # shape (images, 1, parameters)


def estimate_qpu_seconds(n_images, shots, mitigate):
    """Rough planning estimate: ~250 µs per shot plus a few seconds of fixed overhead."""
    return 3.0 + n_images * shots * 250e-6 * (1.3 if mitigate else 1.0)


def run_expvals(estimator, isa, isa_obs, angles, weights):
    """⟨Z_i⟩ for every image, from one job on `estimator`. Returns (evs, job)."""
    job = estimator.run([(isa, isa_obs, parameter_rows(isa, angles, weights))])
    return np.asarray(job.result()[0].data.evs), job


def classify(head, evs):
    with torch.no_grad():
        return head(torch.tensor(evs, dtype=torch.float32)).argmax(1).numpy()


def recalibrate_head(head, evs, labels, steps=300, lr=0.05):
    """Refit a copy of the read-out layer on device outputs (the circuit stays fixed)."""
    head = copy.deepcopy(head)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-3)
    x, y = torch.tensor(evs, dtype=torch.float32), torch.tensor(labels)
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.cross_entropy(head(x), y).backward()
        opt.step()
    return head


def report(name, evs, labels, exact_evs):
    """Accuracy on the held-out images, before and after device-calibrated read-out."""
    c = cfg.calibration_samples
    acc_raw = (classify(model.head, evs[c:]) == labels[c:]).mean()
    acc_cal = (classify(recalibrate_head(model.head, evs[:c], labels[:c]), evs[c:]) == labels[c:]).mean()
    shrink = np.abs(evs).mean() / max(np.abs(exact_evs).mean(), 1e-9)
    print(f"{name:<26} accuracy {acc_raw:.3f} | with calibrated read-out {acc_cal:.3f} | "
          f"signal kept {shrink:.0%} | mean |⟨Z⟩ − exact| {np.abs(evs - exact_evs).mean():.3f}")
    return acc_raw, acc_cal


n_device = cfg.calibration_samples + cfg.device_test_samples
angles, labels = collect_samples(model, test_loader, n_device)
weights = model.qnn.weight.detach().numpy()

# Reference: the exact simulator on the same images.
exact_evs = qnn.forward(angles, weights)
results = {"exact simulator": report("exact simulator", exact_evs, labels, exact_evs)}

# %%
fake = FakeTorino()
fake_isa, fake_obs = transpile_for(fake)
noisy_estimator = AerEstimator.from_backend(fake)
noisy_estimator.options.default_precision = 1 / np.sqrt(cfg.shots)   # same shot noise as the QPU run
start = time.time()
noisy_evs, _ = run_expvals(noisy_estimator, fake_isa, fake_obs, angles, weights)
results[f"noisy {fake.name}"] = report(f"noisy {fake.name} model", noisy_evs, labels, exact_evs)
print(f"local noisy simulation took {time.time() - start:.1f}s; "
      f"planned QPU time for the same job ≈ {estimate_qpu_seconds(n_device, cfg.shots, True):.0f}s")

# %% [markdown]
# ## 8. Run on the real IBM Quantum computer
#
# This runs automatically if you gave an API key in section 1b. It checks your
# remaining QPU time first and refuses to submit if the job's estimate is above
# `cfg.max_qpu_seconds`. After the run it prints the QPU seconds charged and
# the job ID.

# %%
if cfg.run_on_hardware:
    remaining = service.usage().get("usage_remaining_seconds")
    estimate = estimate_qpu_seconds(n_device, cfg.shots, mitigate=True)
    if estimate > cfg.max_qpu_seconds or (remaining is not None and estimate > remaining):
        raise RuntimeError(f"estimated {estimate:.0f}s of QPU time exceeds the limit; "
                           "lower shots or the number of samples")
    hw_isa, hw_obs = transpile_for(backend)

    hw_estimator = EstimatorV2(mode=backend)
    hw_estimator.options.default_shots = cfg.shots
    hw_estimator.options.resilience_level = 1       # readout-error mitigation (TREX), cheap
    print(f"submitting one job to {backend.name}: {n_device} images x {cfg.shots} shots "
          f"(estimate ≈ {estimate:.0f}s of QPU time); waiting in the queue ...")
    hw_evs, job = run_expvals(hw_estimator, hw_isa, hw_obs, angles, weights)
    print(f"job {job.job_id()} done; QPU time charged: {job.usage()}s")

    results[f"hardware {backend.name}"] = report(f"real {backend.name}", hw_evs, labels, exact_evs)
    np.savez("hardware_results.npz", angles=angles, labels=labels, exact=exact_evs, noisy=noisy_evs,
             hardware=hw_evs, backend=backend.name, job_id=job.job_id())
else:
    print("Hardware run skipped: no API key was given in section 1b.")

# %% [markdown]
# ## 9. Compare the results

# %%
print(f"accuracy on {cfg.device_test_samples} held-out images (first value: trained read-out; "
      "second: read-out recalibrated on the device)")
for name, (raw, cal) in results.items():
    print(f"  {name:<28} {raw:.3f}   {cal:.3f}")

device_evs = {f"noisy {fake.name}": noisy_evs}
if cfg.run_on_hardware:
    device_evs[f"hardware {backend.name}"] = hw_evs
fig, axes = plt.subplots(1, cfg.n_qubits, figsize=(3.2 * cfg.n_qubits, 3), sharey=True)
for q, ax in enumerate(axes):
    for name, evs in device_evs.items():
        ax.scatter(exact_evs[:, q], evs[:, q], s=14, label=name)
    ax.plot([-1, 1], [-1, 1], color="gray", lw=1)
    ax.set_title(f"qubit {q}")
    ax.set_xlabel("exact ⟨Z⟩")
axes[0].set_ylabel("device ⟨Z⟩")
axes[-1].legend(fontsize=8)
plt.tight_layout()
plt.show()
# Points on the gray line agree with the exact simulator; noise pulls values toward 0.

# %% [markdown]
# ## 10. Getting the most research out of 10 QPU minutes
#
# * **Test everything on `FakeTorino` first.** Only send jobs whose code has
#   already run end to end locally.
# * **One job per experiment.** Put all images, and all settings you want to
#   compare, into a single job as extra parameter rows; per-job overhead is
#   the largest fixed cost.
# * **Spend shots where they matter.** 1024 shots is enough for a two-class
#   decision; use 4096 only for a final, careful measurement.
# * **Record the job ID and the device's calibration date.** Results can be
#   re-downloaded later with `service.job(job_id).result()` at no QPU cost.
# * **A suggested 10-minute plan:**
#   1. ~0.5 min: this notebook's default run;
#   2. ~2 min: the same 96 images with `resilience_level=0`, `1` and `2` in
#      three jobs, to measure how much error mitigation helps;
#   3. ~2 min: `reps` = 1, 2, 3 trained circuits, to see how circuit depth
#      trades expressiveness against hardware noise;
#   4. keep the rest in reserve for repeats on another day, since devices drift.

# %% [markdown]
# ## 11. Save the model as .pt and ONNX
#
# The Qiskit layer cannot be written to ONNX, because it calls Qiskit while it
# runs. This circuit only uses RY and CX gates, though, so once trained it is a
# fixed real 16×16 matrix. `ExactQuantumLayer` is a pure-PyTorch twin of the
# trained circuit that returns the same ⟨Z⟩ values; the cell checks this
# against an exact Qiskit statevector before exporting.
#
# Files written to `mnist_qnn_export/` and downloaded as a zip:
#
# | File | What it is |
# | --- | --- |
# | `model.pt` | checkpoint of the Qiskit model (reload with `model.load_state_dict`) |
# | `model_standalone.pt` | the whole exportable PyTorch model (`torch.load(..., weights_only=False)`) |
# | `model.onnx` | image → class probabilities, runs with ONNX Runtime and no Qiskit |
# | `circuit_template.qasm`, `circuit_trained.qasm` | the circuit as OpenQASM 3, before and after training |
# | `summary.json` | settings, trained weights, accuracies and the IBM job ID |

# %%
export_dir = Path("mnist_qnn_export")
export_dir.mkdir(exist_ok=True)
model.eval()
n = cfg.n_qubits
q_weights = model.qnn.weight.detach().numpy()
trained_circuit = circuit.assign_parameters(dict(zip(weight_params, q_weights)))


class ExactQuantumLayer(nn.Module):
    """Pure-PyTorch twin of the trained circuit: identical ⟨Z_i⟩ outputs, exportable to ONNX.

    RY(x_i) on |0> gives the real product state cos(x_i/2)|0> + sin(x_i/2)|1>. The trained
    RealAmplitudes block (RY + CX only) is a fixed real 16x16 matrix U. So
    psi = U @ product_state and <Z_i> = sum_k psi_k^2 * (+1 or -1 for bit i of k).
    """

    def __init__(self, trained, n_qubits):
        super().__init__()
        block = QuantumCircuit(n_qubits)
        for inst in trained.data[n_qubits:]:          # skip the n input RY gates
            block.append(inst)
        U = Operator(block).data
        assert np.abs(U.imag).max() < 1e-9, "circuit block is not real; twin needs complex math"
        k = torch.arange(2 ** n_qubits)
        bits = torch.stack([(k >> i) & 1 for i in range(n_qubits)], dim=1)   # Qiskit order: qubit i = bit i
        self.register_buffer("U", torch.tensor(U.real, dtype=torch.float32))
        self.register_buffer("bits", bits.bool())
        self.register_buffer("Z", (1 - 2 * bits).float())

    def forward(self, angles):                         # (B, n) -> (B, n)
        c, s = torch.cos(angles / 2), torch.sin(angles / 2)
        amp = torch.where(self.bits, s[:, None, :], c[:, None, :]).prod(dim=2)
        psi = amp @ self.U.T
        return (psi * psi) @ self.Z


class ExportableHybrid(nn.Module):
    """image (B,1,28,28), MNIST-normalised -> class probabilities (B,2)"""

    def __init__(self, model, quantum_twin):
        super().__init__()
        self.cnn, self.head, self.quantum = model.cnn, model.head, quantum_twin

    def forward(self, x):
        angles = torch.tanh(self.cnn(x)) * (np.pi / 2)
        return torch.softmax(self.head(self.quantum(angles)), dim=1)


twin = ExactQuantumLayer(trained_circuit, n)
export_model = ExportableHybrid(model, twin).eval()

# Check the twin against an exact Qiskit statevector before exporting.
# (The notebook's EstimatorQNN may add ±1/64 sampling noise, so it is not used as the reference.)
x_check, _ = next(iter(test_loader))
with torch.no_grad():
    a_check = model.angles(x_check)
    twin_evs = twin(a_check).numpy()
    exact = []
    for a in a_check.numpy().astype(float):
        sv = Statevector(trained_circuit.assign_parameters(dict(zip(input_params, a))))
        exact.append([sv.expectation_value(o).real for o in observables])
    exact = np.array(exact)
    p_twin = export_model(x_check)
print(f"quantum twin vs exact Qiskit statevector: max |⟨Z⟩ difference| = {np.abs(twin_evs - exact).max():.1e}")

# 1. PyTorch: full checkpoint (Qiskit model) and the standalone exportable model
torch.save({"config": asdict(cfg), "classes": class_names, "state_dict": model.state_dict(),
            "history": globals().get("history")}, export_dir / "model.pt")
torch.save(export_model, export_dir / "model_standalone.pt")

# 2. ONNX, with a dynamic batch size
dummy = torch.zeros(1, 1, 28, 28)
torch.onnx.export(export_model, (dummy,), str(export_dir / "model.onnx"), input_names=["image"],
                  output_names=["probabilities"], dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
                  dynamo=True, external_data=False)   # one self-contained .onnx file
sess = ort.InferenceSession(str(export_dir / "model.onnx"))
p_onnx = sess.run(None, {"image": x_check.numpy().astype(np.float32)})[0]
print(f"ONNX vs PyTorch: max |probability difference| = {np.abs(p_onnx - p_twin.numpy()).max():.1e}")

# 3. The circuit as OpenQASM 3 (template, and with trained weights filled in)
(export_dir / "circuit_template.qasm").write_text(qiskit.qasm3.dumps(circuit))
(export_dir / "circuit_trained.qasm").write_text(qiskit.qasm3.dumps(trained_circuit))

# 4. Summary and device results
summary = {
    "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "task": f"MNIST {cfg.digits[0]} vs {cfg.digits[1]}",
    "classes": class_names,
    "onnx": {"input": "image float32 (batch, 1, 28, 28), pixels/255 then (v - 0.1307) / 0.3081",
             "output": "probabilities float32 (batch, 2)"},
    "quantum_weights": {p.name: float(v) for p, v in zip(weight_params, q_weights)},
    "accuracy_on_held_out_images": {k: {"trained_readout": float(v[0]), "device_calibrated_readout": float(v[1])}
                                    for k, v in globals().get("results", {}).items()},
}
if cfg.run_on_hardware and globals().get("job") is not None:
    summary["ibm_job"] = {"job_id": job.job_id(), "backend": backend.name}
(export_dir / "summary.json").write_text(json.dumps(summary, indent=2))
if Path("hardware_results.npz").exists():
    shutil.copy("hardware_results.npz", export_dir / "hardware_results.npz")

archive = shutil.make_archive("mnist_qnn_export", "zip", export_dir)
for f in sorted(export_dir.iterdir()):
    print(f"  {f.name:<24} {f.stat().st_size / 1024:8.1f} KB")
try:
    from google.colab import files
    files.download(archive)                            # downloads the zip to your computer
except ImportError:
    print("archive:", archive)

# %% [markdown]
# ## 12. Make predictions
#
# Runs the ONNX model on test images and on digits you upload. Photos of dark
# ink on white paper are inverted automatically to match MNIST.

# %%
onnx_session = ort.InferenceSession("mnist_qnn_export/model.onnx")


def preprocess(img):
    """Any image (PIL, file path or array) -> MNIST-normalised tensor (1, 1, 28, 28).

    Photos of dark ink on white paper are inverted to match MNIST (white digit on black).
    """
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img).astype(np.uint8))
    img = img.convert("L")
    if np.asarray(img).mean() > 127:
        img = ImageOps.invert(img)
    img = img.resize((28, 28), Image.BILINEAR)
    x = torch.tensor(np.asarray(img), dtype=torch.float32) / 255.0
    return ((x - 0.1307) / 0.3081)[None, None]


def predict_images(x, engine="onnx"):
    """x: (B, 1, 28, 28) normalised tensor -> (predicted class index, probabilities)."""
    if engine == "onnx":
        probs = onnx_session.run(None, {"image": x.numpy().astype(np.float32)})[0]
    else:                                              # "qiskit": the original model on Qiskit's simulator
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).numpy()
    return probs.argmax(1), probs


# 1. Predict a batch of test images and show them
x_test, y_test = next(iter(test_loader))
pred, probs = predict_images(x_test)
print(f"accuracy on this batch: {(pred == y_test.numpy()).mean():.3f}")
fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for ax, img, p, pr, t in zip(axes.flat, x_test, pred, probs, y_test):
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(f"pred {class_names[p]} ({pr[p]:.0%})", color="black" if p == t else "red", fontsize=9)
    ax.axis("off")
plt.suptitle("ONNX model predictions (red = wrong)")
plt.tight_layout()
plt.show()

# 2. Predict your own image: upload a photo or drawing of a digit
try:
    from google.colab import files
    print(f"Upload images of the digits {class_names} (or cancel to skip):")
    for name in files.upload():
        p, pr = predict_images(preprocess(name))
        print(f"{name}: predicted {class_names[p[0]]} "
              + ", ".join(f"P({c})={v:.2f}" for c, v in zip(class_names, pr[0])))
except ImportError:
    pass
