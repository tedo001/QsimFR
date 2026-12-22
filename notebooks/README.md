# Hybrid quantum machine learning notebooks

Two Google Colab notebooks:

| Notebook | What it does | Open |
| --- | --- | --- |
| `hybrid_qml_pennylane.ipynb` | PyTorch + PennyLane hybrid classifier on COCO128, MNIST or breast cancer, simulated | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/QsimFR/blob/tedo/notebooks/hybrid_qml_pennylane.ipynb) |
| `mnist_qnn_ibm_quantum.ipynb` | Qiskit + PyTorch MNIST classifier, trained on a simulator and tested on an IBM Quantum computer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/QsimFR/blob/tedo/notebooks/mnist_qnn_ibm_quantum.ipynb) |

## 1. PennyLane hybrid classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/QsimFR/blob/tedo/notebooks/hybrid_qml_pennylane.ipynb)

`hybrid_qml_pennylane.ipynb` trains a **hybrid quantum–classical classifier**
with PyTorch and PennyLane. A classical network extracts features, and a
simulated quantum circuit makes the final prediction:

```
input ─► classical backbone ─► Linear + BatchNorm ─► tanh·π/2 ─► quantum circuit ─► Linear ─► class
         ResNet18 / CNN / MLP    (n_qubits features)   (angles)    AngleEmbedding +
                                                                   StronglyEntanglingLayers,
                                                                   ⟨Z⟩ on every qubit
```

The same code is also a plain Python script,
[`hybrid_qml_pennylane.py`](hybrid_qml_pennylane.py).

### Datasets

All three are open datasets that download automatically.

| `dataset` | Task | Classical part | Validation accuracy* |
| --- | --- | --- | --- |
| `coco128` | Does the photo contain a person? 128 COCO images, labels from the YOLO annotation files | pretrained ResNet18, frozen | 0.81 (26 images) |
| `mnist` | Tell two handwritten digits apart (default 3 vs 5, 1000 training images) | small CNN | 0.99 after 5 epochs |
| `breast_cancer` | Malignant or benign tumour from 30 measurements | small MLP | 0.97 |

\*Best validation accuracy from one CPU run each, with 4 qubits, 3 circuit
layers and seed 42. Expect small differences on your own run, especially for
COCO128 with only 26 validation images.

### Run it on Colab

1. Click **Open in Colab** above.
2. Optional: **Runtime → Change runtime type → T4 GPU** speeds up the
   classical part. The quantum circuit is simulated on the CPU either way.
3. In the **Configuration** cell, choose `dataset` and adjust settings.
4. **Runtime → Run all.**

The first cell installs PennyLane. Colab already includes PyTorch,
torchvision, scikit-learn and matplotlib.

### What the notebook contains

| Section | Functions |
| --- | --- |
| 1. Configuration | `Config` dataclass, `set_seed` |
| 2. Data loading | `download_coco128`, `Coco128Person`, `load_mnist`, `load_breast_cancer_data`, `get_dataloaders`, `show_batch` |
| 3. Quantum layer | `make_quantum_layer`: the PennyLane circuit wrapped as a `torch.nn.Module` |
| 4. Hybrid model | `make_backbone`, `HybridModel`, `build_model` |
| 5. Training and evaluation | `train_one_epoch`, `evaluate`, `predict`, `fit` |
| 6. Train | runs `fit` with Adam, cosine learning-rate decay and best-checkpoint selection |
| 7. Results | `plot_history`, classification report, confusion matrix |
| 8. Save and predict | saves a checkpoint, reloads it, predicts one sample |

### Settings worth changing

| Setting | Default | Effect |
| --- | --- | --- |
| `n_qubits` | 4 | width of the quantum layer; simulation cost doubles per qubit |
| `q_depth` | 3 | number of entangling layers in the circuit |
| `quantum` | `True` | `False` replaces the circuit with a classical layer of the same width, as a baseline |
| `epochs`, `batch_size`, `lr` | 15, 16, 0.01 | usual training settings |
| `mnist_digits` | `(3, 5)` | the two digits to separate |

For a fair study, run each setting with `quantum=True` and `quantum=False`
and several seeds, and report both results.

### Run as a script

```bash
pip install pennylane torch torchvision scikit-learn matplotlib
```

```bash
QML_DATASET=mnist QML_EPOCHS=5 python hybrid_qml_pennylane.py
```

`QML_DATASET`, `QML_EPOCHS` and `QML_QUANTUM` (`0` or `1`) override the
configuration without editing the file.

## 2. MNIST on an IBM Quantum computer

`mnist_qnn_ibm_quantum.ipynb` separates two MNIST digits (default 0 and 1)
with a small CNN feeding a 4-qubit Qiskit circuit (RY encoding plus
`RealAmplitudes`, ⟨Z⟩ on each qubit) and a linear read-out. It then:

1. trains on Qiskit's exact simulator (`EstimatorQNN` + `TorchConnector`);
2. tests on a noisy local model of a real 133-qubit IBM device (`FakeTorino`), no account needed;
3. tests on real IBM Quantum hardware, if you add an API key.

Training stays on the simulator because each step needs thousands of circuit
runs for gradients; the device is used where it matters, for testing.

### Built for a 10-minute monthly QPU allowance

- **One job per run.** All 96 test images go in one job as rows of
  parameter values, so per-job overhead is paid once.
- **1024 shots per image**, about ±0.03 precision per ⟨Z⟩, enough for a
  two-class decision.
- **A budget guard.** The notebook reads your remaining QPU time and refuses
  to submit if the job's estimate exceeds `max_qpu_seconds` (default 60 s).
  The default job is estimated at about 35 s.
- **Charged time is printed** after the job, along with the job ID so results
  can be downloaded again later at no cost.
- **Device-calibrated read-out.** 32 of the 96 images are used to refit only
  the final linear layer on the device's own outputs; the other 64 are scored
  untouched. This corrects for the chip's noise at no extra QPU cost.

### Running it with your API key

1. Create an API key at <https://quantum.cloud.ibm.com>.
2. Open the notebook in Colab and choose **Runtime → Run all**.
3. When section 1b asks for the key, paste it and press Enter. The notebook
   connects right away and shows your remaining QPU time and the chosen
   device. The hardware test then runs automatically after training.

Press Enter on an empty box to use only the simulators. You can also store
the key as a Colab secret named `IBM_QUANTUM_TOKEN`, so you are not asked
each time.

Never save a notebook copy with the key in it to GitHub, and never share the
key in a chat. If that has happened, delete the key in the IBM Quantum
dashboard and create a new one.

### Results

Accuracy on 64 held-out images (digits 0 vs 1, 3 epochs, seed 42):

| Run | Accuracy | Signal kept | Mean ⟨Z⟩ error | QPU time |
| --- | --- | --- | --- | --- |
| exact simulator | 1.000 | 100% | 0 | — |
| noisy `FakeTorino` model, 1024 shots | 1.000 | 98% | 0.031 | — |
| real `ibm_kingston`, 1024 shots, TREX | 1.000 | 93% | 0.044 | 32 s |

The noise model's prediction (0.031) was close to the measured hardware error
(0.044). Digits 0 and 1 are easy; set `digits=(3, 5)` for a harder task where
hardware noise has a visible effect.

### Export and prediction

Section 11 saves the model as `model.pt` (Qiskit checkpoint),
`model_standalone.pt` and `model.onnx`, plus the circuit as OpenQASM 3, and
downloads them as a zip. The quantum layer is exported through an exact
PyTorch twin of the trained circuit (a fixed real 16×16 matrix, since the
circuit only uses RY and CX), checked against an exact Qiskit statevector to
about 1e-7. The ONNX model runs with ONNX Runtime and needs no Qiskit.
Section 12 predicts test images and digits you upload.
