# Hybrid quantum machine learning on Google Colab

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

## Datasets

All three are open datasets that download automatically.

| `dataset` | Task | Classical part | Validation accuracy* |
| --- | --- | --- | --- |
| `coco128` | Does the photo contain a person? 128 COCO images, labels from the YOLO annotation files | pretrained ResNet18, frozen | 0.81 (26 images) |
| `mnist` | Tell two handwritten digits apart (default 3 vs 5, 1000 training images) | small CNN | 0.99 after 5 epochs |
| `breast_cancer` | Malignant or benign tumour from 30 measurements | small MLP | 0.97 |

\*Best validation accuracy from one CPU run each, with 4 qubits, 3 circuit
layers and seed 42. Expect small differences on your own run, especially for
COCO128 with only 26 validation images.

## Run it on Colab

1. Click **Open in Colab** above.
2. Optional: **Runtime → Change runtime type → T4 GPU** speeds up the
   classical part. The quantum circuit is simulated on the CPU either way.
3. In the **Configuration** cell, choose `dataset` and adjust settings.
4. **Runtime → Run all.**

The first cell installs PennyLane. Colab already includes PyTorch,
torchvision, scikit-learn and matplotlib.

## What the notebook contains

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

## Settings worth changing

| Setting | Default | Effect |
| --- | --- | --- |
| `n_qubits` | 4 | width of the quantum layer; simulation cost doubles per qubit |
| `q_depth` | 3 | number of entangling layers in the circuit |
| `quantum` | `True` | `False` replaces the circuit with a classical layer of the same width, as a baseline |
| `epochs`, `batch_size`, `lr` | 15, 16, 0.01 | usual training settings |
| `mnist_digits` | `(3, 5)` | the two digits to separate |

For a fair study, run each setting with `quantum=True` and `quantum=False`
and several seeds, and report both results.

## Run as a script

```bash
pip install pennylane torch torchvision scikit-learn matplotlib
```

```bash
QML_DATASET=mnist QML_EPOCHS=5 python hybrid_qml_pennylane.py
```

`QML_DATASET`, `QML_EPOCHS` and `QML_QUANTUM` (`0` or `1`) override the
configuration without editing the file.
