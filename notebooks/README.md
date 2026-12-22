# Hybrid quantum machine learning notebooks

Three Google Colab notebooks:

| Notebook | What it does | Open |
| --- | --- | --- |
| `qyolo_hybrid_coco128.ipynb` | YOLO-style object detector on COCO128 with a quantum classification stage: PyTorch + PennyLane + Qiskit, optional IBM Quantum run | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/QsimFR/blob/tedo/notebooks/qyolo_hybrid_coco128.ipynb) |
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

## 3. QYOLO: hybrid object detector on COCO128

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tedo001/QsimFR/blob/tedo/notebooks/qyolo_hybrid_coco128.ipynb)

`qyolo_hybrid_coco128.ipynb` trains a YOLO-style object detector. The
classical network finds **where** objects are, and a quantum circuit decides
**what** they are:

```
image ─► CSPDarknet ─► PAFPN neck ─► decoupled anchor-free head
         backbone      P3 P4 P5      ├─ box branch → where the object is      (classical)
                                     ├─ objectness → whether there is one     (classical)
                                     └─ 6 angles ─► 6-qubit circuit ─► class  (quantum)
```

- **PyTorch** runs the detector, the losses and the optimiser. The backbone,
  neck and head follow YOLOX, an anchor-free YOLO. The model code is written
  out in the notebook. It starts from the open-source YOLOX weights
  (Apache-2.0), pretrained on COCO train2017; `MODEL` picks `yolox_s`, `_m`
  (default, 25 M parameters), `_l` or `_x`.
- **PennyLane** simulates the 6-qubit circuit inside PyTorch, so it trains by
  backpropagation together with the rest. It replaces YOLOX's 80-class layer.
  The circuit is RY encoding, then three `Rot` + CNOT-chain layers, with ⟨Z⟩ on
  each qubit. A linear read-out gives 6 classes: person, car, chair, cup, book
  and "other".
- **Qiskit** rebuilds the trained circuit gate by gate. It runs the circuit on a
  noisy local model of an IBM device (`FakeTorino`) and, if you give an API key,
  on a real IBM quantum computer.

### Pipeline

| Step | What happens |
| --- | --- |
| Data | COCO128 (128 images) is split 80/20 into train and validation. The test set is 150 COCO **val2017** photos that contain a named class; neither the pretraining nor the fine-tuning saw them. |
| Labels | the 5 named classes, plus every other COCO object as "other": the detector keeps finding all objects, and the circuit learns which ones to report |
| Augmentation | mosaic, random scale and shift, colour jitter, horizontal flip |
| Label assignment | ATSS: the nearest 9 locations per pyramid level, kept if their IoU is above mean + std |
| Loss | Complete-IoU box loss, quality focal loss for objectness, cross-entropy of the quantum classifier |
| Optimiser | AdamW with three learning rates (backbone and neck, head, circuit), warm-up, cosine decay, backbone frozen for the first 2 epochs, EMA weights, mixed precision on GPU |
| Auto-save | `runs/qyolo/weights/last.pt` every epoch, `best.pt` whenever validation fitness improves, and `results.csv` |
| Accuracy | mAP50, mAP50-95, precision and recall on the test photos; the circuit's recognition accuracy and confusion matrix |
| Live inference | every test photo goes through `predict()` one at a time, with a running score, timing and a contact sheet of all photos; on Colab, a webcam snapshot and photo upload |
| Quantum devices | the candidate objects of 16 test photos, classified exactly, on `FakeTorino` and on a real IBM QPU, in one job with a QPU-time guard |
| Export | `qyolo_best.pt`, `qyolo_detector.onnx`, `qyolo_quantum_head.onnx` (an exact twin of the trained circuit), `quantum_circuit.qasm`; the test set is re-scored with ONNX Runtime alone |

### Run it on Colab

1. Click **Open in Colab** above, then **Runtime → Change runtime type → T4 GPU**.
2. In the **Settings** form, set `EPOCHS` (default 30), `MODEL`, `IMG_SIZE`,
   `BATCH_SIZE`, `USE_QUANTUM` and `TEST_PHOTOS`.
3. **Runtime → Run all.** Section 1b asks for an IBM Quantum API key; press
   Enter on the empty box to use simulators only.

With an API key, section 11 sends one job of 128 circuits × 1024 shots,
estimated at 45 s of QPU time. It refuses to submit above `max_qpu_seconds`
(90 s) or above your remaining time.

### Results

One run with the default settings (YOLOX-M, 640 px, batch 8, 30 epochs, seed 0)
on a 4-core CPU: 37 minutes of training. The test set is 150 COCO val2017
photos with 845 objects of the five classes. Neither the pretraining nor the
fine-tuning saw them.

| Metric (test set) | Value |
| --- | --- |
| mAP50 | 0.515 |
| mAP50-95 | 0.312 |
| precision / recall (score ≥ 0.25, IoU 0.5) | 0.518 / 0.631 |
| quantum classifier, recognition accuracy | 0.887 |
| live inference, presence accuracy (150 photos × 5 classes) | 0.907 |
| live inference, photos with exactly the right set of classes | 0.627 |
| ONNX Runtime pipeline, mAP50 | 0.515 (same as PyTorch) |

| Class | Objects | AP50 |
| --- | --- | --- |
| person | 545 | 0.718 |
| car | 91 | 0.547 |
| chair | 120 | 0.429 |
| cup | 53 | 0.614 |
| book | 36 | 0.266 |

Validation mAP50 reached 0.78, but that is on only 26 COCO128 images, which
were also used to pick the best epoch. The test-set figures are the ones to
quote.

Quantum stage on the 128 candidate objects of the first 16 test photos:

| Run | mAP50 | Class decisions equal to exact | Mean ⟨Z⟩ error |
| --- | --- | --- | --- |
| exact (PennyLane) | 0.386 | 100% | 0 |
| noisy `FakeTorino` model, 1024 shots | 0.357 | 95.3% | 0.033 |

The trained circuit uses 6 physical qubits on the device model, with depth 38
and 15 two-qubit gates. Live inference ran at 3 photos/s on the CPU: 319 ms for
the classical stage and 16 ms for the simulated quantum stage. The exported
quantum head matches PennyLane to 2.4e-7.

These numbers do not show the circuit beating a classical layer. To measure
that, untick `USE_QUANTUM` and run again: the stand-in has the same width.
