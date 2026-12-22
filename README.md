# QsimFR

**A hybrid classical–quantum machine-learning SDK, simulator, QPU runtime bridge and researcher studio — in one Python package.**

QsimFR takes a quantum program from idea to (emulated) hardware without
switching tools. Write circuits in Python or OpenQASM 3, and simulate them
exactly or under realistic noise. Differentiate them inside PyTorch models,
compile them for a coupling graph, and run them on a calibrated device
emulator or any QPU that speaks an open job protocol. Or do all of it from a
browser.

Python 3.11+ · Apache-2.0 · NumPy/SciPy core with optional PyTorch, FastAPI and gRPC

![QsimFR Studio: composing a circuit and inspecting its state](docs/images/studio-state.png)

---

## Contents

- [Features](#features)
- [A researcher's view](#a-researchers-view)
- [Installation](#installation)
- [Quick start](#quick-start)
- [The studio](#the-studio)
- [Running on a QPU](#running-on-a-qpu)
- [Project layout](#project-layout)
- [Testing and benchmarks](#testing-and-benchmarks)
- [Documentation](#documentation) · [User Manual](docs/USER_MANUAL.md)
- [License](#license)

## Features

| Area | What you get |
| --- | --- |
| **Circuit IR** (`qsimfr.ir`) | `QCircuit` with symbolic parameters, mid-circuit measurement, reset and `if`/`else` feed-forward, pulse annotations, observables, and a fermion → qubit (Jordan–Wigner) mapping |
| **OpenQASM 3** | Lossless export and parsing, including parameters (`input float[64]`), classical control flow and pulse-level calibrations |
| **Transpiler** | SABRE layout and routing on linear, ring, grid, heavy-hex or custom couplings; translation to `rz`/`sx`/`cx`, `cz` or `iswap` bases; gate fusion and cancellation |
| **Simulators** (`qsimfr.simulators`) | Batched state vector (NumPy or PyTorch), density matrix with Kraus channels and noise models, a Lindblad master-equation solver, and ZNE and PEC error mitigation |
| **Differentiation** (`qsimfr.autodiff`) | Adjoint, parameter-shift, SPSA and finite-difference engines, all wired into `torch.autograd` |
| **Runtime** (`qsimfr.runtime`) | `@qkernel` hybrid functions, an executor that picks the gradient method, an async job queue, shot budgets, readout mitigation, a noisy hardware emulator from T1/T2 and gate-error calibrations, and REST/gRPC QPU clients |
| **Neural networks** (`qsimfr.nn`) | Angle, amplitude, IQP and ZZ encodings; hardware-efficient, strongly entangling, QCNN and UCCSD ansätze; `HybridQNNLayer` as a `torch.nn.Module` |
| **Algorithms** (`qsimfr.algos`) | VQE and ADAPT-VQE, QAOA, fidelity, projected and trainable quantum kernels with QSVM, a hybrid QGAN, quantum transfer learning and quantum reinforcement learning |
| **Diagnostics** | Barren-plateau scans, expressibility (KL against Haar) and Meyer–Wallach entangling capability |
| **Studio** (`qsimfr.studio`) | A browser workbench to compose circuits, switch between ideal, noisy and emulated-QPU targets, visualise states, train hybrid models, and export Python or QASM |

## A researcher's view

### In the studio

Switch the target to an emulated heavy-hex QPU. The circuit is routed and
translated to the device's basis gates, and you see which physical qubits it
used, the compiled program and its schedule length:

![Studio: emulated QPU with coupling graph and compiled program](docs/images/studio-emulated-qpu.png)

Compare sampled counts from the noisy device with the ideal distribution:

![Studio: measurement histogram with Hellinger fidelity](docs/images/studio-histogram.png)

Train a hybrid classical–quantum classifier end to end:

![Studio: hybrid pipeline training and decision map](docs/images/studio-hybrid-pipeline.png)

Check whether an ansatz is trainable before committing to it:

![Studio: barren-plateau and expressibility diagnostics](docs/images/studio-diagnostics.png)

### From the SDK

The same kind of study as a script,
[`examples/researcher_workflow.py`](examples/researcher_workflow.py): VQE for
H₂, QAOA for MaxCut, and a Bell pair on the emulated QPU. The output shown is
from a real run.

![SDK: researcher workflow script and its output](docs/images/sdk-session.png)

## Installation

```bash
git clone https://github.com/tedo001/QsimFR.git
cd QsimFR
pip install -e ".[all]"
```

The core needs only NumPy and SciPy. Pick extras as needed:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `torch` | PyTorch | `HybridQNNLayer`, the PyTorch simulator backend, QGAN, transfer learning, QRL |
| `studio` | FastAPI, Uvicorn | `qsimfr-studio` and the REST QPU endpoint |
| `grpc` | grpcio | the gRPC QPU transport |
| `test` | pytest, httpx | the test suite |
| `all` | everything above | — |

```bash
pip install -e ".[torch,studio]"
```

## Quick start

### Circuits and OpenQASM 3

```python
from qsimfr import QCircuit, Param, to_openqasm3, from_openqasm3
from qsimfr.ir.transpiler import CouplingMap, transpile

theta = Param("theta")
qc = QCircuit(3, 3)
qc.h(0).cx(0, 1).rzz(2 * theta, 1, 2).measure_all(add_bits=False)

text = to_openqasm3(qc)                 # OpenQASM 3 with `input float[64] theta;`
assert from_openqasm3(text) == qc       # lossless round trip

hw = transpile(qc, coupling_map=CouplingMap.heavy_hex(1, 1), optimization_level=2)
print(hw.count_ops(), hw.layout.final)
```

### Exact and noisy simulation

```python
from qsimfr import QCircuit, Z, expval, probs
from qsimfr.simulators import DensityMatrixSimulator, NoiseModel, StatevectorSimulator

ghz = QCircuit(3)
ghz.h(0).cx(0, 1).cx(1, 2)

ideal = StatevectorSimulator().run(ghz, probs())
noise = NoiseModel.depolarizing(0.002, 0.02, readout=0.01, num_qubits=3)
noisy = DensityMatrixSimulator(noise_model=noise).run(ghz, expval(Z(0) @ Z(2)))
print(ideal.round(3), float(noisy))     # [0.5 0 0 0 0 0 0 0.5]  ~0.96
```

### Hybrid models with PyTorch

```python
import torch
from qsimfr import Z, expval
from qsimfr.nn import AngleEncoding, HybridQNNLayer, StronglyEntanglingLayers

enc, ansatz = AngleEncoding("Y"), StronglyEntanglingLayers(layers=2)

def circuit(qc, x, w):
    enc(qc, x)
    ansatz(qc, w)
    return [expval(Z(q)) for q in range(2)]

layer = HybridQNNLayer(circuit, {"w": ansatz.shape(2)}, num_qubits=2)
model = torch.nn.Sequential(layer, torch.nn.Linear(2, 1))
model(torch.rand(8, 2)).sum().backward()   # gradients flow through the circuit
```

`diff_method` selects `"backprop"`, `"adjoint"`, `"parameter-shift"` or `"spsa"`.
The default, `"best"`, picks the cheapest exact method for the device.

### Variational algorithms

```python
from qsimfr.algos import VQE, h2_minimal_basis
from qsimfr.nn import UCCSD

h2 = h2_minimal_basis()
result = VQE(h2.qubit_hamiltonian(), UCCSD(num_electrons=2)).run()
print(result.energy, h2.exact_energy())    # both -1.13728522 Ha
```

## The studio

```bash
qsimfr-studio --port 8765
```

Then open <http://127.0.0.1:8765>.

- **Compose:** click gates onto wires, and type angles as numbers or
  expressions such as `phi/2`. Every symbol gets a slider.
- **Target:** *Ideal*; *Noisy*, with depolarizing, readout and T1/T2 noise;
  or *Emulated QPU* on a linear, grid or heavy-hex device with adjustable
  error scale.
- **Inspect:**
  - Bloch vectors, amplitudes and expectation values;
  - density-matrix heatmaps and measurement histograms;
  - the routed program on the coupling graph;
  - barren-plateau and expressibility diagnostics;
  - a trainable hybrid classifier.
- **Export and import:** OpenQASM 3 and runnable Python. Programs with
  feed-forward run as imported.

Every chart has a table view, and the UI supports light and dark themes. All
views are JSON endpoints under `/api` (interactive docs at `/api/docs`), so
the studio can be scripted too.

## Running on a QPU

Devices are created with `get_device`:

| Name | What it is |
| --- | --- |
| `sim.statevector` | exact state-vector simulation, with shots on request |
| `sim.density` | density-matrix simulation with a noise model |
| `qpu.mock` | the noisy hardware emulator, built from a synthetic or supplied calibration |
| `qpu.openqasm` | a remote QPU over the open REST or gRPC job protocol |

Programs are sent as OpenQASM 3. Every QPU device can use the job queue,
retries, shot budgets and readout mitigation.

```python
from qsimfr import QCircuit, Z, counts, expval
from qsimfr.runtime import HybridExecutor, get_device

bell = QCircuit(2)
bell.h(0).cx(0, 1)

qpu = get_device("qpu.mock", topology="heavy_hex", rows=1, cols=1, shots=4000, seed=7)
zz, bits = HybridExecutor(qpu).run(bell, [expval(Z(0) @ Z(1)), counts()])
print(float(zz), bits)                  # ~0.92 and mostly '00' / '11'
```

A running studio also serves the job protocol under `/qpu/v1`, so
`get_device("qpu.openqasm", url="http://127.0.0.1:8765/qpu")` treats it as a
remote device.

## Project layout

```
qsimfr/
  ir/           circuits, gates, parameters, observables, fermions, pulse, qasm3/, transpiler/
  simulators/   state vector, density matrix, noise channels, Lindblad solver, mitigation
  autodiff/     adjoint, parameter-shift, SPSA engines and the torch bridge
  runtime/      qkernel, executor, devices, job queue, emulator, QPU transports
  nn/           encodings, ansätze, HybridQNNLayer
  algos/        VQE, QAOA, kernels and QSVM, QGAN, transfer learning, QRL, diagnostics
  studio/       FastAPI server, service layer, static web UI
tests/          pytest suite
benchmarks/     timing scripts with built-in correctness checks
examples/       runnable research scripts
docs/images/    screenshots used in this README
```

## Testing and benchmarks

```bash
pytest -q
```

The suite has 400 tests. It checks, among other things:

- state fidelity above 1 − 1e−10 against reference matrices;
- Tr ρ = 1 under every channel;
- lossless OpenQASM 3 round trips;
- that every routed two-qubit gate sits on a coupling edge, with the output
  distribution unchanged;
- that adjoint, parameter-shift and torch backprop gradients agree.

```bash
cd benchmarks && python run_all.py --quick
```

The benchmarks time simulation, gradients, routing and QASM parsing as problem
size grows. Each script also asserts its own correctness check and writes JSON
to `benchmarks/results/`. See [benchmarks/README.md](benchmarks/README.md).

## Documentation

**New to QsimFR? Start with the [User Manual](docs/USER_MANUAL.md).** It
explains what the framework does, walks through the studio screen by screen,
gives a runnable example for every SDK feature, and shows how to plan,
script and report a research study.

**Hybrid QML on Google Colab:** [`notebooks/`](notebooks/README.md) has three
ready-to-run notebooks:

- a PyTorch + PennyLane classifier with a quantum prediction layer, for
  COCO128, MNIST or the breast-cancer dataset;
- a Qiskit MNIST classifier tested on IBM Quantum hardware;
- QYOLO, a YOLO-style COCO128 object detector whose classification stage is a
  quantum circuit (PyTorch + PennyLane + Qiskit).

[ARCHITECTURE.md](ARCHITECTURE.md) covers the design:

- conventions such as qubit ordering;
- the parameter and program model;
- how the simulators, gradient engines and transpiler work;
- the QPU protocol and the studio API.

## License

Apache License 2.0. See [LICENSE](LICENSE).
