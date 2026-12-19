# QsimFR

A hybrid classical–quantum machine-learning SDK: a backend-agnostic circuit IR
with lossless OpenQASM 3, a topology-aware compiler, batched state-vector and
density-matrix simulators, gradient engines that plug into PyTorch autograd, a
QPU bridge built on open standards, and a browser studio.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

## A researcher's view

### In the studio

Compose a circuit, bind parameters with sliders, and read off Bloch vectors,
amplitudes and expectation values:

![Studio: circuit composer and state view](docs/images/studio-state.png)

Switch the target to an emulated heavy-hex QPU to see the routed, basis-translated
program, the qubits it used on the coupling graph, and its schedule length:

![Studio: emulated QPU with coupling graph and compiled program](docs/images/studio-emulated-qpu.png)

Compare sampled counts from the noisy device with the ideal distribution:

![Studio: measurement histogram with Hellinger fidelity](docs/images/studio-histogram.png)

Train a hybrid classical–quantum classifier and check whether an ansatz is
trainable before committing to it:

![Studio: hybrid pipeline training and decision map](docs/images/studio-hybrid-pipeline.png)

![Studio: barren-plateau and expressibility diagnostics](docs/images/studio-diagnostics.png)

### From the SDK

The same work as a script ([`examples/researcher_workflow.py`](examples/researcher_workflow.py)):
VQE for H₂, QAOA for MaxCut and a Bell pair on the emulated QPU. The output
shown is from a real run.

![SDK: researcher workflow script and its output](docs/images/sdk-session.png)

## Install

```bash
pip install -e ".[all]"      # numpy + scipy core, torch, studio, test extras
```

## Quick start

```python
import numpy as np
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

## Hybrid training

```python
import torch
from qsimfr import Z, expval
from qsimfr.nn import AngleEncoding, StronglyEntanglingLayers, HybridQNNLayer

enc, ansatz = AngleEncoding("Y"), StronglyEntanglingLayers(layers=2)

def circuit(qc, x, w):
    enc(qc, x)
    ansatz(qc, w)
    return [expval(Z(q)) for q in range(2)]

layer = HybridQNNLayer(circuit, {"w": ansatz.shape(2)}, num_qubits=2)
model = torch.nn.Sequential(layer, torch.nn.Linear(2, 1))
model(torch.rand(8, 2)).sum().backward()   # gradients flow through the circuit
```

## Studio

```bash
qsimfr-studio --port 8765
```

Open `http://127.0.0.1:8765` to compose circuits and run them on ideal, noisy
or emulated-QPU targets (linear, grid, heavy-hex). You can inspect states,
density matrices, histograms and trainability diagnostics, train a hybrid
classifier, and export OpenQASM 3 or Python. The server also speaks the open
QPU job protocol under `/qpu/v1`.

## Tests and benchmarks

```bash
pytest -q
```

```bash
cd benchmarks && python run_all.py --quick
```
