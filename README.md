# QsimFR

A hybrid classical–quantum machine-learning SDK: a backend-agnostic circuit IR
with lossless OpenQASM 3, a topology-aware compiler, batched state-vector and
density-matrix simulators, gradient engines that plug into PyTorch autograd, a
QPU bridge built on open standards, and a browser studio.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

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

## Tests

```bash
pytest -q
```
