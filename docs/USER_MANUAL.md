# QsimFR User Manual

This manual explains what QsimFR does, how to install it, and how to use it for
research, either from the browser studio or from Python. Every code example in
this manual runs as written against the current release.

## Contents

1. [What QsimFR does](#1-what-qsimfr-does)
2. [Key ideas before you start](#2-key-ideas-before-you-start)
3. [Installation](#3-installation)
4. [Using the studio](#4-using-the-studio)
5. [Using the Python SDK](#5-using-the-python-sdk)
6. [Doing research with QsimFR](#6-doing-research-with-qsimfr)
7. [Troubleshooting](#7-troubleshooting)
8. [Quick reference](#8-quick-reference)

---

## 1. What QsimFR does

QsimFR is a software framework, not a single trained model. It gives you
everything needed to design, simulate, train and run **hybrid quantum–classical
programs**: programs where a classical computer adjusts the parameters of a
small quantum circuit until the circuit does something useful.

A typical study follows the same path, and QsimFR covers each step:

| Step | What happens | QsimFR part |
| --- | --- | --- |
| 1. Build | Write a quantum circuit, with gates whose angles are trainable parameters | `qsimfr.ir` (`QCircuit`, `Param`) |
| 2. Simulate | Compute what the circuit outputs, exactly or with realistic noise | `qsimfr.simulators` |
| 3. Differentiate | Compute how the output changes as each parameter changes | `qsimfr.autodiff` |
| 4. Train | Let an optimizer, or a PyTorch model, tune the parameters | `qsimfr.nn`, `qsimfr.algos` |
| 5. Compile | Rewrite the circuit so it fits the wiring of a real device | `qsimfr.ir.transpiler` |
| 6. Run on hardware | Send the circuit as OpenQASM 3 to an emulated or remote quantum processor | `qsimfr.runtime` |
| 7. Inspect | See states, histograms, device maps and training curves in a browser | `qsimfr.studio` |

Because all seven steps share one circuit format, a model you train on the
simulator runs on the emulated or remote device with a one-line change of
device name.

Ready-made research algorithms are included:

- **VQE and ADAPT-VQE**: find the ground-state energy of a molecule.
- **QAOA**: approximately solve combinatorial problems such as MaxCut.
- **Quantum kernels and QSVM**: classify data using a quantum feature map.
- **Hybrid neural networks**: a quantum layer inside a PyTorch model.
- **QGAN, transfer learning and reinforcement learning**: hybrid generative,
  transfer and policy models.
- **Diagnostics**: barren-plateau scans, expressibility and entangling
  capability, to check whether a circuit design is trainable.

---

## 2. Key ideas before you start

**Qubit order.** Qubit 0 is the most significant (leftmost) bit. On three
qubits the bitstring `"100"` means qubit 0 is 1 and qubits 1 and 2 are 0, and
`probs()` returns probabilities in the order `000, 001, 010, …, 111`.

**Parameters.** `Param("theta")` is a named symbol. Use it as a gate angle,
combine it in expressions such as `2 * theta + 0.1`, and give it a value only
when you run the circuit. Two `Param("x")` objects are different symbols even
though they share a name.

**Measurements.** You say what you want back when you run a circuit:

| Function | Returns |
| --- | --- |
| `expval(obs)` | the expectation value of an observable such as `Z(0) @ Z(1)` |
| `var(obs)` | its variance |
| `probs(wires=None)` | the probability of every bitstring |
| `counts()` | sampled bitstring counts (needs shots) |
| `sample()` | individual shot results |
| `state()` | the state vector |
| `density_matrix(wires)` | the density matrix of some qubits |

**Observables** are built from Pauli operators: `Z(0) @ Z(1)` is a product,
`0.5 * X(0) + Z(1)` is a weighted sum.

**Shots.** With `shots=None` results are exact. With `shots=1000` results are
estimated from 1000 samples, as on real hardware.

---

## 3. Installation

You need Python 3.11 or later.

```bash
git clone https://github.com/tedo001/QsimFR.git
```

```bash
cd QsimFR
```

```bash
pip install -e ".[all]"
```

`[all]` installs PyTorch, the studio server, gRPC and the test tools. For a
smaller install, pick only the extras you need, for example `".[torch,studio]"`.
The core needs only NumPy and SciPy.

Check the installation by running the test suite. It should report 400 passing
tests in well under a minute:

```bash
pytest -q
```

---

## 4. Using the studio

The studio is a browser application for exploring circuits without writing
code. Start it with:

```bash
qsimfr-studio --port 8765
```

Then open <http://127.0.0.1:8765>.

Useful start-up options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--host` | `127.0.0.1` | address to listen on |
| `--port` | `8765` | port to listen on |
| `--qpu-topology` | `heavy_hex` | wiring of the built-in emulated QPU: `linear`, `ring`, `grid`, `heavy_hex` or `full` |
| `--qpu-qubits` | depends on topology | its size |
| `--qpu-quality` | `1.0` | error scale: 0 is noiseless, 1 is typical, larger is worse |
| `--qpu-token` | none | require this bearer token on the QPU endpoint |

### 4.1 Screen layout

- **Top bar**: the target selector (Ideal, Noisy, Emulated QPU), its
  settings, the number of **Shots**, the random **Seed** and the **Run**
  button.
- **Left panel**: the circuit composer, the parameter sliders and the list of
  observables.
- **Right panel**: result tabs: State, Density matrix, Histogram, Device,
  Diagnostics, Hybrid pipeline and Export.

### 4.2 Building a circuit

1. Set the number of qubits with the **−** and **+** buttons. **Clear**
   empties the circuit.
2. Pick a gate in the palette, then click a wire to place it. Multi-qubit
   gates take one click per qubit, controls first.
3. For a rotation gate, type its angle as a number (`0.5`), a multiple of pi
   (`pi/4`) or an expression with a name (`phi/2`). Each name becomes a
   parameter with its own slider under **Parameters**.
4. Under **Observables**, list what to measure, separated by commas, for
   example `Z0 Z1, 0.5 X2`.
5. Press **Run**. Moving a slider or changing a setting re-runs the circuit.

### 4.3 Choosing a target

| Target | Settings | Use it to |
| --- | --- | --- |
| **Ideal** | none | see the exact behaviour of the circuit |
| **Noisy** | 1-qubit error, 2-qubit error, readout error, optional T1 and T2 in µs | see how results degrade under noise |
| **Emulated QPU** | topology (linear, grid, heavy-hex), device qubits, error scale | compile for a device and run with calibrated errors |

### 4.4 Reading the results

- **State**: Bloch vectors per qubit, amplitudes, and the value of each
  observable.
- **Density matrix**: heatmaps of the real and imaginary parts.
- **Histogram**: sampled counts next to the exact distribution, with the
  Hellinger fidelity between them.
- **Device**: for the emulated QPU, the device graph with the qubits your
  circuit used, the compiled program and its estimated schedule length.

Every chart has a **Table** button that shows its numbers, ready to copy into a
paper.

### 4.5 Diagnostics

The **Diagnostics** tab checks a circuit design before you train it. Choose an
ansatz, its layers, a list of qubit counts and the number of samples, then
press **Analyse**.

- **Barren-plateau scan**: how fast gradients shrink as qubits are added. A
  steep negative slope means the design will be hard to train at scale.
- **Expressibility**: how close the circuit's states come to covering all
  states. Lower values mean more expressive.

### 4.6 Training a hybrid classifier

In the **Hybrid pipeline** tab, choose a dataset (moons, circles or blobs), an
encoding, an ansatz, layers, qubits, epochs and learning rate, then press
**Train**. You get loss and accuracy curves, train and test accuracy, and a
decision map of the trained model.

### 4.7 Export and import

The **Export** tab shows:

- the circuit as **OpenQASM 3**, to share or send to other tools;
- a runnable **Python** script that rebuilds the circuit with the SDK;
- an **Import OpenQASM 3** box. Paste a program and press **Load program**.
  Programs with mid-circuit measurement and `if` statements run exactly as
  imported; press **Back to composer** to return to editing.

All studio functions are also JSON endpoints under `/api`. The interactive
API reference is at <http://127.0.0.1:8765/api/docs>.

---

## 5. Using the Python SDK

### 5.1 Building circuits

Gates are methods on `QCircuit`, and each call returns the circuit so calls
can be chained:

```python
from qsimfr import QCircuit, Param

theta = Param("theta")
qc = QCircuit(3)
qc.h(0).cx(0, 1).ry(theta, 2).cz(1, 2)
print(qc.draw())
print(qc.count_ops())
```

Common gates: `h, x, y, z, s, t, sx, rx, ry, rz, p, u, cx, cy, cz, swap,
crx, cry, crz, rxx, ryy, rzz, ccx`. Add classical bits with `QCircuit(n, m)`
and use `measure(q, c)`, `measure_all()` and `reset(q)`.

### 5.2 Exact simulation

```python
from qsimfr import QCircuit, Z, X, expval, probs
from qsimfr.simulators import StatevectorSimulator

qc = QCircuit(2)
qc.h(0).cx(0, 1)

sim = StatevectorSimulator()
print(sim.run(qc, probs()))                    # [0.5 0.  0.  0.5]
print(sim.run(qc, expval(Z(0) @ Z(1))))        # 1.0
print(sim.run(qc, [expval(X(0) @ X(1)), probs(wires=[0])]))
```

To run with shots, pass `shots=` and a `seed=` for reproducibility:

```python
from qsimfr import QCircuit, counts
from qsimfr.simulators import StatevectorSimulator

qc = QCircuit(2)
qc.h(0).cx(0, 1)
print(StatevectorSimulator(seed=1).run(qc, counts(), shots=1000))
```

### 5.3 Parameters and batches

Bind values when you run. Passing an array evaluates many parameter settings
in one call, which is much faster than a Python loop:

```python
import numpy as np
from qsimfr import QCircuit, Param, Z, expval
from qsimfr.simulators import StatevectorSimulator

theta = Param("theta")
qc = QCircuit(1)
qc.ry(theta, 0)

sim = StatevectorSimulator()
print(sim.run(qc, expval(Z(0)), {theta: 0.3}))
sweep = np.linspace(0, np.pi, 5)
print(sim.run(qc, expval(Z(0)), {theta: sweep}))   # cos(theta) for each value
```

### 5.4 Noisy simulation

A `NoiseModel` attaches errors to gates, readout and idle time. The simplest
one adds depolarizing noise to every gate:

```python
from qsimfr import QCircuit, Z, expval
from qsimfr.simulators import DensityMatrixSimulator, NoiseModel

ghz = QCircuit(3)
ghz.h(0).cx(0, 1).cx(1, 2)

noise = NoiseModel.depolarizing(0.002, 0.02, readout=0.01, num_qubits=3)
noisy = DensityMatrixSimulator(noise_model=noise)
print(float(noisy.run(ghz, expval(Z(0) @ Z(2)))))   # about 0.96 instead of 1.0
```

For finer control, build a model rule by rule, using channels from
`qsimfr.simulators` such as `depolarizing`, `amplitude_damping`,
`phase_damping`, `thermal_relaxation` and `ReadoutError`, with
`add_gate_error`, `add_readout_error` and `add_relaxation`.

### 5.5 Error mitigation

Zero-noise extrapolation (ZNE) runs the circuit at amplified noise levels and
extrapolates back to zero noise. You supply a function that returns a noisy
expectation value:

```python
from qsimfr import QCircuit, Z
from qsimfr.simulators import DensityMatrixSimulator, NoiseModel
from qsimfr.simulators.mitigation import zne

qc = QCircuit(2)
qc.ry(0.6, 0).cx(0, 1).rx(0.3, 1).cx(0, 1)
obs = Z(0) @ Z(1)

sim = DensityMatrixSimulator(noise_model=NoiseModel.depolarizing(0.01, 0.04))
executor = lambda c: sim.expval(c, obs)  # noqa: E731

print("noisy    ", executor(qc))
print("mitigated", zne(executor, qc, scales=(1, 3, 5), seed=0).value)
```

`pec(executor, circuit, p1, p2)` performs probabilistic error cancellation
for depolarizing noise and returns a value with a standard error.

### 5.6 Gradients and the `@qkernel` decorator

`@qkernel` turns a Python function into a differentiable quantum function. The
function receives an empty circuit `qc` plus your arguments, adds gates, and
returns measurements:

```python
import numpy as np
from qsimfr import Z, expval
from qsimfr.runtime import qkernel

@qkernel(num_qubits=2, diff_method="adjoint")
def model(qc, x, w):
    qc.ry(x[0], 0).ry(x[1], 1)
    qc.cx(0, 1)
    qc.ry(w[0], 0).ry(w[1], 1)
    return expval(Z(0) @ Z(1))

x = np.array([0.1, 0.4])
w = np.array([0.3, -0.2])
print(model(x, w))
print(model.jacobian(x, w)["w"])     # d output / d w
```

Choose the gradient method with `diff_method`:

| Method | When to use it |
| --- | --- |
| `"best"` (default) | let QsimFR pick the cheapest exact method for the device |
| `"adjoint"` | exact and fast on simulators |
| `"backprop"` | exact, through the PyTorch simulator backend |
| `"parameter-shift"` | exact and valid on hardware |
| `"spsa"` | two runs per step, for noisy or shot-based settings |
| `"finite-diff"` | a reference for checking |

### 5.7 Hybrid models in PyTorch

`HybridQNNLayer` wraps a quantum function as a `torch.nn.Module`, so it can be
mixed with classical layers and trained with any PyTorch optimizer:

```python
import torch
from qsimfr import Z, expval
from qsimfr.nn import AngleEncoding, HybridQNNLayer, StronglyEntanglingLayers

enc, ansatz = AngleEncoding("Y"), StronglyEntanglingLayers(layers=2)

def circuit(qc, x, w):
    enc(qc, x)
    ansatz(qc, w)
    return [expval(Z(q)) for q in range(2)]

torch.manual_seed(0)
model = torch.nn.Sequential(
    HybridQNNLayer(circuit, {"w": ansatz.shape(2)}, num_qubits=2),
    torch.nn.Linear(2, 1, dtype=torch.float64),
)

X = torch.rand(32, 2, dtype=torch.float64) * 3.14
y = (X.sum(dim=1) > 3.14).double().unsqueeze(1)
opt = torch.optim.Adam(model.parameters(), lr=0.1)
loss_fn = torch.nn.BCEWithLogitsLoss()
for epoch in range(20):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()
print("final loss", loss.item())
```

Available building blocks in `qsimfr.nn`:

- encodings: `AngleEncoding`, `AmplitudeEncoding`, `IQPEncoding`,
  `ZZFeatureMap`;
- ansätze: `HardwareEfficientAnsatz`, `StronglyEntanglingLayers`, `QCNN`,
  `UCCSD`.

### 5.8 VQE for molecules

```python
from qsimfr.algos import VQE, h2_minimal_basis
from qsimfr.nn import UCCSD

h2 = h2_minimal_basis()
result = VQE(h2.qubit_hamiltonian(), UCCSD(num_electrons=2)).run()
print(result.energy, h2.exact_energy())   # both -1.13728522 Ha
print(result.nfev, "energy evaluations,", round(result.seconds, 2), "s")
```

`VQEResult` also holds the optimal `params`, the energy `history` and the final
`circuit`. `AdaptVQE` grows the ansatz one operator at a time from a pool such
as `fermionic_pool(...)` or `qubit_pool(...)`.

### 5.9 QAOA for MaxCut

```python
from qsimfr.algos import QAOA, cut_value, maxcut_hamiltonian

edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5)]
result = QAOA(maxcut_hamiltonian(edges), reps=3, seed=1).run()
print(result.best_bitstring, cut_value(result.best_bitstring, edges))
print(round(result.approximation_ratio, 3))   # 0.973
```

### 5.10 Quantum kernels and QSVM

```python
import numpy as np
from qsimfr.algos import QSVM, FidelityQuantumKernel
from qsimfr.nn import ZZFeatureMap

rng = np.random.default_rng(0)
X = rng.uniform(0, np.pi, (40, 2))
y = (X[:, 0] + X[:, 1] > np.pi).astype(int)
X_test = rng.uniform(0, np.pi, (100, 2))
y_test = (X_test[:, 0] + X_test[:, 1] > np.pi).astype(int)

kernel = FidelityQuantumKernel(ZZFeatureMap(reps=2, alpha=1.0), 2)
svm = QSVM(kernel, C=10).fit(X, y)
print("train", svm.score(X, y), "test", svm.score(X_test, y_test))
```

`ProjectedQuantumKernel` and `TrainableQuantumKernel` are drop-in
alternatives. `kernel_target_alignment` scores how well a kernel suits a
dataset.

### 5.11 Trainability diagnostics

```python
from qsimfr.algos import barren_plateau_scan, expressibility
from qsimfr.nn import HardwareEfficientAnsatz, StronglyEntanglingLayers

def hea(qc, theta):
    HardwareEfficientAnsatz(layers=theta.shape[0], rotations=("ry", "rz"), entangler="cz")(qc, theta)

scan = barren_plateau_scan(hea, [2, 4, 6], param_shape=lambda n: (2 * n, n, 2),
                           num_samples=150, seed=0, param_index=None)
print("gradient variances", scan.variances)
print("decay per qubit", round(scan.decay_rate, 2))

expr = expressibility(StronglyEntanglingLayers(3), 3, num_samples=800, seed=1)
print("expressibility (KL to Haar)", round(expr.kl_divergence, 3))
```

### 5.12 Compiling for a device

```python
from qsimfr import QCircuit
from qsimfr.ir.transpiler import CouplingMap, transpile

qc = QCircuit(4)
qc.h(0).cx(0, 3).cx(1, 2).cx(0, 2)

device = CouplingMap.linear(5)
compiled = transpile(qc, coupling_map=device, basis_gates=["rz", "sx", "cx"],
                     optimization_level=2)
print(compiled.count_ops())
print("physical qubits:", compiled.layout.final)
```

Coupling maps: `CouplingMap.linear(n)`, `ring(n)`, `grid(rows, cols)`,
`heavy_hex(rows, cols)`, `full(n)`, or your own edge list.
`optimization_level` runs from 0 (route only) to 3 (most effort).

### 5.13 OpenQASM 3

```python
from qsimfr import QCircuit, Param, from_openqasm3, to_openqasm3

theta = Param("theta")
qc = QCircuit(2, 2)
qc.h(0).crz(theta, 0, 1).measure_all(add_bits=False)

text = to_openqasm3(qc)
print(text)
assert from_openqasm3(text) == qc      # the round trip is exact
```

### 5.14 Running on an emulated or remote QPU

`get_device` creates any device by name. The same circuit and measurements run
on all of them:

```python
from qsimfr import QCircuit, Z, counts, expval
from qsimfr.runtime import HybridExecutor, get_device

bell = QCircuit(2)
bell.h(0).cx(0, 1)

qpu = get_device("qpu.mock", topology="heavy_hex", rows=1, cols=1, shots=4000, seed=7)
zz, bits = HybridExecutor(qpu).run(bell, [expval(Z(0) @ Z(1)), counts()])
print(float(zz), bits)     # about 0.92, mostly '00' and '11'
```

| Device name | What it is |
| --- | --- |
| `sim.statevector` | exact simulation, optionally with shots |
| `sim.density` | density-matrix simulation with a `noise_model=` |
| `qpu.mock` | hardware emulator with calibrated T1/T2, gate and readout errors |
| `qpu.openqasm` | a remote QPU reached over REST (`url=`) or gRPC (`transport="grpc", address=`) |

Useful QPU options:

- `quality=` scales the emulator's errors (0 means noiseless);
- `mitigate_readout=True` corrects readout errors;
- `budget=ShotBudget(total=...)` caps the total shots a study may spend.

To use a running studio as a remote QPU:

```text
get_device("qpu.openqasm", url="http://127.0.0.1:8765/qpu", shots=1000)
```

Your own hardware or service can join the same way by implementing the small
job protocol in `ARCHITECTURE.md` (target, submit job, poll job).

---

## 6. Doing research with QsimFR

### 6.1 A recommended workflow

1. **State the question.** For example: "Does a hardware-efficient ansatz
   train better than a strongly-entangling one for this dataset under
   realistic noise?"
2. **Prototype in the studio.** Build the circuit, look at its state, try the
   noisy and emulated targets, and run the diagnostics. Export the circuit as
   Python when it looks right.
3. **Script the study.** Turn the exported script into an experiment that
   loops over the settings you want to compare.
4. **Check trainability first.** Run `barren_plateau_scan` and
   `expressibility` on each candidate circuit before long training runs.
5. **Train on the exact simulator** with `diff_method="adjoint"` or
   `"backprop"` for speed.
6. **Test robustness.** Re-evaluate the trained parameters on `sim.density`
   with a noise model, then on `qpu.mock`, then with mitigation (ZNE or
   readout correction).
7. **Report** the numbers from step 6, with seeds, versions and settings.

### 6.2 Example study: noise robustness of a variational model

This script trains VQE on the exact simulator, then measures how the energy
degrades as gate noise rises, and how much ZNE recovers:

```python
from qsimfr.algos import VQE, h2_minimal_basis
from qsimfr.nn import UCCSD
from qsimfr.simulators import DensityMatrixSimulator, NoiseModel
from qsimfr.simulators.mitigation import zne

h2 = h2_minimal_basis()
H = h2.qubit_hamiltonian()
vqe = VQE(H, UCCSD(num_electrons=2)).run()
circuit = vqe.circuit
exact = h2.exact_energy()

print(f"{'p2':>6} {'noisy':>10} {'zne':>10}")
for p2 in (0.0, 0.005, 0.01, 0.02):
    sim = DensityMatrixSimulator(noise_model=NoiseModel.depolarizing(p2 / 10, p2))
    executor = lambda c, sim=sim: sim.expval(c, H)  # noqa: E731
    noisy = executor(circuit)
    mitigated = zne(executor, circuit, scales=(1, 3, 5), seed=0).value
    print(f"{p2:6.3f} {noisy - exact:10.5f} {mitigated - exact:10.5f}")
```

The columns are energy errors in Hartree, so a smaller value is better.

### 6.3 Other study ideas

| Question | Tools |
| --- | --- |
| Which ansatz is most trainable at scale? | `barren_plateau_scan`, `expressibility`, `entangling_capability` |
| How does QAOA quality grow with depth? | `QAOA(..., reps=p)` for p = 1, 2, 3, … and `approximation_ratio` |
| Do quantum kernels suit my dataset? | `FidelityQuantumKernel`, `ProjectedQuantumKernel`, `kernel_target_alignment`, `QSVM` |
| How much does device wiring cost? | `transpile` on `linear`, `grid` and `heavy_hex` maps, then compare `count_ops()` |
| Which gradient method is cheapest? | `benchmarks/bench_gradients.py`, or time `model.jacobian` with each `diff_method` |
| How many shots does a result need? | run with `shots=` 100, 1000, 10000 and a `ShotBudget` |
| Does error mitigation help on my circuit? | `zne`, `pec`, `mitigate_readout=True` |

### 6.4 Making results reproducible

- Pass `seed=` to every simulator, device and algorithm that takes one.
- Record `qsimfr.__version__`, and the Python, NumPy and PyTorch versions.
- Save circuits with `to_openqasm3` next to your results, so anyone can rerun
  them.
- Rerun the checks before reporting: `pytest -q` and
  `python benchmarks/run_all.py --quick`.
- Report timings as indicative, with the machine they came from.

### 6.5 Citing QsimFR

If QsimFR helps your research, please cite the paper in
[`paper/qsimfr_paper.pdf`](../paper/qsimfr_paper.pdf) and the repository,
<https://github.com/tedo001/QsimFR>.

---

## 7. Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: qsimfr` | Run `pip install -e .` in the repository folder. |
| `ModuleNotFoundError: torch` | Install the extra: `pip install -e ".[torch]"`. |
| `qsimfr-studio: command not found` | Install the extra: `pip install -e ".[studio]"`. |
| The studio does not open | Check the port in the start-up message, or start with another `--port`. |
| Results differ between runs | Pass `seed=` and use `shots=None` for exact values. |
| Simulation is slow or runs out of memory | State vectors double in size per qubit. Stay below about 25 qubits, and below about 12 for density matrices. |
| `BudgetExceededError` | The study used more shots than its `ShotBudget` allows. Raise `total` or lower `shots`. |
| A QPU call returns HTTP 401 | Pass the server's token: `get_device("qpu.openqasm", url=..., token=...)`. |
| Gradients are all close to zero | You may be in a barren plateau. Check with `barren_plateau_scan`, then use fewer layers or a local cost. |

---

## 8. Quick reference

| Task | Code |
| --- | --- |
| New circuit | `QCircuit(num_qubits, num_clbits=0)` |
| Symbolic angle | `Param("name")`, `param_array("w", shape)` |
| Observable | `Z(0) @ Z(1)`, `0.5 * X(0) + Y(1)`, `Hermitian(matrix, wires)` |
| Exact run | `StatevectorSimulator().run(qc, expval(obs), bindings)` |
| Noisy run | `DensityMatrixSimulator(noise_model=nm).run(qc, ...)` |
| Any device | `HybridExecutor(get_device(name, **options)).run(qc, measurements)` |
| Differentiable function | `@qkernel(num_qubits=n, diff_method="adjoint")` |
| PyTorch layer | `HybridQNNLayer(circuit, {"w": shape}, num_qubits=n)` |
| Compile | `transpile(qc, coupling_map=CouplingMap.grid(3, 3), optimization_level=2)` |
| OpenQASM 3 | `to_openqasm3(qc)`, `from_openqasm3(text)` |
| Mitigate | `zne(executor, qc)`, `pec(executor, qc, p1, p2)` |
| Studio | `qsimfr-studio --port 8765` |

For the design behind each part, see [ARCHITECTURE.md](../ARCHITECTURE.md).
