# QsimFR architecture

QsimFR is a hybrid classical–quantum machine-learning stack. One intermediate
representation (IR) feeds the simulators, the gradient engines, the QPU bridge
and the studio, so a circuit written once can be differentiated on a CPU or
GPU, compiled for a device topology, or submitted as OpenQASM 3 to any
open-standard QPU endpoint.

```
                     ┌────────────────────────────── qsimfr.studio ──────────────────────────────┐
                     │  REST API (FastAPI) + browser UI: compose, run, inspect, export            │
                     └───────────────────────────────────────┬────────────────────────────────────┘
                                                             │
  qsimfr.algos ── VQE / ADAPT, QAOA, QSVM, kernels, QGAN, transfer learning, QRL, diagnostics
        │
  qsimfr.nn ───── templates (encodings, ansätze) + HybridQNNLayer (torch.nn.Module)
        │
  qsimfr.autodiff ── adjoint · parameter-shift · SPSA · finite differences · torch bridge
        │
  qsimfr.runtime ─── @qkernel → HybridExecutor → Device
        │               ├─ sim.statevector   (qsimfr.simulators.statevector)
        │               ├─ sim.density       (qsimfr.simulators.density_matrix)
        │               ├─ qpu.mock          (NoisyHardwareEmulator)
        │               └─ qpu.openqasm      (BaseQPUBackend: REST / gRPC transports)
        │
  qsimfr.ir ──────── QCircuit · QGate · Param · Observable · measurements · pulse
                     OpenQASM 3 emitter/parser · transpiler (layout, routing, synthesis)
```

Dependencies point downward only. `qsimfr.ir` needs nothing but NumPy and
SciPy; PyTorch is optional everywhere and is imported lazily.

---

## 1. Intermediate representation — `qsimfr.ir`

### Conventions

* **Qubit order:** qubit 0 is the most significant bit. A state on `n` qubits
  is a tensor of shape `(batch, 2, …, 2)`, and axis `q + 1` is qubit `q`.
  Bitstrings are written qubit 0 first.
* **Classical bits:** registers are contiguous slices of one flat bit array.
  For a register condition `reg == v`, bit `i` of `v` is register bit `i`.

### Parameters (`params.py`)

`Param` is a named symbol with identity semantics. Two `Param("x")` objects are
different symbols. Arithmetic builds an immutable expression tree:

* nodes: `Add`, `Mul`, `Div`, `Pow`, `Neg`, `Func`, `Atan2`;
* constants are folded as the tree is built;
* NumPy ufuncs dispatch to expression methods, so `np.sin(param_array(...))`
  stays symbolic.

Every node supports:

* `evaluate(bindings, backend)` — NumPy or torch, scalar or batched;
* symbolic `diff(p)`;
* `substitute`;
* `to_qasm()` — exact `pi` fractions are printed as such.

`ParameterVector` and `param_array` create indexed symbols named `x[i]` or
`x[i,j]`.

### Gates (`gates.py`)

A `QGate` is a stateless definition: name, qubit count, parameter count, a
batched matrix (or diagonal) builder, an optional decomposition and an inverse
rule. Parameters may be scalars or `(B,)` arrays/tensors; matrices then have
shape `(B, d, d)`.

Each parametric gate declares the spectrum of its generator. Two things are
derived from it automatically:

* a general **parameter-shift rule** — equidistant frequencies `{ω, 2ω, …, Rω}`
  give `2R` shifted evaluations;
* an **analytic matrix derivative**
  `∂U = (ω/2)[U(θ + π/2ω) − U(θ − π/2ω)]`, used by the adjoint engine.

Gate families:

* **Library:** the OpenQASM 3 standard gates plus `iswap`, `rxx`, `ryy`,
  `rzz`, `gphase`.
* **Modifier wrappers:** `ControlledGate` (arbitrary control states),
  `InverseGate`, `PowerGate`. They map one-to-one onto the `ctrl @`,
  `negctrl @`, `inv @` and `pow(k) @` modifiers.
* **Data-defined:** `UnitaryGate` (dense matrix with a label), `PauliExpGate`
  (`exp(−iθ/2 P)` for any Pauli word) and `CompositeGate` (a user `gate`
  definition with formal parameters).

### Circuits (`circuit.py`)

A `QCircuit` holds named quantum/classical registers and an instruction list:

* `GateOp(gate, qubits, params, annotations)`
* `Measurement(qubit, clbit)` — may appear mid-circuit
* `Reset`, `Barrier`, `Delay(duration)`
* `IfElse(condition, true_body, false_body)` — classical feed-forward; the
  bodies are instruction lists

Builders such as `with qc.if_test((c, 1)): … with qc.else_(): …` create nested
scopes. Circuit-level fields carry:

* a symbolic global phase;
* pulse calibrations;
* metadata;
* the `Layout` recorded by the transpiler.

Operations include `bind`, `inverse`, `compose`, `decompose`, `to_matrix`, a
structural `==` and a text drawer.

### Observables and measurements

* `Observable`: a sparse sum of Pauli strings with complex coefficients,
  closed under `+ − * @ **` and commutators. Built with `X(0) @ Z(1)` or
  `Observable.from_string("0.5*Z0 Z1 - X0")`.
* `Hermitian`: an arbitrary dense observable on chosen wires.
* `group_commuting()` / `qwc_groups()` partition terms into qubit-wise
  commuting groups, so a QPU needs one basis change per group.
* Measurement processes: `expval`, `var`, `probs`, `sample`, `counts`,
  `state`, `density_matrix`. They describe what a kernel returns; the device
  decides how to compute it (exact or from shots).

### Pulse level (`pulse.py`)

* Ports, frames and waveforms (`Gaussian`, `Drag`, `Constant`,
  `GaussianSquare`).
* `Play`, `ShiftPhase`, `SetFrequency`, `ShiftFrequency`, `PulseDelay` and
  `Capture` instructions, assembled into a `PulseSchedule`.
* A `Calibration` binds a schedule to a gate on physical qubits and prints as
  an OpenPulse `defcal`.
* `default_calibrations` generates a generic DRAG / cross-resonance set for
  the emulator.

### OpenQASM 3 (`qasm3/`)

* **Lexer:** hand-written.
* **Parser:** recursive descent, covering:
  * declarations: `qubit`, `bit`, `qreg`, `creg`, `const`, `input`, `output`
    and classical declarations;
  * `gate` definitions, gate modifiers, register broadcasting and physical
    qubits `$n`;
  * `measure` (both syntaxes), `reset`, `barrier`, `delay` and `box`;
  * `if`/`else` with `==`, `!=`, `!`, `&&` and whole-register comparison;
  * `for` loops over ranges and sets (unrolled);
  * `defcalgrammar`, `cal` and `defcal` blocks.
* **Emitter:** prints the IR back out.

The round trip `from_openqasm3(to_openqasm3(c)) == c` is **lossless**. When a
construct has no first-class QASM spelling, the emitter adds annotations,
which any standard-conforming consumer can ignore:

| IR feature | QASM 3 form |
|---|---|
| symbolic parameter `x[0]` | `@qsimfr.param_name "x[0]"` + `input float[64] x_0;` |
| dense `UnitaryGate` | exact gate definition synthesized from the matrix, preceded by `@qsimfr.unitary <base64>` so the matrix is restored bit-for-bit |
| `PauliExpGate`, `iswap`, `rzz`, … | emitted `gate` definitions that the parser maps back onto the library |
| global phase | `gphase(…)` |

### Transpiler (`transpiler/`)

A `Target` describes the device: basis gates, `CouplingMap` (linear, ring,
full, grid, heavy-hex or custom, optionally directed) and gate durations.
`transpile()` builds a `PassManager` whose content grows with the optimization
level:

| pass | level | role |
|---|---|---|
| `Unroll` | 0+ | expand to ≤ 2-qubit library gates (multi-controlled gates, dense unitaries via Quantum Shannon Decomposition) |
| `CancelInverses`, `MergeRotations` | 1+ | peephole cancellation of inverse pairs and merging of same-axis rotations (symbolic angles allowed) |
| `Fuse2Q("resynth")` | 2+ | collect maximal two-qubit blocks, re-synthesise each with the minimum number of CNOTs |
| `SabreLayoutRouting` | 0+ | layout search and SWAP insertion (below) |
| `BasisTranslator` | 0+ | rewrite into `{rz, sx, x}` / `{rz, ry}` / `{rz, rx}` / `{u3}` + one of `cx`, `cz`, `iswap` |
| `GateDirection` | directed maps | flip two-qubit gates with local Hadamards |
| `Optimize1Q` | 1+ | merge single-qubit runs and resynthesise them in the native basis |
| `CheckMap` | always | assert every two-qubit gate sits on a coupling edge |

**Two-qubit synthesis**

* A KAK (Cartan) decomposition in the magic basis gives interaction
  coefficients `(a, b, c)`.
* The number of CNOTs required (0–3) follows from them.
* The canonical core is built from exact templates. The 3-CNOT form realises
  `exp(i(aXX + bYY + cZZ))` directly; the 2-CNOT form covers `c = 0` classes.
* Local corrections are recovered by matching the template's own KAK form.
* Every synthesis is checked numerically before it is used.

**Routing**

The router uses a SABRE-style heuristic:

* a front layer;
* an extended lookahead window with weight `W`;
* a decay penalty on recently swapped qubits;
* an escape move that routes along a shortest path when the heuristic stalls.

The initial layout comes from alternating forward and backward routing passes
over several random trials. `IfElse` bodies are routed in place. Any SWAPs
inside a body are then undone with a permutation router on a spanning tree,
so the layout after the block does not depend on which branch ran. The
result records `Layout(initial, final)`, which the runtime uses to translate
measurement results back to logical qubits.

---

## 2. Simulators — `qsimfr.simulators`

Both simulators share a compiled *program*: a flat list of kernels with
pre-resolved wires. Each kernel's parameters point into a slot array
`theta[B, n_slots]` built by evaluating the circuit's symbolic parameters for
a batch of inputs. Parameter broadcasting is therefore one batched tensor
operation, and the gradient engines can differentiate with respect to slots
and chain to the user's parameters symbolically.

* **State vector** (`statevector.py`): state tensor `(B, 2, …, 2)`.
  * Gates are applied by moving target axes last and doing one batched matrix
    product. Diagonal gates use a broadcast multiply.
  * The same code runs on NumPy, or on PyTorch on any accelerator, through a
    small backend shim.
  * Mid-circuit measurement, reset and feed-forward are simulated exactly by
    branching over outcomes with their probabilities, or by sampling a
    trajectory per shot.
* **Density matrix** (`density_matrix.py`): `ρ` is stored as a `2n`-axis
  tensor; a unitary applies as `UρU†`.
  * Kraus channels: depolarizing, amplitude damping, phase damping, thermal
    relaxation (`T1`, `T2`, duration), bit/phase flip, Pauli and readout
    error.
  * A `NoiseModel` attaches channels after gates (by name and qubit) and
    during idle periods.
  * The `lindblad` module integrates `dρ/dt = −i[H, ρ] + Σ_k D[L_k]ρ` with an
    adaptive Runge–Kutta (Dormand–Prince) scheme for continuous-time studies.
* **Error mitigation** (`mitigation.py`):
  * zero-noise extrapolation with global or local unitary folding, followed by
    Richardson, linear, polynomial or exponential extrapolation;
  * probabilistic error cancellation for Pauli/depolarizing noise
    (quasi-probability sampling of Pauli insertions);
  * readout mitigation lives in the runtime.

## 3. Runtime — `qsimfr.runtime`

* `@qkernel(device=..., shots=..., diff_method=...)` turns a Python function
  that builds gates on a `QCircuit` and returns measurement processes into a
  callable. Classical arguments (NumPy arrays or torch tensors) are traced
  into `Param` slots once, so repeated calls reuse the compiled program.
* `HybridExecutor` splits work between the two sides:
  * the classical side runs in the caller's framework;
  * the quantum side is batched by parameter set and sent to a `Device`;
  * for torch inputs, a custom `autograd.Function` connects the quantum
    gradient engine to the classical graph.
* **Devices:**
  * `sim.statevector` and `sim.density` — exact, or shot-sampled when `shots`
    is set;
  * `qpu.mock` — a `NoisyHardwareEmulator` built from a calibration:
    coupling graph, `T1`/`T2`, gate errors, readout matrices, durations. Every
    job goes through the real QPU path: OpenQASM 3 → parse → transpile to the
    target → noisy simulation with idle relaxation → counts;
  * `qpu.openqasm` — `BaseQPUBackend` plugins speaking an open job protocol
    over REST (JSON) or gRPC, with the program as OpenQASM 3.
* **Shot workflows:**
  * the asynchronous `JobQueue` (asyncio) submits jobs concurrently with
    retries and status polling;
  * `ShotBudget` enforces per-run and per-group shot limits and splits shots
    across commuting groups in proportion to their coefficient weight;
  * `ReadoutMitigator` builds a tensored or full confusion matrix from
    calibration circuits and inverts it with a constrained least-squares
    correction.

## 4. Differentiation — `qsimfr.autodiff`

| engine | cost | applies to |
|---|---|---|
| `adjoint` | one forward + one backward sweep | exact state-vector expectation values |
| `parameter_shift` | `2R` circuits per parameter | any device, shots included |
| `spsa` | 2 circuits per estimate | noisy, high-dimensional problems |
| `finite_diff` | `n + 1` circuits | reference |
| `backprop` | native autograd through the torch simulator | small exact simulations |

Engines differentiate with respect to slots. The chain rule through symbolic
expressions (`theta_slot = f(x, w)`) is applied with `ParamExpr.diff`, or by
torch when the inputs are tensors.

## 5. Neural-network layer — `qsimfr.nn`

* **Templates** are small callables that append gates to a circuit and
  accept numbers, arrays or symbolic parameters, so they work inside
  `@qkernel` and stay differentiable:
  * encodings: `AngleEncoding`, `AmplitudeEncoding`, `IQPEncoding`,
    `ZZFeatureMap`;
  * ansätze: `HardwareEfficientAnsatz`, `StronglyEntanglingLayers`,
    `QCNNLayer`/`QCNN` (shared convolution + pooling stages) and `UCCSD`.
* **`AmplitudeEncoding`** is exact state preparation. A tree of uniformly
  controlled RY rotations has angles `2 atan2(||right||, ||left||)` per block,
  so normalisation is implicit and symbolic inputs remain differentiable.
  Complex inputs add a tree of uniformly controlled RZ phases. Multiplexors
  use the recursive split `UC(a) = UC(mean) · CX · UC(diff) · CX`.
* **`UCCSD`** builds spin-conserving excitations from a Hartree–Fock
  reference. Each generator `K = i (T − T†)` is mapped with Jordan–Wigner
  (`qsimfr.ir.fermion`). Its Pauli terms commute, so `exp(−iθK)` is an exact
  product of Pauli exponentials.
* **`HybridQNNLayer`** is a `torch.nn.Module` that owns the trainable
  weights:
  * it maps `(batch, features)` to the concatenated outputs of the
    circuit's measurements;
  * it backpropagates natively on simulators, or through the adjoint,
    parameter-shift or SPSA engine on other targets;
  * inputs are cast to `float64` internally and outputs back to the input
    dtype.

## 6. Algorithms — `qsimfr.algos`

* **Optimisers:**
  * `minimize` wraps SciPy methods;
  * built-in Adam, gradient descent and SPSA for shot-noisy objectives.
* **Chemistry and VQE:**
  * `ElectronicProblem` turns spatial-orbital integrals into
    Jordan–Wigner Hamiltonians;
  * `h2_minimal_basis()` is the reference two-electron problem;
  * `VQE` minimises `⟨H⟩` over any template or ansatz function, with
    gradients from the executor.
* **`AdaptVQE`** grows the ansatz from a fermionic or qubit-excitation pool:
  * it picks the generator with the largest `|⟨i[G, H]⟩|`;
  * it re-optimises all angles with warm starts;
  * it stops on a gradient or energy tolerance.
* **`QAOA`:**
  * works on any diagonal cost Hamiltonian (`maxcut_hamiltonian`), with
    an X or custom mixer;
  * starts from linear-ramp initial angles;
  * reports the approximation ratio against brute-force optima for small
    problems.
* **Kernels:**
  * `FidelityQuantumKernel` uses statevectors on exact simulators and the
    compute–uncompute circuit on shot-based and QPU targets;
  * `ProjectedQuantumKernel` is a Gaussian on single-qubit Bloch vectors;
  * `TrainableQuantumKernel` maximises kernel-target alignment by
    backprop;
  * `QSVM` is a C-SVM solved by SMO with maximal-violating-pair working
    sets.
* **Hybrid models:**
  * `HybridQGAN`: a Born-machine generator against an MLP discriminator,
    with exact-expectation or minibatch training;
  * `QuantumTransferLearning`: a frozen feature extractor plus a dressed
    quantum circuit;
  * `QuantumPolicy` + `REINFORCE`, with the dependency-free `ChainWalk` and
    `GridWorld` environments.
* **`diagnostics`:**
  * `barren_plateau_scan`: gradient variance versus qubit count, with an
    exponential decay fit, for global or local costs;
  * `expressibility`: KL divergence of the fidelity distribution from the
    Haar distribution `(N−1)(1−F)^(N−2)`;
  * `entangling_capability`: mean Meyer–Wallach `Q`.

## 7. Studio — `qsimfr.studio`

`qsimfr-studio` (or `python -m qsimfr.studio.server`) starts a FastAPI app on
`http://127.0.0.1:8765`. The browser UI is plain HTML, CSS and JavaScript with
no external assets. The UI is a thin client: every view comes from a JSON endpoint
in `service.py`, which does not depend on FastAPI and can be called directly.

**Composer.** Gates are picked from a palette and clicked onto wires, one click
per qubit with controls first. Gates fall into ASAP columns. An inspector edits
angles: numbers, or expressions such as `phi/2` that create symbolic
parameters, each of which gets a slider. Gates can also be reordered or deleted.
Imported OpenQASM 3 loads back into the composer when it only uses palette
gates. Otherwise, for example with mid-circuit feed-forward, it runs as
imported.

**Targets.**

| Target | Engine | Settings |
| --- | --- | --- |
| Ideal | state vector, or density matrix when the program has resets, feed-forward or gates after measurement | — |
| Noisy | density matrix | depolarizing 1q/2q error, readout error, optional T1/T2 |
| Emulated QPU | `NoisyHardwareEmulator` on a synthetic calibrated device | linear, grid or heavy-hex topology; error scale |

With the emulated target the circuit is routed and basis-translated. The Device
tab then shows the compiled program, its two-qubit gate count, its schedule
length (from the calibrated gate times) and the qubits it used on the coupling
graph.

**Views.**

* State: Bloch vectors per qubit, amplitudes, purity and expectation values of
  typed observables.
* Density matrix: Re and Im ρ as diverging heatmaps.
* Histogram: sampled counts against the exact distribution, plus the Hellinger
  fidelity on the emulated QPU.
* Diagnostics: gradient variance against width for global and local costs (a
  barren-plateau scan), expressibility (KL against Haar) and Meyer–Wallach
  entangling capability.
* Hybrid pipeline: trains a scaler → encoding → ansatz → ⟨Z⟩ → linear
  classifier on a toy dataset and shows loss, accuracy and the decision map.
* Export: OpenQASM 3 and runnable Python.

Every chart has a table view and works in light and dark themes.

**Open QPU endpoint.** The same server exposes the REST job protocol under
`/qpu/v1` (`GET target`, `POST jobs`, `GET jobs/{id}`, optional bearer
token), backed by an emulated device. So
`get_device("qpu.openqasm", url="http://127.0.0.1:8765/qpu")` treats the
studio as a remote QPU. Infinite coherence times travel as `null`, which keeps
the payload standard JSON.

| Route | Purpose |
| --- | --- |
| `GET /api/info`, `/api/gates`, `/api/topology` | version and limits, palette, device graph with calibration |
| `POST /api/simulate` | circuit or QASM, bindings, target, shots, observables → every view |
| `POST /api/qasm/export`, `/api/qasm/import`, `/api/export/python` | conversions |
| `POST /api/diagnostics`, `/api/pipeline` | trainability analysis, hybrid training |

## 8. Verification

`tests/` checks:

* state fidelity `|⟨ψ₁|ψ₂⟩|² > 1 − 1e−10` between simulators and reference
  matrices;
* `Tr ρ = 1` under every channel;
* lossless QASM 3 round trips;
* routed circuits: every two-qubit gate sits on a coupling edge, and the
  circuit equals the original once the recorded initial and final layouts are
  accounted for;
* gradients from every engine agree, and torch autograd backpropagates through
  the adjoint and parameter-shift engines.

`benchmarks/` times simulation, gradients and compilation as width and depth
grow. Every script also asserts its own correctness property, and
`tests/test_benchmarks.py` runs each one in `--quick` mode:

| Script | Measures | Asserts |
| --- | --- | --- |
| `bench_simulators.py` | state-vector width and batch scaling, density matrix with and without noise | fidelity > 1 − 1e−10, Tr ρ = 1 |
| `bench_gradients.py` | adjoint, parameter-shift and SPSA Jacobians; torch backward through `QKernel` | engines agree to 1e−8 |
| `bench_transpiler.py` | SWAPs, CX count, depth and compile time on linear, grid and heavy-hex | CX only on coupling edges; output distribution unchanged |
| `bench_qasm.py` | export and parse throughput for symbolic, numeric and feed-forward programs | lossless round trip |
