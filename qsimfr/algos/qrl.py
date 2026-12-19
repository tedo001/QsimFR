"""Quantum reinforcement learning with policy gradients.

:class:`QuantumPolicy` maps an observation to action probabilities with a
variational circuit: ``softmax(beta * <Z_a>)`` over one readout qubit per
action.  :class:`REINFORCE` trains it from sampled episodes with a mean-return
baseline.  Two small dependency-free environments are included.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from ..ir.measurements import expval
from ..ir.observables import Z
from ..nn.templates import AngleEncoding, HardwareEfficientAnsatz, Template
from ..nn.torch_layer import HybridQNNLayer

__all__ = ["ChainWalk", "GridWorld", "QuantumPolicy", "REINFORCE", "TrainingLog"]


class ChainWalk:
    """States ``0..length-1``; actions 0 = left, 1 = right; reward 1 on reaching the right end.

    Observations are the binary digits of the state index.
    """

    num_actions = 2

    def __init__(self, length: int = 4, max_steps: int = 10, step_penalty: float = 0.0):
        self.length = length
        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.obs_dim = max(1, int(np.ceil(np.log2(length))))
        self.reset()

    def _obs(self) -> np.ndarray:
        return np.array([int(b) for b in format(self.pos, f"0{self.obs_dim}b")], dtype=float)

    def reset(self) -> np.ndarray:
        self.pos = 0
        self.t = 0
        return self._obs()

    def step(self, action: int):
        self.t += 1
        self.pos = max(0, self.pos - 1) if action == 0 else min(self.length - 1, self.pos + 1)
        done = self.pos == self.length - 1
        reward = 1.0 if done else -self.step_penalty
        return self._obs(), reward, done or self.t >= self.max_steps

    def optimal_return(self) -> float:
        return 1.0 - self.step_penalty * (self.length - 2)


class GridWorld:
    """Deterministic ``rows x cols`` grid with holes; actions up/right/down/left.

    Reward 1 at the goal and 0 in a hole (both terminal).  Observations are
    the binary digits of the cell index.
    """

    num_actions = 4

    def __init__(self, rows: int = 2, cols: int = 2, holes: Sequence[int] = (), goal: int | None = None,
                 max_steps: int = 10):
        self.rows, self.cols = rows, cols
        self.holes = set(holes)
        self.goal = rows * cols - 1 if goal is None else goal
        self.max_steps = max_steps
        self.obs_dim = max(1, int(np.ceil(np.log2(rows * cols))))
        self.reset()

    def _obs(self):
        return np.array([int(b) for b in format(self.cell, f"0{self.obs_dim}b")], dtype=float)

    def reset(self):
        self.cell = 0
        self.t = 0
        return self._obs()

    def step(self, action: int):
        self.t += 1
        r, c = divmod(self.cell, self.cols)
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][action]
        r = min(max(r + dr, 0), self.rows - 1)
        c = min(max(c + dc, 0), self.cols - 1)
        self.cell = r * self.cols + c
        if self.cell == self.goal:
            return self._obs(), 1.0, True
        if self.cell in self.holes:
            return self._obs(), 0.0, True
        return self._obs(), 0.0, self.t >= self.max_steps


class QuantumPolicy(torch.nn.Module):
    """``pi(a|s) = softmax(beta * <Z_a>)`` from a data-encoded variational circuit.

    Observations are encoded with ``RX(pi * s_i)`` (basis encoding for binary
    observations), optionally re-uploaded before every ansatz layer.
    """

    def __init__(self, obs_dim: int, num_actions: int, *, num_qubits: int | None = None, layers: int = 2,
                 ansatz: Template | None = None, beta: float = 1.0, trainable_beta: bool = True,
                 device: Any = "sim.statevector", diff_method: str = "best", seed: int | None = None):
        super().__init__()
        n = num_qubits or max(obs_dim, num_actions)
        if n < max(obs_dim, num_actions):
            raise ValueError("need at least max(obs_dim, num_actions) qubits")
        self.num_actions = num_actions
        self.ansatz = ansatz or HardwareEfficientAnsatz(layers=layers, rotations=("ry", "rz"), entangler="cz",
                                                        entanglement="circular" if n > 2 else "linear")
        anz = self.ansatz
        enc = AngleEncoding("X", scale=np.pi)

        def circuit(qc, s, w):
            enc(qc, s)
            anz(qc, w)
            return [expval(Z(a)) for a in range(num_actions)]

        self.layer = HybridQNNLayer(circuit, {"w": self.ansatz.shape(n)}, num_qubits=n, device=device,
                                    diff_method=diff_method, seed=seed, init="uniform")
        b = torch.tensor(float(beta), dtype=torch.float64)
        self.beta = torch.nn.Parameter(b) if trainable_beta else b

    def forward(self, obs) -> torch.Tensor:
        obs = torch.as_tensor(np.asarray(obs, dtype=float) if not torch.is_tensor(obs) else obs,
                              dtype=torch.float64)
        return torch.softmax(self.beta * self.layer(obs), dim=-1)

    @torch.no_grad()
    def act(self, obs, rng: np.random.Generator, greedy: bool = False) -> int:
        p = self.forward(obs).cpu().numpy()
        return int(np.argmax(p)) if greedy else int(rng.choice(len(p), p=p / p.sum()))


@dataclass
class TrainingLog:
    returns: list[float] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)


class REINFORCE:
    """Monte-Carlo policy gradient with a mean-return baseline."""

    def __init__(self, policy: QuantumPolicy, env, *, gamma: float = 0.9, lr: float = 0.1,
                 episodes_per_update: int = 8, seed: int | None = None):
        self.policy = policy
        self.env = env
        self.gamma = gamma
        self.episodes_per_update = episodes_per_update
        self.opt = torch.optim.Adam(policy.parameters(), lr=lr)
        self.rng = np.random.default_rng(seed)
        self.log = TrainingLog()

    def run_episode(self, greedy: bool = False):
        obs = self.env.reset()
        traj = []
        done = False
        while not done:
            a = self.policy.act(obs, self.rng, greedy=greedy)
            nxt, r, done = self.env.step(a)
            traj.append((obs, a, r))
            obs = nxt
        return traj

    def evaluate(self, episodes: int = 1, greedy: bool = True) -> float:
        return float(np.mean([sum(r for _, _, r in self.run_episode(greedy)) for _ in range(episodes)]))

    def train(self, updates: int = 30) -> TrainingLog:
        for _ in range(updates):
            obs_all, act_all, ret_all, ep_returns = [], [], [], []
            for _ in range(self.episodes_per_update):
                traj = self.run_episode()
                G = 0.0
                rets = []
                for _, _, r in reversed(traj):
                    G = r + self.gamma * G
                    rets.append(G)
                rets.reverse()
                for (o, a, _), g in zip(traj, rets):
                    obs_all.append(o)
                    act_all.append(a)
                    ret_all.append(g)
                ep_returns.append(sum(r for _, _, r in traj))
            rets_t = torch.as_tensor(ret_all, dtype=torch.float64)
            adv = rets_t - rets_t.mean()
            probs = self.policy(np.asarray(obs_all))
            logp = torch.log(probs[torch.arange(len(act_all)), torch.as_tensor(act_all)] + 1e-12)
            loss = -(logp * adv).sum() / self.episodes_per_update
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.log.returns.append(float(np.mean(ep_returns)))
            self.log.losses.append(float(loss.detach()))
        return self.log
