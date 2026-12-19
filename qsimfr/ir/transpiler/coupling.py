"""Device connectivity graphs."""

from __future__ import annotations

from collections import deque
from typing import Iterable, Sequence

import numpy as np

__all__ = ["CouplingMap"]


class CouplingMap:
    """Undirected (default) or directed qubit connectivity graph."""

    def __init__(self, num_qubits: int, edges: Iterable[tuple[int, int]] = (), *, directed: bool = False,
                 name: str = "custom"):
        self.num_qubits = int(num_qubits)
        self.directed = directed
        self.name = name
        self._edges: set[tuple[int, int]] = set()
        self._adj: list[set[int]] = [set() for _ in range(self.num_qubits)]
        for a, b in edges:
            self.add_edge(int(a), int(b))
        self._dist: np.ndarray | None = None
        self._positions: dict[int, tuple[float, float]] | None = None

    # ---- construction --------------------------------------------------------
    def add_edge(self, a: int, b: int) -> None:
        if a == b:
            raise ValueError("self loops are not allowed")
        if not (0 <= a < self.num_qubits and 0 <= b < self.num_qubits):
            raise ValueError(f"edge ({a}, {b}) out of range")
        self._edges.add((a, b))
        if not self.directed:
            self._edges.add((b, a))
        self._adj[a].add(b)
        self._adj[b].add(a)
        self._dist = None

    def _with_positions(self, pos: dict[int, tuple[float, float]]) -> "CouplingMap":
        self._positions = {int(k): (float(x), float(y)) for k, (x, y) in pos.items()}
        return self

    @classmethod
    def linear(cls, n: int) -> "CouplingMap":
        cm = cls(n, [(i, i + 1) for i in range(n - 1)], name=f"linear-{n}")
        return cm._with_positions({i: (i, 0) for i in range(n)})

    @classmethod
    def ring(cls, n: int) -> "CouplingMap":
        return cls(n, [(i, (i + 1) % n) for i in range(n)], name=f"ring-{n}")

    @classmethod
    def full(cls, n: int) -> "CouplingMap":
        return cls(n, [(i, j) for i in range(n) for j in range(i + 1, n)], name=f"full-{n}")

    @classmethod
    def grid(cls, rows: int, cols: int) -> "CouplingMap":
        edges = []
        for r in range(rows):
            for c in range(cols):
                q = r * cols + c
                if c + 1 < cols:
                    edges.append((q, q + 1))
                if r + 1 < rows:
                    edges.append((q, q + cols))
        cm = cls(rows * cols, edges, name=f"grid-{rows}x{cols}")
        return cm._with_positions({r * cols + c: (c, r) for r in range(rows) for c in range(cols)})

    @classmethod
    def heavy_hex(cls, rows: int = 1, cols: int = 2) -> "CouplingMap":
        """Heavy-hexagon lattice: a honeycomb of ``rows x cols`` hexagons whose
        every edge carries an extra (degree-2) qubit; maximum degree 3."""
        width = 2 * cols + 2
        nodes = {(i, j) for i in range(rows + 1) for j in range(width)}
        edges = set()
        for i in range(rows + 1):
            for j in range(width - 1):
                edges.add(((i, j), (i, j + 1)))
        for i in range(rows):
            for j in range(width):
                if (i + j) % 2 == 0:
                    edges.add(((i, j), (i + 1, j)))
        # prune dangling vertices
        changed = True
        while changed:
            changed = False
            deg = {v: 0 for v in nodes}
            for a, b in edges:
                deg[a] += 1
                deg[b] += 1
            for v, d in deg.items():
                if d <= 1:
                    nodes.discard(v)
                    edges = {e for e in edges if v not in e}
                    changed = True
        order = sorted(nodes)
        index = {v: k for k, v in enumerate(order)}
        n = len(order)
        out_edges = []
        pos = {index[v]: (2.0 * v[1], 2.0 * v[0]) for v in order}
        for a, b in sorted(edges):
            mid = n
            n += 1
            out_edges.append((index[a], mid))
            out_edges.append((mid, index[b]))
            pos[mid] = (float(a[1] + b[1]), float(a[0] + b[0]))
        return cls(n, out_edges, name=f"heavy-hex-{rows}x{cols}")._with_positions(pos)

    @classmethod
    def from_name(cls, name: str, n: int | None = None) -> "CouplingMap":
        """``"linear"``, ``"ring"``, ``"full"``, ``"grid"`` (n = rows*cols, square-ish) or ``"heavy_hex"``."""
        key = name.lower().replace("-", "_")
        if key == "linear":
            return cls.linear(n or 5)
        if key == "ring":
            return cls.ring(n or 5)
        if key == "full":
            return cls.full(n or 5)
        if key == "grid":
            n = n or 9
            rows = int(np.floor(np.sqrt(n)))
            while n % rows:
                rows -= 1
            return cls.grid(rows, n // rows)
        if key in ("heavy_hex", "heavyhex"):
            return cls.heavy_hex(1, 2) if (n or 0) <= 21 else cls.heavy_hex(2, 2)
        raise ValueError(f"unknown topology {name}")

    # ---- queries ------------------------------------------------------------------
    @property
    def edges(self) -> list[tuple[int, int]]:
        if self.directed:
            return sorted(self._edges)
        return sorted((a, b) for a, b in self._edges if a < b)

    def neighbors(self, q: int) -> list[int]:
        return sorted(self._adj[q])

    def has_edge(self, a: int, b: int) -> bool:
        """Directed check (same as :meth:`is_adjacent` for undirected maps)."""
        return (a, b) in self._edges

    def is_adjacent(self, a: int, b: int) -> bool:
        return b in self._adj[a]

    def degree(self, q: int) -> int:
        return len(self._adj[q])

    @property
    def distance_matrix(self) -> np.ndarray:
        if self._dist is None:
            n = self.num_qubits
            D = np.full((n, n), np.inf)
            for s in range(n):
                D[s, s] = 0
                dq = deque([s])
                while dq:
                    u = dq.popleft()
                    for v in self._adj[u]:
                        if D[s, v] == np.inf:
                            D[s, v] = D[s, u] + 1
                            dq.append(v)
            self._dist = D
        return self._dist

    def distance(self, a: int, b: int) -> float:
        return float(self.distance_matrix[a, b])

    def shortest_path(self, a: int, b: int) -> list[int]:
        prev = {a: None}
        dq = deque([a])
        while dq:
            u = dq.popleft()
            if u == b:
                break
            for v in sorted(self._adj[u]):
                if v not in prev:
                    prev[v] = u
                    dq.append(v)
        if b not in prev:
            raise ValueError(f"qubits {a} and {b} are not connected")
        path = [b]
        while path[-1] != a:
            path.append(prev[path[-1]])
        return path[::-1]

    def is_connected(self) -> bool:
        return bool(np.all(np.isfinite(self.distance_matrix)))

    def subgraph(self, qubits: Sequence[int]) -> "CouplingMap":
        idx = {q: i for i, q in enumerate(qubits)}
        return CouplingMap(len(qubits), [(idx[a], idx[b]) for a, b in self.edges if a in idx and b in idx],
                           directed=self.directed, name=f"{self.name}-sub")

    def layout(self) -> dict[int, tuple[float, float]]:
        """2-D drawing coordinates: the lattice positions of generated topologies,
        otherwise points on a circle."""
        if self._positions is not None and len(self._positions) == self.num_qubits:
            return dict(self._positions)
        n = max(self.num_qubits, 1)
        return {q: (float(np.cos(2 * np.pi * q / n)), float(np.sin(2 * np.pi * q / n)))
                for q in range(self.num_qubits)}

    def to_dict(self) -> dict:
        return {"num_qubits": self.num_qubits, "edges": [list(e) for e in self.edges],
                "directed": self.directed, "name": self.name}

    @classmethod
    def from_dict(cls, d: dict) -> "CouplingMap":
        return cls(d["num_qubits"], [tuple(e) for e in d["edges"]], directed=d.get("directed", False),
                   name=d.get("name", "custom"))

    def __repr__(self) -> str:
        return f"CouplingMap({self.name}, qubits={self.num_qubits}, edges={len(self.edges)})"
