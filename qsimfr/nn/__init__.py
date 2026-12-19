"""Quantum neural-network building blocks: encodings, ansatze and PyTorch layers."""

from .templates import (
    QCNN,
    UCCSD,
    AmplitudeEncoding,
    AngleEncoding,
    HardwareEfficientAnsatz,
    IQPEncoding,
    QCNNLayer,
    StronglyEntanglingLayers,
    Template,
    ZZFeatureMap,
    apply_pauli_rotation,
    entangling_pairs,
    multiplexed_rotation,
)

__all__ = [
    "Template",
    "AngleEncoding",
    "AmplitudeEncoding",
    "IQPEncoding",
    "ZZFeatureMap",
    "HardwareEfficientAnsatz",
    "StronglyEntanglingLayers",
    "QCNNLayer",
    "QCNN",
    "UCCSD",
    "entangling_pairs",
    "multiplexed_rotation",
    "apply_pauli_rotation",
    "HybridQNNLayer",
]


def __getattr__(name):
    if name == "HybridQNNLayer":
        from .torch_layer import HybridQNNLayer

        return HybridQNNLayer
    raise AttributeError(f"module 'qsimfr.nn' has no attribute {name!r}")
