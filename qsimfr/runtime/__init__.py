"""Hybrid runtime: kernels, executor, devices, QPU bridge and shot workflows."""

from .budget import BudgetExceededError, ShotBudget
from .devices import Device, SimulatorDevice, available_devices, get_device, register_device
from .emulator import DeviceCalibration, EmulatorResult, MockQPUBackend, NoisyHardwareEmulator
from .jobs import JobError, JobQueue, JobStatus, QPUJob
from .kernel import ExecutionStats, HybridExecutor, Pipeline, QKernel, qkernel
from .qpu import (
    BaseQPUBackend,
    GRPCTransport,
    OpenQASMBackend,
    QPUDevice,
    QPUError,
    RESTTransport,
    serve_grpc,
    serve_rest,
)
from .readout import ReadoutMitigator, project_to_simplex

__all__ = [
    "qkernel",
    "QKernel",
    "HybridExecutor",
    "Pipeline",
    "ExecutionStats",
    "Device",
    "SimulatorDevice",
    "QPUDevice",
    "get_device",
    "register_device",
    "available_devices",
    "BaseQPUBackend",
    "OpenQASMBackend",
    "RESTTransport",
    "GRPCTransport",
    "serve_rest",
    "serve_grpc",
    "QPUError",
    "DeviceCalibration",
    "NoisyHardwareEmulator",
    "EmulatorResult",
    "MockQPUBackend",
    "JobQueue",
    "JobStatus",
    "QPUJob",
    "JobError",
    "ShotBudget",
    "BudgetExceededError",
    "ReadoutMitigator",
    "project_to_simplex",
]
