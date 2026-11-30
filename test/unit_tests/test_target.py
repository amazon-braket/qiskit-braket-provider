"""Tests for target construction edge cases."""

from braket.circuits import Gate, QubitSet
from braket.device_schema import DeviceActionType
from braket.ir.openqasm.modifiers import Inverse
from braket.pulse import PulseSequence
from qiskit_braket_provider.providers.target import (
    aws_device_to_target,
    gateset_from_properties,
    local_simulator_to_target,
)

from .mocks import (
    mock_calibrated_rigetti_device,
    mock_iqm_device,
    mock_simulator_device,
)


def test_simulator_target_with_non_control_modifiers_only():
    """Simulator target skips non-Control modifiers and omits derived controlled gates."""
    device = mock_simulator_device()
    action = device.properties.action[DeviceActionType.OPENQASM]
    action.supportedOperations = ["x"]
    action.supportedModifiers = [Inverse(name="inv")]

    target = local_simulator_to_target(device)

    assert "x" in target.operation_names
    assert "cx" not in target.operation_names


def test_gateset_from_properties_skips_non_control_modifiers():
    """gateset_from_properties skips non-Control modifiers when finding max_control."""
    device = mock_simulator_device()
    action = device.properties.action[DeviceActionType.OPENQASM]
    action.supportedOperations = ["x"]
    action.supportedModifiers = [Inverse(name="inv")]

    gateset = gateset_from_properties(action)

    assert gateset == {"x"}


def test_qpu_target_with_measure_in_native_gate_set():
    """QPU target handles 'measure' already present in nativeGateSet."""
    device = mock_iqm_device()
    device.properties.paradigm.nativeGateSet = ["r", "cz", "measure"]

    target = aws_device_to_target(device)

    assert "measure" in target.operation_names


def test_qpu_target_ignores_unmapped_calibrated_gate():
    """QPU target skips calibrated gates that have no Qiskit gate mapping."""
    device = mock_calibrated_rigetti_device()

    class _UnknownGate(Gate):
        def __init__(self) -> None:
            super().__init__(qubit_count=1, ascii_symbols=["unknown"])

        @property
        def name(self) -> str:
            return "unknown_unmapped_gate"

    unknown_gate = _UnknownGate()
    pulse_sequences = dict(device.gate_calibrations.pulse_sequences)
    pulse_sequences[unknown_gate, QubitSet([1])] = PulseSequence()
    device.gate_calibrations.pulse_sequences = pulse_sequences

    target = aws_device_to_target(device)

    assert "unknown_unmapped_gate" not in target.operation_names
