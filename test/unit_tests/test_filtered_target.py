"""Tests for building a target on a filtered QPU topology."""

from unittest.mock import Mock

import pytest
from networkx import DiGraph
from qiskit import QuantumCircuit, transpile

from braket.aws import AwsDevice, AwsDeviceType
from braket.device_schema import StandardizedGateModelQpuDeviceProperties
from qiskit_braket_provider import exception, to_braket
from qiskit_braket_provider.providers import FidelityType, filter_topology
from qiskit_braket_provider.providers.target import aws_device_to_target

from .mocks import mock_emulator_capabilities

GOOD = {"fidelity": 0.99, "standardError": 0.001}
BAD = {"fidelity": 0.5, "standardError": 1.0}

# Device qubit labels of a line 10 - 11 - 12 - 13 - 14
LABELS = (10, 11, 12, 13, 14)
EDGES = [(10, 11), (11, 12), (12, 13), (13, 14)]


def _one_qubit(t1: float = 30.0, gate: dict = GOOD, readout: dict = GOOD) -> dict:
    return {
        "T1": {"value": t1, "unit": "us"},
        "T2": {"value": 40.0, "unit": "us"},
        "oneQubitFidelity": [
            {"fidelityType": {"name": "RANDOMIZED_BENCHMARKING"}, **gate},
            {"fidelityType": {"name": "READOUT"}, **readout},
        ],
    }


def _two_qubit(*fidelities: dict) -> dict:
    return {
        "twoQubitGateFidelity": [
            {
                "gateName": "CZ",
                "fidelityType": {"name": "INTERLEAVED_RANDOMIZED_BENCHMARKING"},
                **fidelity,
            }
            for fidelity in fidelities
        ]
    }


def _device(one_qubit: dict | None = None, two_qubit: dict | None = None) -> Mock:
    """Return a mock QPU on ``LABELS`` and ``EDGES``, all good except the given overrides."""
    one_qubit = {q: _one_qubit() for q in LABELS} | (one_qubit or {})
    two_qubit = {edge: _two_qubit(GOOD) for edge in EDGES} | (two_qubit or {})
    capabilities = mock_emulator_capabilities()
    capabilities.standardized = StandardizedGateModelQpuDeviceProperties.parse_obj({
        "braketSchemaHeader": {
            "name": "braket.device_schema.standardized_gate_model_qpu_device_properties",
            "version": "1",
        },
        "oneQubitProperties": {str(q): props for q, props in one_qubit.items()},
        "twoQubitProperties": {f"{u}-{v}": props for (u, v), props in two_qubit.items()},
    })
    topology = DiGraph()
    topology.add_nodes_from(LABELS)
    topology.add_edges_from(EDGES + [(v, u) for u, v in EDGES])
    device = Mock(spec=AwsDevice)
    device.type = AwsDeviceType.QPU
    device.name = "MockQPU"
    device.arn = "arn:aws:braket:us-west-1::device/qpu/rigetti/MockQPU"
    device.properties = capabilities
    device.gate_calibrations = None
    device.topology_graph = topology
    return device


def test_all_characterized_keeps_whole_topology():
    device = _device()
    assert set(filter_topology(device).edges) == set(device.topology_graph.edges)


def test_uncharacterized_coupler_keeps_largest_piece():
    # 10 - 11 x 12 - 13 - 14
    topology = filter_topology(_device(two_qubit={(11, 12): _two_qubit(BAD)}))
    assert sorted(topology.nodes) == [12, 13, 14]


def test_tie_keeps_piece_with_lowest_label():
    # 10 - 11 x 12 - 13 x 14
    topology = filter_topology(
        _device(two_qubit={(11, 12): _two_qubit(BAD), (13, 14): _two_qubit(BAD)})
    )
    assert sorted(topology.nodes) == [10, 11]


def test_min_2q_fidelity():
    # 10 - 11 - 12 x 13 - 14
    device = _device(two_qubit={(12, 13): _two_qubit({"fidelity": 0.9, "standardError": 0.01})})
    assert sorted(filter_topology(device, min_2q_fidelity=0.95).nodes) == [10, 11, 12]
    # The limit is exclusive
    assert sorted(filter_topology(device, min_2q_fidelity=0.9).nodes) == [10, 11, 12]
    assert sorted(filter_topology(device, min_2q_fidelity=0.89).nodes) == list(LABELS)


def test_min_1q_fidelity_includes_readout():
    # Qubit 13 has readout 0.9
    device = _device(one_qubit={13: _one_qubit(readout={"fidelity": 0.9, "standardError": 0.01})})
    rb = FidelityType.RANDOMIZED_BENCHMARKING
    readout = FidelityType.READOUT
    assert sorted(filter_topology(device, min_1q_fidelity=0.95).nodes) == [10, 11, 12]
    assert sorted(filter_topology(device, min_1q_fidelity=0.89).nodes) == list(LABELS)
    assert sorted(filter_topology(device, min_1q_fidelity={rb: 0.95}).nodes) == list(LABELS)
    assert sorted(filter_topology(device, min_1q_fidelity={readout: 0.95}).nodes) == [10, 11, 12]


def test_readout_error_is_compared_as_fidelity():
    # Qubit 13 has a readout error of 0.08, so a readout fidelity of 0.92
    one_qubit = _one_qubit()
    one_qubit["oneQubitFidelity"].append({
        "fidelityType": {"name": "READOUT_ERROR_0_TO_1"},
        "fidelity": 0.08,
        "standardError": None,
    })
    device = _device(one_qubit={13: one_qubit})
    error = FidelityType.READOUT_ERROR_0_TO_1
    assert sorted(filter_topology(device, min_1q_fidelity={error: 0.95}).nodes) == [10, 11, 12]
    assert sorted(filter_topology(device, min_1q_fidelity={error: 0.9}).nodes) == list(LABELS)


def test_non_native_2q_gate_is_ignored():
    # 12 - 13 has a CZ of 0.9 and a non-native gate of 0.999
    two_qubit = _two_qubit({"fidelity": 0.9, "standardError": 0.01})
    two_qubit["twoQubitGateFidelity"].append({
        "gateName": "Two_Qubit_Clifford",
        "fidelityType": {"name": "INTERLEAVED_RANDOMIZED_BENCHMARKING"},
        "fidelity": 0.999,
        "standardError": 0.001,
    })
    device = _device(two_qubit={(12, 13): two_qubit})
    assert sorted(filter_topology(device, min_2q_fidelity=0.95).nodes) == [10, 11, 12]


def test_min_2q_fidelity_per_type():
    # 12 - 13 has CZ with IRB 0.9 and RB 0.97; every CZ fidelity must pass
    irb = FidelityType.INTERLEAVED_RANDOMIZED_BENCHMARKING
    rb = FidelityType.RANDOMIZED_BENCHMARKING
    two_qubit = _two_qubit({"fidelity": 0.9, "standardError": 0.01})
    two_qubit["twoQubitGateFidelity"].append({
        "gateName": "CZ",
        "fidelityType": {"name": "RANDOMIZED_BENCHMARKING"},
        "fidelity": 0.97,
        "standardError": 0.01,
    })
    device = _device(two_qubit={(12, 13): two_qubit})
    assert sorted(filter_topology(device, min_2q_fidelity={irb: 0.95}).nodes) == [10, 11, 12]
    assert sorted(filter_topology(device, min_2q_fidelity={rb: 0.98}).nodes) == [10, 11, 12]
    assert sorted(filter_topology(device, min_2q_fidelity={irb: 0.85, rb: 0.95}).nodes) == list(
        LABELS
    )
    # Types left out use the default
    assert sorted(filter_topology(device, min_2q_fidelity={}).nodes) == list(LABELS)


@pytest.mark.parametrize("bad", [{"gate": BAD}, {"readout": BAD}])
def test_uncharacterized_qubit_loses_its_couplers(bad: dict):
    # 10 - 11 - 12 - 13 - 14 with qubit 11 uncharacterized and its couplers good
    topology = filter_topology(_device(one_qubit={11: _one_qubit(**bad)}))
    assert sorted(topology.nodes) == [12, 13, 14]


def test_default_drops_fidelity_of_one_half_and_keeps_above():
    device = _device(two_qubit={(11, 12): _two_qubit({"fidelity": 0.5, "standardError": 0.01})})
    assert sorted(filter_topology(device).nodes) == [12, 13, 14]
    device = _device(two_qubit={(11, 12): _two_qubit({"fidelity": 0.51, "standardError": 0.01})})
    assert sorted(filter_topology(device).nodes) == list(LABELS)


def test_mapping_left_out_types_use_default():
    # Qubit 11 has an uncharacterized RB; a readout limit alone must still drop it
    device = _device(one_qubit={11: _one_qubit(gate=BAD)})
    readout = FidelityType.READOUT
    assert sorted(filter_topology(device, min_1q_fidelity={readout: 0.9}).nodes) == [12, 13, 14]


def test_no_coupler_kept_raises():
    with pytest.raises(exception.QiskitBraketException, match="no couplers"):
        filter_topology(_device(two_qubit={edge: _two_qubit(BAD) for edge in EDGES}))


def test_default_target_keeps_uncharacterized_coupler():
    target = aws_device_to_target(_device(two_qubit={(11, 12): _two_qubit(BAD)}))
    assert target["cz"][1, 2].error == pytest.approx(0.5)


def test_whole_topology_matches_default_target():
    device = _device()
    default = aws_device_to_target(device)
    target = aws_device_to_target(device, topology=device.topology_graph)
    assert set(target.operation_names) == set(default.operation_names)
    for name in default.operation_names:
        assert set(target[name]) == set(default[name])
        for qubits, props in default[name].items():
            assert getattr(target[name][qubits], "error", None) == getattr(props, "error", None)


def test_target_on_filtered_topology():
    one_qubit = {13: _one_qubit(t1=99.0)}
    device = _device(one_qubit=one_qubit, two_qubit={(11, 12): _two_qubit(BAD)})
    target = aws_device_to_target(device, topology=filter_topology(device))
    assert target.num_qubits == 3
    assert set(target["cz"]) == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert set(target["measure"]) == {(0,), (1,), (2,)}
    assert [props.t1 for props in target.qubit_properties] == [30.0, 99.0, 30.0]


def test_gate_with_one_failing_fidelity_drops_coupler():
    # CZ on 11 - 12 has one uncharacterized and one good fidelity; the worst decides
    device = _device(
        two_qubit={(11, 12): _two_qubit(BAD, {"fidelity": 0.9, "standardError": 0.01})}
    )
    assert sorted(filter_topology(device).nodes) == [12, 13, 14]


def test_coupler_dropped_if_any_native_gate_fails():
    # 11 - 12 has a bad CZ and a good ISWAP, both native
    two_qubit = _two_qubit(BAD)
    two_qubit["twoQubitGateFidelity"].append({
        "gateName": "ISWAP",
        "fidelityType": {"name": "INTERLEAVED_RANDOMIZED_BENCHMARKING"},
        "fidelity": 0.99,
        "standardError": 0.001,
    })
    device = _device(two_qubit={(11, 12): two_qubit})
    device.properties.paradigm.nativeGateSet = [*device.properties.paradigm.nativeGateSet, "iswap"]
    assert sorted(filter_topology(device).nodes) == [12, 13, 14]


def test_filtered_target_does_not_warn(recwarn: pytest.WarningsRecorder):
    device = _device(two_qubit={(11, 12): _two_qubit(BAD)})
    aws_device_to_target(device, topology=filter_topology(device))
    assert not [w for w in recwarn if "topology" in str(w.message)]


def test_circuit_is_placed_on_kept_device_qubits():
    device = _device(two_qubit={(10, 11): _two_qubit(BAD), (11, 12): _two_qubit(BAD)})
    topology = filter_topology(device)
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    braket_circuit = to_braket(
        circuit,
        target=aws_device_to_target(device, topology=topology),
        qubit_labels=sorted(topology.nodes),
    )
    assert {int(q) for q in braket_circuit.qubits} <= {12, 13, 14}


def test_circuit_too_large_for_filtered_target_fails():
    device = _device(two_qubit={(11, 12): _two_qubit(BAD)})
    circuit = QuantumCircuit(4)
    circuit.h(range(4))
    with pytest.raises(Exception):  # ruff: ignore[assert-raises-exception-or-base-exception]
        transpile(circuit, target=aws_device_to_target(device, topology=filter_topology(device)))
