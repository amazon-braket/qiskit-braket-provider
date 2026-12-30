"""Tests for the adapter OQ3 output path: ``to_oq3`` and ``compile_to_oq3``."""

import re
import warnings
from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import (
    BoxOp,
    ClassicalRegister,
    Clbit,
    IfElseOp,
    Instruction,
    Measure,
    Parameter,
    Qubit,
    Reset,
)
from qiskit.circuit import Gate as QiskitGate
from qiskit.circuit.classical import expr
from qiskit.circuit.library import (
    C3SXGate,
    CXGate,
    GlobalPhaseGate,
    HGate,
    U1Gate,
    U2Gate,
    U3Gate,
    UnitaryGate,
    XGate,
)
from qiskit.quantum_info import Kraus, Operator, Statevector
from qiskit.transpiler import PassManager, Target
from qiskit.transpiler.passes import RemoveBarriers
from qiskit_ionq import ionq_gates

import qiskit_braket_provider
from braket.circuits import Circuit, Gate
from braket.circuits.serialization import (
    IRType,
    OpenQASMSerializationProperties,
    QubitReferenceType,
)
from braket.devices import LocalSimulator
from braket.ir.openqasm import Program
from qiskit_braket_provider.providers.adapter import (
    _compile_to_oq3,
    _fold_global_phase_gates,
    _has_control_flow,
    compile_to_oq3,
    to_braket,
    to_oq3,
    to_qiskit,
)
from qiskit_braket_provider.providers.gate_mappings import _BRAKET_VERBATIM_BOX_NAME
from qiskit_braket_provider.providers.passes import ConsolidateQubits, RenameGates
from qiskit_braket_provider.providers.target import (
    aws_device_to_target,
    native_angle_restrictions,
    native_gate_set,
)

from .mocks import mock_calibrated_rigetti_device, mock_iqm_device


def _to_oq3_from_source(source: str, **kwargs) -> str:
    return to_oq3(to_qiskit(source), **kwargs)


def _loose_qubit_circuit() -> QuantumCircuit:
    qc = QuantumCircuit([Qubit(), Qubit()], [Clbit()])
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(1, 0)
    return qc


def _register_and_loose_qubit_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(QuantumRegister(2, "q"), [Qubit()], ClassicalRegister(1, "c"))
    qc.h(0)
    qc.cx(0, 2)
    qc.measure(2, 0)
    return qc


def _bell_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def _unitary_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.append(UnitaryGate(np.kron(np.eye(2), [[0, 1], [1, 0]])), [0, 1])
    qc.measure([0, 1], [0, 1])
    return qc


def _kraus_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.append(Kraus([np.sqrt(0.9) * np.eye(2), np.sqrt(0.1) * np.array([[0, 1], [1, 0]])]), [0])
    qc.measure(0, 0)
    return qc


def _u1_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.append(U1Gate(0.3), [0])
    qc.measure(0, 0)
    return qc


def _barrier_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def _barrier_in_if_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(0)
        qc.barrier()
        qc.h(0)
    return qc


def _in_if_circuit(operation: Instruction | Kraus) -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.append(operation, [0])
    return qc


def _ghz_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(range(3), range(3))
    return qc


def _sx_sdg_cx_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.sx(0)
    qc.sdg(1)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def _rccx_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.rccx(0, 1, 2)
    return qc


def _rccx_in_if_else_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(3, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.rccx(0, 1, 2)
    return qc


def _ch_and_u_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.ch(0, 1)
    qc.u(0.1, 0.2, 0.3, 0)
    return qc


def _rz_with_circuit_phase() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.rz(0.4, 0)
    qc.global_phase = 0.2
    return qc


def _rz_with_global_phase_gate() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.rz(0.4, 0)
    qc.append(GlobalPhaseGate(0.2), [])
    return qc


def _rz_with_both_global_phases() -> QuantumCircuit:
    qc = _rz_with_global_phase_gate()
    qc.global_phase = 0.2
    return qc


def _rz_with_parameter_phase() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.rz(0.4, 0)
    qc.global_phase = Parameter("p")
    return qc


def _rz_with_global_phase_gate_in_if() -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.rz(0.4, 0)
        qc.append(GlobalPhaseGate(0.2), [])
    return qc


def _prx_circuit() -> QuantumCircuit:
    """Two-qubit circuit already in IQM's native gates (``RGate`` is ``prx``)."""
    qc = QuantumCircuit(2, 2)
    qc.r(0.5, 0, 0)
    qc.r(0.25, 0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def _if_else_circuit() -> QuantumCircuit:
    """Small circuit with a top-level ``IfElseOp``."""
    true_body = QuantumCircuit(1, 1)
    true_body.x(0)

    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.append(IfElseOp((qc.clbits[0], 1), true_body, None), [0], [0])
    return qc


def _reset_circuit() -> QuantumCircuit:
    """Excite qubit 1, measure it, flip it back to |0> on a 1, then re-measure it."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.x(1)
    qc.measure(1, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    return qc


def _if_with_else_circuit() -> QuantumCircuit:
    """Measure a random qubit 0; reset it to |0> if 1, otherwise flip qubit 1."""
    qc = QuantumCircuit(2, 3)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.x(0)
    with else_:
        qc.x(1)
    qc.measure(0, 1)
    qc.measure(1, 2)
    return qc


def _if_else_target() -> Target:
    """Target that supports h, x, measure, and if_else on a single qubit."""
    target = Target(num_qubits=1)
    target.add_instruction(HGate(), name="h")
    target.add_instruction(XGate(), name="x")
    target.add_instruction(Measure(), name="measure")
    target.add_instruction(IfElseOp, name="if_else")
    return target


def _mock_non_iqm_device() -> Mock:
    """The IQM mock with a non-IQM (Rigetti) device ARN."""
    device = mock_iqm_device()
    device.arn = "arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3"
    return device


def _iqm_device_kwargs() -> dict:
    return {"braket_device": mock_iqm_device()}


def _non_iqm_device_kwargs() -> dict:
    return {"braket_device": _mock_non_iqm_device()}


def _iqm_target_kwargs() -> dict:
    device = mock_iqm_device()
    return {
        "target": aws_device_to_target(device),
        "qubit_labels": sorted(device.topology_graph.nodes),
    }


def _non_iqm_target_kwargs() -> dict:
    device = _mock_non_iqm_device()
    return {
        "target": aws_device_to_target(device),
        "qubit_labels": sorted(device.topology_graph.nodes),
    }


@pytest.fixture
def sim() -> LocalSimulator:
    return LocalSimulator("braket_sv")


def _assert_contents(source: str, expected_present: list[str], expected_absent: list[str]) -> None:
    for s in expected_present:
        assert s in source
    for s in expected_absent:
        assert s not in source


def _output_circuit(output_names: tuple[str, ...], sizes: tuple[int, ...]) -> QuantumCircuit:
    """Build a circuit with each name mapped to a ClassicalRegister of the given size."""
    total = sum(sizes)
    qc = QuantumCircuit(total)
    q_idx = 0
    for name, size in zip(output_names, sizes, strict=True):
        creg = ClassicalRegister(size, name)
        qc.add_register(creg)
        for i in range(size):
            qc.measure(q_idx, creg[i])
            q_idx += 1
    qc.metadata = {"braket_output_variables": dict.fromkeys(output_names)}
    return qc


def _rx_in_if_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.rx(0.3, 1)
    return circuit


def _bell_circuit_target() -> Target:
    target = Target(num_qubits=2)
    target.add_instruction(HGate(), name="h")
    target.add_instruction(CXGate(), name="cx")
    target.add_instruction(Measure(), name="measure")
    return target


def _bell_with_verbatim_boxop() -> QuantumCircuit:
    inner = QuantumCircuit(2)
    inner.h(0)
    inner.cx(0, 1)
    outer = QuantumCircuit(2, 2)
    outer.append(BoxOp(inner, label=_BRAKET_VERBATIM_BOX_NAME), [0, 1])
    outer.measure([0, 1], [0, 1])
    return outer


def test_to_oq3_auto_basis_gates() -> None:
    """Omitting ``basis_gates`` falls back to the default Braket gate set."""
    oq3 = to_oq3(_bell_circuit())
    _assert_contents(oq3, ["h ", "cnot "], ["gate "])


@pytest.mark.parametrize(
    ("loop_range", "expected", "unexpected"),
    [
        ("[0:2]", "in [0:2] {", "{0, 1, 2}"),
        ("[3:-1:0]", "in {3, 2, 1, 0} {", "[3:-1:"),
    ],
)
def test_to_oq3_roundtrip_for_loop_range(loop_range: str, expected: str, unexpected: str) -> None:
    source = f"""OPENQASM 3.0;
qubit[1] q;
bit[1] b;
for int i in {loop_range} {{ rz(0.5 * i) q[0]; }}
b[0] = measure q[0];
"""

    oq3 = _to_oq3_from_source(source)

    assert expected in oq3
    assert unexpected not in oq3


@pytest.mark.parametrize(
    ("circuit_factory", "basis_gates", "unsupported"),
    [
        (_rccx_circuit, None, ["rccx"]),
        (_rccx_in_if_else_circuit, None, ["rccx"]),
        (_bell_circuit, ["h"], ["cx"]),
        (_ch_and_u_circuit, ["h"], ["ch", "u"]),
    ],
    ids=[
        "default_basis",
        "nested_in_if_else",
        "explicit_basis",
        "placeholder_names",
    ],
)
def test_to_oq3_raises_on_gates_outside_basis(
    circuit_factory: Callable[[], QuantumCircuit],
    basis_gates: list[str] | None,
    unsupported: list[str],
) -> None:
    """The error names the unsupported gates as Qiskit names them."""
    with pytest.raises(ValueError, match=re.escape(f"Gates {unsupported} are not in the basis")):
        to_oq3(circuit_factory(), basis_gates=basis_gates)


@pytest.mark.parametrize("use_target", [False, True], ids=["braket_device", "target"])
def test_compile_to_oq3_substitutes_rx_for_calibrated_rigetti(use_target: bool) -> None:
    """compile_to_oq3 against a calibrated Rigetti device keeps the substituted rx gates."""
    device = mock_calibrated_rigetti_device()
    if use_target:
        kwargs = {
            "target": aws_device_to_target(device),
            "qubit_labels": sorted(device.topology_graph.nodes),
        }
    else:
        kwargs = {"braket_device": device}

    oq3 = compile_to_oq3(_bell_circuit(), **kwargs)

    _assert_contents(oq3, ["#pragma braket verbatim", "box {", "rx("], ["gate "])
    native_gates = {gate.lower() for gate in device.properties.paradigm.nativeGateSet}
    gate_names = {
        instr.operator.name.lower()
        for instr in Circuit.from_ir(oq3).instructions
        if isinstance(instr.operator, Gate)
    }
    assert gate_names <= native_gates


def test_to_oq3_accepts_control_flow_with_basis_gates() -> None:
    oq3 = to_oq3(_if_else_circuit(), basis_gates=["h", "x"])

    _assert_contents(oq3, ["if (b[0]) {", "x "], ["gate "])


@pytest.mark.parametrize(
    "circuit_factory,expected",
    [(_if_else_circuit, True), (_bell_circuit, False)],
    ids=["if_else_circuit", "plain_circuit"],
)
def test_has_control_flow(circuit_factory: Callable[[], QuantumCircuit], expected: bool) -> None:
    assert _has_control_flow(circuit_factory()) is expected


@pytest.mark.parametrize(
    ("device_factory", "should_raise"),
    [(mock_iqm_device, True), (_mock_non_iqm_device, False)],
    ids=["iqm", "non_iqm"],
)
def test_compile_to_oq3_control_flow_on_native_path_raises_only_for_iqm(
    device_factory: Callable[[], Mock], should_raise: bool
) -> None:
    target = aws_device_to_target(device_factory())

    if should_raise:
        with pytest.raises(ValueError, match="'if' statements on IQM devices"):
            compile_to_oq3(_if_else_circuit(), target=target)
    else:
        oq3 = compile_to_oq3(_if_else_circuit(), target=target)
        assert "if (b[0]) {" in oq3


def test_compile_to_oq3_wraps_verbatim_when_explicit_even_with_control_flow() -> None:
    """``verbatim=True`` is honored for control-flow circuits, even on the native path."""
    oq3 = compile_to_oq3(_if_else_circuit(), target=_if_else_target(), verbatim=True)

    assert "#pragma braket verbatim" in oq3
    assert "box {" in oq3


def test_compile_to_oq3_verbatim_keeps_mid_circuit_measurement_in_box() -> None:
    qc = QuantumCircuit(1, 2)
    qc.measure(0, 0)
    qc.x(0)
    qc.measure(0, 1)

    oq3 = compile_to_oq3(qc, verbatim=True)

    assert "box {\nb[0] = measure $0;\nx $0;\n}\nb[1] = measure $0;" in oq3


def test_compile_to_oq3_verbatim_with_device_wider_than_circuit() -> None:
    """Verbatim skips widening, so only the first circuit-width device labels are used."""
    oq3 = compile_to_oq3(_prx_circuit(), braket_device=mock_iqm_device(), verbatim=True)

    _assert_contents(oq3, ["prx(0.5, 0.0) $1;", "prx(0.25, 0.0) $2;"], ["$3", "$4", "$5"])


@pytest.mark.parametrize(
    ("device_factory", "expected_match"),
    [(mock_iqm_device, False), (_mock_non_iqm_device, True)],
    ids=["iqm", "non_iqm"],
)
def test_compile_to_oq3_matches_to_braket_serialization(
    device_factory: Callable[[], Mock], expected_match: bool
) -> None:
    """``compile_to_oq3`` matches ``to_braket`` serialized to OpenQASM, except on IQM.

    IQM keeps measurements inside the verbatim box, which a Braket ``Circuit`` cannot do.
    """
    device = device_factory()

    braket_circuit = to_braket(_ghz_circuit(), braket_device=device, seed_transpiler=7)
    braket_oq3 = braket_circuit.to_ir(
        IRType.OPENQASM,
        serialization_properties=OpenQASMSerializationProperties(
            qubit_reference_type=QubitReferenceType.PHYSICAL
        ),
    ).source
    oq3 = compile_to_oq3(_ghz_circuit(), braket_device=device, seed_transpiler=7)

    assert (oq3 == braket_oq3.replace("box{", "box {")) is expected_match


@pytest.mark.parametrize(
    ("include_measurement_in_verbatim", "expected_tail"),
    [
        (True, "b[1] = measure q[1];\n}"),
        (False, "}\nb[0] = measure q[0];\nb[1] = measure q[1];"),
    ],
    ids=["included", "excluded"],
)
def test_to_oq3_include_measurement_in_verbatim(
    include_measurement_in_verbatim: bool, expected_tail: str
) -> None:
    oq3 = to_oq3(
        _bell_circuit(),
        should_wrap_verbatim=True,
        include_measurement_in_verbatim=include_measurement_in_verbatim,
    )

    assert oq3.endswith(expected_tail)


@pytest.mark.parametrize(
    ("kwargs_factory", "expected_tail"),
    [
        (_iqm_device_kwargs, "b[1] = measure $2;\n}"),
        (_non_iqm_device_kwargs, "}\nb[0] = measure $1;\nb[1] = measure $2;"),
        (_iqm_target_kwargs, "b[1] = measure $2;\n}"),
        (_non_iqm_target_kwargs, "}\nb[0] = measure $1;\nb[1] = measure $2;"),
    ],
    ids=["iqm_device", "non_iqm_device", "iqm_target", "non_iqm_target"],
)
def test_compile_to_oq3_measurements_in_verbatim_follow_device(
    kwargs_factory: Callable[[], dict], expected_tail: str
) -> None:
    oq3 = compile_to_oq3(_bell_circuit(), **kwargs_factory())

    assert oq3.endswith(expected_tail)


def test_compile_to_oq3_list_input() -> None:
    results = compile_to_oq3([_bell_circuit(), _bell_circuit()])
    assert isinstance(results, list)
    assert len(results) == 2
    assert all("OPENQASM 3.0;" in r for r in results)


def test_compile_to_oq3_accepts_oq3_string_input() -> None:
    """Non-QuantumCircuit inputs (OpenQASM 3 source, ``Program``) are accepted."""
    source = (
        "OPENQASM 3.0;\n"
        "bit[2] b;\n"
        "qubit[2] q;\n"
        "h q[0];\n"
        "cnot q[0], q[1];\n"
        "b[0] = measure q[0];\n"
        "b[1] = measure q[1];"
    )
    oq3_from_str = compile_to_oq3(source)
    oq3_from_program = compile_to_oq3(Program(source=source))
    _assert_contents(oq3_from_str, ["OPENQASM 3.0;", "h ", "cnot "], [])
    assert oq3_from_str == oq3_from_program


@pytest.mark.parametrize(
    "circuit_factory,compile_kwargs,expected_present,expected_absent",
    [
        (
            _bell_circuit,
            {"verbatim": True, "qubit_labels": [0, 1]},
            ["#pragma braket verbatim", "box {"],
            [],
        ),
        (
            _bell_with_verbatim_boxop,
            {"qubit_labels": [0, 1]},
            ["h ", "cnot "],
            [],
        ),
        (
            _ghz_circuit,
            {"verbatim": True, "qubit_labels": [0, 4, 7]},
            ["$0", "$4", "$7"],
            ["q["],
        ),
    ],
    ids=["verbatim_flag", "existing_verbatim_box", "non_contiguous_labels"],
)
def test_compile_to_oq3_output(
    circuit_factory: Callable[[], QuantumCircuit],
    compile_kwargs: dict,
    expected_present: list[str],
    expected_absent: list[str],
) -> None:
    _assert_contents(
        compile_to_oq3(circuit_factory(), **compile_kwargs),
        expected_present,
        expected_absent,
    )


@pytest.mark.parametrize(
    "circuit_factory,compile_kwargs,expected_oq3",
    [
        (
            _bell_circuit,
            {},
            (
                "OPENQASM 3.0;\n"
                "bit[2] b;\n"
                "qubit[2] q;\n"
                "h q[0];\n"
                "cnot q[0], q[1];\n"
                "b[0] = measure q[0];\n"
                "b[1] = measure q[1];"
            ),
        ),
        (
            _bell_circuit,
            {"verbatim": True},
            (
                "OPENQASM 3.0;\n"
                "bit[2] b;\n"
                "#pragma braket verbatim\n"
                "box {\n"
                "h $0;\n"
                "cnot $0, $1;\n"
                "}\n"
                "b[0] = measure $0;\n"
                "b[1] = measure $1;"
            ),
        ),
        (
            _sx_sdg_cx_circuit,
            {"qubit_labels": [0, 1]},
            (
                "OPENQASM 3.0;\n"
                "bit[2] b;\n"
                "v $0;\n"
                "si $1;\n"
                "cnot $0, $1;\n"
                "b[0] = measure $0;\n"
                "b[1] = measure $1;"
            ),
        ),
        (
            _bell_circuit,
            {"target": _bell_circuit_target(), "qubit_labels": [0, 1]},
            (
                "OPENQASM 3.0;\n"
                "bit[2] b;\n"
                "h $0;\n"
                "cnot $0, $1;\n"
                "b[0] = measure $0;\n"
                "b[1] = measure $1;"
            ),
        ),
    ],
    ids=["default", "verbatim", "renamed_gates", "target"],
)
def test_compile_to_oq3_accepted_by_braket_simulator(
    sim: LocalSimulator,
    circuit_factory: Callable[[], QuantumCircuit],
    compile_kwargs: dict,
    expected_oq3: str,
) -> None:
    qc = circuit_factory()
    oq3 = compile_to_oq3(qc, **compile_kwargs)
    assert oq3 == expected_oq3
    result = sim.run(Program(source=oq3), shots=100)
    assert result.result().measurements.shape == (100, qc.num_qubits)


@pytest.mark.parametrize(
    "args_factory,kwargs_factory,exception",
    [
        (lambda: (42,), dict, TypeError),
        (
            lambda: (_bell_circuit(),),
            lambda: {"target": _bell_circuit_target(), "basis_gates": ["h", "cx"]},
            ValueError,
        ),
    ],
    ids=["invalid_input", "conflicting_options"],
)
def test_compile_to_oq3_raises(
    args_factory: Callable[[], tuple],
    kwargs_factory: Callable[[], dict],
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        compile_to_oq3(*args_factory(), **kwargs_factory())


def test_compile_to_oq3_output_declaration_survives_and_precedes_verbatim_box() -> None:
    """``output bit[N] c;`` sits outside and above a verbatim box."""
    qc = _output_circuit(("c",), (2,))
    oq3 = compile_to_oq3(qc, verbatim=True, qubit_labels=[0, 1])
    _assert_contents(oq3, ["output bit[2] c;", "#pragma braket verbatim", "box {"], [])
    lines = oq3.split("\n")
    output_idx = next(i for i, ln in enumerate(lines) if ln.startswith("output bit["))
    box_idx = next(i for i, ln in enumerate(lines) if ln == "box {")
    assert output_idx < box_idx


@pytest.mark.parametrize(
    "metadata",
    [{}, {"braket_output_variables": {}}, {"unrelated": "value"}],
    ids=["empty", "empty_output_map", "unrelated_key"],
)
def test_compile_to_oq3_no_output_metadata(metadata: dict) -> None:
    """Without output metadata, no bit declaration is prefixed with `output`."""
    qc = _bell_circuit()
    qc.metadata = metadata
    assert "output bit[" not in compile_to_oq3(qc)


def test_compile_to_oq3_nonstandard_basis_keeps_non_gate_instructions() -> None:
    """A non-standard basis keeps measure, reset and delay, as the standard basis does."""
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.reset(0)
    circuit.delay(100, 1)
    circuit.measure([0, 1], [0, 1])
    standard_basis = ["cz", "rx", "rz"]

    assert compile_to_oq3(circuit, basis_gates=[*standard_basis, "cphaseshift01"]) == (
        compile_to_oq3(circuit, basis_gates=standard_basis)
    )


@pytest.mark.parametrize(
    ("circuit_factory", "expected_block", "expected_outcomes"),
    [
        (_reset_circuit, "if (b[0]) {", {"10"}),
        (_if_with_else_circuit, "} else {", {"100", "001"}),
    ],
    ids=["if", "if_else"],
)
def test_compile_to_oq3_dynamic_circuit_runs_on_local_simulator(
    sim: LocalSimulator,
    circuit_factory: Callable[[], QuantumCircuit],
    expected_block: str,
    expected_outcomes: set[str],
) -> None:
    """Dynamic circuits compile on the default target and run with the expected outcomes."""
    oq3 = compile_to_oq3(circuit_factory())

    assert expected_block in oq3
    counts = sim.run(Program(source=oq3), shots=100).result().measurement_counts
    assert set(counts) == expected_outcomes


def test_compile_to_oq3_default_path_with_iqm_native_gates(sim: LocalSimulator) -> None:
    """IQM circuits with ``if`` compile on the default path, leaving the service pass to run."""
    basis_gates = native_gate_set(mock_iqm_device().properties)

    oq3 = compile_to_oq3(_reset_circuit(), basis_gates=basis_gates, optimization_level=1)

    _assert_contents(oq3, ["if (b[0]) {\nprx("], ["#pragma braket verbatim", "h ", "x "])
    counts = sim.run(Program(source=oq3), shots=100).result().measurement_counts
    assert set(counts) == {"10"}


def test_compile_to_oq3_and_to_oq3_exported_from_package_root() -> None:
    assert qiskit_braket_provider.compile_to_oq3 is compile_to_oq3
    assert qiskit_braket_provider.to_oq3 is to_oq3


@pytest.mark.parametrize(
    ("body", "compile_kwargs", "expected_body"),
    [
        ("h $4;\nb[0] = measure $4;", {}, "h $4;\nb[0] = measure $4;"),
        (
            "h $0;\nx $2;\nb[0] = measure $0;\nif (b[0]) {\nx $2;\n} else {\nh $2;\n}",
            {},
            "h $0;\nx $2;\nb[0] = measure $0;\nif (b[0]) {\nx $2;\n} else {\nh $2;\n}",
        ),
        (
            "h $4;\nb[0] = measure $4;",
            {"verbatim": True},
            "#pragma braket verbatim\nbox {\nh $4;\n}\nb[0] = measure $4;",
        ),
        (
            "rx(1.5707963267948966) $2;\nb[0] = measure $2;",
            {"braket_device": mock_calibrated_rigetti_device(), "verbatim": True},
            "#pragma braket verbatim\nbox {\nrx(1.5707963267948966) $2;\n}\nb[0] = measure $2;",
        ),
    ],
    ids=["gates", "if_else", "verbatim", "verbatim_on_device"],
)
def test_compile_to_oq3_preserves_physical_qubit_labels(
    body: str, compile_kwargs: dict, expected_body: str
) -> None:
    """A program on physical qubits compiles, without warnings, to the same physical qubits."""
    header = "OPENQASM 3.0;\nbit[1] b;\n"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compile_to_oq3(header + body, **compile_kwargs) == header + expected_body


@pytest.mark.parametrize(
    "convert", [compile_to_oq3, _to_oq3_from_source], ids=["compile_to_oq3", "to_oq3"]
)
def test_qubit_labels_ignored_with_warning_for_physical_qubits(convert: Callable) -> None:
    """qubit_labels with a program on physical qubits warns, and the input's qubits are kept."""
    source = "OPENQASM 3.0;\nbit[1] b;\nh $4;\nb[0] = measure $4;"

    with pytest.warns(UserWarning, match="qubit_labels is ignored"):
        assert convert(source, qubit_labels=[0, 1, 2, 3, 9]) == source


def test_to_oq3_keeps_physical_qubits_translated_through_device_labels() -> None:
    """A program translated with physical_qubit_labels keeps its physical qubits."""
    source = "OPENQASM 3.0;\nbit[1] b;\nh $1;\nb[0] = measure $1;"

    assert to_oq3(to_qiskit(source, physical_qubit_labels=list(range(1, 21)))) == source


def test_to_oq3_keeps_hand_built_loose_qubits_virtual() -> None:
    """Loose qubits in a circuit not built by to_qiskit stay virtual, without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        oq3 = to_oq3(_loose_qubit_circuit(), qubit_labels=[10, 11])

    assert "qubit _qubit0;" in oq3
    assert "$" not in oq3


def test_to_oq3_register_with_loose_qubit_and_labels_raises() -> None:
    with pytest.raises(ValueError, match="does not match the circuit's qubit count"):
        to_oq3(_register_and_loose_qubit_circuit(), qubit_labels=[5, 6, 7])


def _two_register_circuit(*creg_names: str) -> QuantumCircuit:
    """A circuit on two quantum registers, with a one-bit classical register per name."""
    circuit = QuantumCircuit(
        QuantumRegister(1, "a"),
        QuantumRegister(2, "b"),
        *(ClassicalRegister(1, name) for name in creg_names),
    )
    circuit.h(0)
    circuit.cx(0, 2)
    circuit.measure(2, 0)
    return circuit


@pytest.mark.parametrize(
    ("creg_names", "expected"),
    [(["c"], "q"), (["q"], "q0"), (["q", "q0"], "q1")],
    ids=["free", "q_taken", "q_and_q0_taken"],
)
def test_to_oq3_consolidates_quantum_registers(creg_names: list[str], expected: str) -> None:
    """Several quantum registers become one, whose name no classical register has."""
    assert to_oq3(_two_register_circuit(*creg_names)) == (
        "OPENQASM 3.0;\n"
        f"bit[{len(creg_names)}] b;\n"
        f"qubit[3] {expected};\n"
        f"h {expected}[0];\n"
        f"cnot {expected}[0], {expected}[2];\n"
        f"b[0] = measure {expected}[2];"
    )


def test_to_oq3_consolidated_register_does_not_clash_with_output_register() -> None:
    assert to_oq3(_two_register_circuit("q"), output_registers=["q"]) == (
        "OPENQASM 3.0;\n"
        "output bit[1] q;\n"
        "qubit[3] q0;\n"
        "h q0[0];\n"
        "cnot q0[0], q0[2];\n"
        "q[0] = measure q0[2];"
    )


@pytest.mark.parametrize("verbatim", [False, True], ids=["plain", "verbatim"])
def test_to_oq3_multiple_quantum_registers_with_qubit_labels(verbatim: bool) -> None:
    """Each label applies to the qubit at its index in the circuit, across registers."""
    oq3 = to_oq3(_two_register_circuit("c"), qubit_labels=[5, 0, 7], should_wrap_verbatim=verbatim)

    _assert_contents(oq3, ["h $5;", "cnot $5, $7;", "b[0] = measure $7;"], ["qubit["])


def test_to_oq3_condition_across_quantum_registers(sim: LocalSimulator) -> None:
    """Qubits in control-flow blocks are written with the consolidated register."""
    circuit = QuantumCircuit(
        QuantumRegister(1, "a"), QuantumRegister(2, "b"), ClassicalRegister(3, "c")
    )
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(2)
        circuit.cx(2, 0)
    circuit.measure([1, 2], [1, 2])

    oq3 = to_oq3(circuit)

    _assert_contents(oq3, ["qubit[3] q;", "if (b[0]) {\nx q[2];\ncnot q[2], q[0];\n}"], [])
    assert sim.run(Program(source=oq3), shots=10).result().measurement_counts == {"101": 10}


def test_consolidate_qubits_keeps_single_register() -> None:
    circuit = QuantumCircuit(QuantumRegister(2, "a"))
    circuit.cx(0, 1)

    assert ConsolidateQubits()(circuit) == circuit


@pytest.mark.parametrize(
    ("circuit_factory", "compile_kwargs"),
    [
        (_bell_circuit, {"verbatim": True, "qubit_labels": (0, 1)}),
        (_bell_circuit, {"pass_manager": PassManager([RemoveBarriers()]), "qubit_labels": (0, 1)}),
        (_bell_circuit, {"pass_manager": PassManager(), "target": _bell_circuit_target()}),
        (_unitary_circuit, {}),
        (_kraus_circuit, {}),
        (_u1_circuit, {"braket_device": LocalSimulator(), "verbatim": True}),
        (_barrier_circuit, {}),
        (_barrier_circuit, {"basis_gates": ["h", "cx"]}),
        (_barrier_circuit, {"target": _bell_circuit_target()}),
        (
            _barrier_circuit,
            {
                "target": aws_device_to_target(mock_calibrated_rigetti_device()),
                "qubit_labels": (1, 2),
            },
        ),
    ],
    ids=[
        "verbatim",
        "pass_manager",
        "empty_pass_manager",
        "unitary",
        "kraus",
        "u1_verbatim_on_local_simulator",
        "barrier_in_target",
        "barrier_not_in_basis",
        "target_without_qubits",
        "target_with_qubits",
    ],
)
def test_compile_to_oq3_matches_to_braket(
    circuit_factory: Callable[[], QuantumCircuit], compile_kwargs: dict
) -> None:
    """The output is the program to_braket would build, including its verbatim box."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oq3 = compile_to_oq3(circuit_factory(), **compile_kwargs)
        expected = to_braket(circuit_factory(), **compile_kwargs)

    assert Circuit.from_ir(oq3) == expected
    # A Braket Circuit doesn't record whether its qubits are physical, so compare the text.
    assert ("$" in oq3) == ("$" in expected.to_ir(IRType.OPENQASM).source)


@pytest.mark.parametrize(
    ("circuit_factory", "compile_kwargs"),
    [
        (_barrier_circuit, {"target": _bell_circuit_target()}),
        (_barrier_in_if_circuit, {"basis_gates": ["h", "measure", "if_else"]}),
    ],
    ids=["top_level", "in_if_block"],
)
def test_compile_to_oq3_warns_when_dropping_barriers(
    circuit_factory: Callable[[], QuantumCircuit], compile_kwargs: dict
) -> None:
    """Barriers the target doesn't include are dropped with to_braket's warning."""
    with pytest.warns(UserWarning, match="Barrier is not included in the current Target"):
        oq3 = compile_to_oq3(circuit_factory(), **compile_kwargs)

    assert "barrier" not in oq3


@pytest.mark.parametrize(
    "operation",
    [
        UnitaryGate(np.eye(2)),
        Kraus([np.sqrt(0.9) * np.eye(2), np.sqrt(0.1) * np.array([[0, 1], [1, 0]])]),
    ],
    ids=["unitary", "kraus"],
)
def test_compile_to_oq3_rejects_pragma_op_in_control_flow(operation: Instruction | Kraus) -> None:
    """Braket only allows pragmas at the top level, so unitary and kraus can't be in blocks."""
    with pytest.raises(ValueError, match="can't be inside control flow"):
        compile_to_oq3(_in_if_circuit(operation))


def test_compile_to_oq3_keeps_iqm_measurements_in_box() -> None:
    oq3 = compile_to_oq3(_bell_circuit(), **_iqm_device_kwargs())

    assert isinstance(oq3, str)
    assert oq3.endswith("b[1] = measure $2;\n}")


def test_compile_to_oq3_angle_restrictions_rejects_disallowed_angle_in_if() -> None:
    """Angle restrictions also apply to gates inside control-flow blocks."""
    restrictions = native_angle_restrictions(mock_calibrated_rigetti_device().properties)

    with pytest.raises(ValueError, match=r"Angle 0\.3 for rx parameter 0 is not supported"):
        _compile_to_oq3(
            _rx_in_if_circuit(),
            pass_manager=PassManager([RemoveBarriers()]),
            angle_restrictions=restrictions,
        )


@pytest.mark.parametrize(
    ("gate_name", "add_gate", "expected"),
    [
        ("ch", lambda qc: qc.ch(0, 1), "ctrl @ h q[0], q[1];"),
        ("cs", lambda qc: qc.cs(0, 1), "ctrl @ s q[0], q[1];"),
        ("csdg", lambda qc: qc.csdg(0, 1), "ctrl @ si q[0], q[1];"),
        ("csx", lambda qc: qc.csx(0, 1), "ctrl @ v q[0], q[1];"),
        ("crx", lambda qc: qc.crx(0.5, 0, 1), "ctrl @ rx(0.5) q[0], q[1];"),
        ("cry", lambda qc: qc.cry(0.5, 0, 1), "ctrl @ ry(0.5) q[0], q[1];"),
        ("crz", lambda qc: qc.crz(0.5, 0, 1), "ctrl @ rz(0.5) q[0], q[1];"),
        ("ccz", lambda qc: qc.ccz(0, 1, 2), "ctrl @ cz q[0], q[1], q[2];"),
        (
            "c3sx",
            lambda qc: qc.append(C3SXGate(), [0, 1, 2, 3]),
            "ctrl(3) @ v q[0], q[1], q[2], q[3];",
        ),
        ("u", lambda qc: qc.u(0.1, 0.2, 0.3, 0), "U(0.1, 0.2, 0.3) q[0];"),
        ("u1", lambda qc: qc.append(U1Gate(0.3), [0]), "U(0.0, 0.0, 0.3) q[0];"),
        (
            "u2",
            lambda qc: qc.append(U2Gate(0.3, 0.4), [0]),
            "U(1.5707963267948966, 0.3, 0.4) q[0];",
        ),
        ("u3", lambda qc: qc.append(U3Gate(0.2, 0.3, 0.4), [0]), "U(0.2, 0.3, 0.4) q[0];"),
    ],
    ids=["ch", "cs", "csdg", "csx", "crx", "cry", "crz", "ccz", "c3sx", "u", "u1", "u2", "u3"],
)
@pytest.mark.parametrize("default_basis", [False, True], ids=["basis", "default_basis"])
def test_to_oq3_writes_gates_braket_defines(
    sim: LocalSimulator,
    gate_name: str,
    add_gate: Callable[[QuantumCircuit], object],
    expected: str,
    default_basis: bool,
) -> None:
    """Controlled gates use Braket's ctrl modifier and u, u1, u2 and u3 are Braket's U."""
    circuit = QuantumCircuit(4)
    add_gate(circuit)

    oq3 = to_oq3(circuit, basis_gates=None if default_basis else [gate_name])

    assert expected in oq3
    sim.run(Program(source=oq3), shots=1).result()


@pytest.mark.parametrize(
    ("gate", "basis_gates"),
    [(U3Gate(0.2, 0.3, 0.4), ["u1"]), (U1Gate(0.3), ["h"])],
    ids=["other_u_gate_in_basis", "no_u_gate_in_basis"],
)
def test_to_oq3_rejects_u_gate_outside_basis(gate: QiskitGate, basis_gates: list[str]) -> None:
    """u, u1, u2 and u3 are all written as U, but each needs its own name or u in the basis."""
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])

    with pytest.raises(ValueError, match=rf"Gates \['{gate.name}'\] are not in the basis"):
        to_oq3(circuit, basis_gates=basis_gates)


def test_compile_to_oq3_on_local_simulator_target_matches_to_braket() -> None:
    """Compiling against the local simulator's target gives the program to_braket builds."""
    circuit = QuantumCircuit(4)
    circuit.ch(0, 1)
    circuit.ccz(0, 1, 2)
    circuit.append(C3SXGate(), [0, 1, 2, 3])
    circuit.u(0.1, 0.2, 0.3, 0)
    device = LocalSimulator()

    oq3 = compile_to_oq3(circuit, braket_device=device, verbatim=False)

    assert np.allclose(
        Circuit.from_ir(oq3).to_unitary(), to_braket(circuit, braket_device=device).to_unitary()
    )


@pytest.mark.parametrize(
    ("circuit_factory", "expected"),
    [
        (_rz_with_circuit_phase, "gphase(0.2);"),
        (_rz_with_global_phase_gate, "gphase(0.2);"),
        (_rz_with_both_global_phases, "gphase(0.4);"),
        (_rz_with_parameter_phase, "gphase(p);"),
    ],
    ids=["circuit_phase", "gate", "both", "parameter"],
)
@pytest.mark.parametrize("rename_gates", [True, False], ids=["renamed", "qiskit_names"])
def test_to_oq3_writes_global_phase(
    circuit_factory: Callable[[], QuantumCircuit], expected: str, rename_gates: bool
) -> None:
    """Either form of global phase is written as one gphase before the gates."""
    oq3 = to_oq3(circuit_factory(), basis_gates=["rz", "global_phase"], rename_gates=rename_gates)

    lines = oq3.splitlines()
    assert [line for line in lines if "gphase" in line] == [expected]
    assert lines.index(expected) < lines.index("rz(0.4) q[0];")
    assert "global_phase" not in oq3


@pytest.mark.parametrize(
    ("circuit_factory", "basis_gates"),
    [
        (_rz_with_circuit_phase, ["rz"]),
        (_rz_with_circuit_phase, None),
        (_rz_with_global_phase_gate, ["rz"]),
        (_rz_with_global_phase_gate_in_if, ["rz", "if_else", "measure"]),
    ],
    ids=["circuit_phase", "default_basis", "gate", "gate_in_if"],
)
def test_to_oq3_drops_global_phase_outside_basis_with_warning(
    circuit_factory: Callable[[], QuantumCircuit], basis_gates: list[str] | None
) -> None:
    """Either form of global phase is dropped with a warning unless the basis names global_phase."""
    with pytest.warns(UserWarning, match="global phase"):
        oq3 = to_oq3(circuit_factory(), basis_gates=basis_gates)

    assert "gphase" not in oq3


@pytest.mark.parametrize(
    "circuit_factory", [_rz_with_circuit_phase, _rccx_in_if_else_circuit], ids=["flat", "if_else"]
)
def test_fold_global_phase_gates_returns_circuit_without_phase_gates_unchanged(
    circuit_factory: Callable[[], QuantumCircuit],
) -> None:
    """A circuit with no GlobalPhaseGate is returned as is, without being rebuilt."""
    circuit = circuit_factory()

    assert _fold_global_phase_gates(circuit, recurse=True) is circuit


def test_compile_to_oq3_on_local_simulator_keeps_global_phase(sim: LocalSimulator) -> None:
    """The local simulator's state vector matches Qiskit's, global phase included."""
    circuit = QuantumCircuit(1)
    circuit.rz(0.4, 0)
    circuit.global_phase = 0.2

    oq3 = compile_to_oq3(circuit, braket_device=sim, verbatim=False)
    result = sim.run(Program(source=f"{oq3}\n#pragma braket result state_vector"), shots=0).result()

    assert np.allclose(result.values[0], Statevector(circuit).data)


@pytest.mark.parametrize(
    "gate",
    [
        ionq_gates.GPIGate(0.25),
        ionq_gates.GPI2Gate(0.5),
        ionq_gates.MSGate(0.25, 0.5, 0.125),
        ionq_gates.ZZGate(0.125),
    ],
    ids=["gpi", "gpi2", "ms", "zz"],
)
@pytest.mark.parametrize("verbatim", [False, True], ids=["plain", "verbatim"])
@pytest.mark.parametrize("rename_gates", [True, False], ids=["renamed", "qiskit_names"])
def test_to_oq3_ionq_gates_in_radians(gate: QiskitGate, verbatim: bool, rename_gates: bool) -> None:
    """qiskit-ionq gates take angles in turns, and Braket's IonQ gates take radians."""
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, circuit.qubits)

    oq3 = to_oq3(
        circuit,
        basis_gates={gate.name},
        should_wrap_verbatim=verbatim,
        rename_gates=rename_gates,
    )

    assert np.allclose(
        Operator(circuit).reverse_qargs().to_matrix(), Circuit.from_ir(oq3).to_unitary()
    )


def test_to_oq3_ionq_gate_free_parameter_in_radians() -> None:
    """Free parameters in qiskit-ionq gates are scaled from turns to radians too."""
    circuit = QuantumCircuit(1)
    circuit.append(ionq_gates.GPIGate(Parameter("a")), [0])

    oq3 = to_oq3(circuit, basis_gates={"gpi"})

    assert Circuit.from_ir(oq3).make_bound_circuit({"a": 0.25}) == Circuit().gpi(0, np.pi / 2)


def test_to_oq3_after_rename_gates_converts_ionq_angles_once() -> None:
    circuit = QuantumCircuit(1)
    circuit.append(ionq_gates.GPIGate(0.25), [0])

    oq3 = to_oq3(RenameGates()(circuit), basis_gates={"gpi"})

    assert Circuit.from_ir(oq3) == Circuit().gpi(0, np.pi / 2)


def test_to_oq3_condition_on_one_bit_register() -> None:
    """A condition on a one-bit register becomes a condition on its bit in b, also when nested."""
    c = ClassicalRegister(2, "c")
    flag = ClassicalRegister(1, "flag")
    qc = QuantumCircuit(QuantumRegister(3, "q"), c, flag)
    qc.measure([0, 1], c)
    qc.measure(2, flag)
    with qc.if_test((qc.clbits[0], 1)), qc.if_test((flag, 1)):
        qc.x(0)

    assert to_oq3(qc, basis_gates=["x"]) == (
        "OPENQASM 3.0;\n"
        "bit[3] b;\n"
        "qubit[3] q;\n"
        "b[0] = measure q[0];\n"
        "b[1] = measure q[1];\n"
        "b[2] = measure q[2];\n"
        "if (b[0]) {\n"
        "if (b[2]) {\n"
        "x q[0];\n"
        "}\n"
        "}"
    )


@pytest.mark.parametrize("value, condition", [(1, "b[0]"), (0, "!b[0]")])
def test_to_oq3_expr_condition_on_one_bit_register(value: int, condition: str) -> None:
    """An expression ``register == value`` on a one-bit register becomes a condition on its bit."""
    flag = ClassicalRegister(1, "flag")
    qc = QuantumCircuit(QuantumRegister(1, "q"), flag)
    qc.measure(0, flag)
    with qc.if_test(expr.equal(flag, value)):
        qc.x(0)

    assert to_oq3(qc, basis_gates=["x"]) == (
        "OPENQASM 3.0;\nbit[1] b;\nqubit[1] q;\nb[0] = measure q[0];\n"
        f"if ({condition}) {{\nx q[0];\n}}"
    )


def test_to_oq3_rejects_other_expr_condition_on_register() -> None:
    """Any other expression on a register can't be written for Braket."""
    flag = ClassicalRegister(1, "flag")
    qc = QuantumCircuit(QuantumRegister(1, "q"), flag)
    qc.measure(0, flag)
    with qc.if_test(expr.logic_not(expr.equal(flag, 1))):
        qc.x(0)

    with pytest.raises(ValueError, match=r"register 'flag'.*register with a single bit"):
        to_oq3(qc, basis_gates=["x"])


def test_compile_to_oq3_rejects_condition_on_wide_register() -> None:
    """A register used in a condition must hold a single measurement."""
    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    # this is checking `ClassicalRegister(2, 'c') == 0`
    with circuit.if_test((circuit.cregs[0], 0)):
        circuit.x(0)

    with pytest.raises(ValueError, match=r"register 'c'.*register with a single bit"):
        compile_to_oq3(circuit)


def _reset_basis_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.reset(1)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def test_to_oq3_basis_with_reset_keeps_reset_statement() -> None:
    """``reset`` in basis_gates is filtered from the exporter basis, like measure."""
    circuit = _reset_basis_circuit()

    oq3 = to_oq3(circuit, basis_gates=["h", "cx", "reset"])

    assert oq3 == to_oq3(circuit, basis_gates=["h", "cx"])
    assert "reset q[1];" in oq3


def test_compile_to_oq3_target_with_reset_keeps_reset_statement() -> None:
    """A target that lists reset compiles and keeps the reset statement."""
    target = Target(num_qubits=2)
    for instruction in (HGate(), CXGate(), Measure(), Reset()):
        target.add_instruction(instruction)

    oq3 = compile_to_oq3(_reset_basis_circuit(), target=target)

    assert "reset q[1];" in oq3


def test_to_oq3_verbatim_for_loop_using_loop_variable_has_no_gate_definitions() -> None:
    """A verbatim-wrapped for loop body using the loop variable keeps Braket gate names."""
    qc = QuantumCircuit(2)
    with qc.for_loop(range(2), Parameter("i")) as i:
        qc.r(i, 0, 0)
        qc.rzz(i, 0, 1)

    oq3 = to_oq3(qc, basis_gates={"r", "rzz"}, should_wrap_verbatim=True)
    assert "gate " not in oq3
    assert "prx(i, 0.0) q[0];" in oq3
    assert "zz(i) q[0], q[1];" in oq3


def test_compile_to_oq3_reset_on_sims() -> None:
    """Test that a simulator with the 'reset' operation works."""
    source = "OPENQASM 3.0;\nqubit[1] q;\nreset q[0];\n"
    sim = LocalSimulator()
    if "reset" not in sim.properties.action["braket.ir.openqasm.program"].supportedOperations:
        pytest.skip("Simulator does not publish reset in supportedOperations.")
    result = compile_to_oq3(source, braket_device=sim)
    assert "reset" in result


@pytest.mark.parametrize("verbatim", [False, True])
def test_to_oq3_rename_gates_false_keeps_qiskit_names(verbatim: bool) -> None:
    """Without renaming, gates keep their Qiskit names and arguments, in a verbatim box too."""
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.p(0.1, 0)
    circuit.sdg(1)
    circuit.cp(0.2, 0, 1)
    circuit.ch(0, 2)
    circuit.ccx(0, 1, 2)
    circuit.append(U3Gate(0.1, 0.2, 0.3), [0])
    gates = [
        "cx q[0], q[1];",
        "p(0.1) q[0];",
        "sdg q[1];",
        "cp(0.2) q[0], q[1];",
        "ch q[0], q[2];",
        "ccx q[0], q[1], q[2];",
        "u3(0.1, 0.2, 0.3) q[0];",
    ]
    body = ["#pragma braket verbatim", "box {", *gates, "}"] if verbatim else gates

    oq3 = to_oq3(
        circuit,
        basis_gates=["cx", "p", "sdg", "cp", "ch", "ccx", "u3"],
        should_wrap_verbatim=verbatim,
        rename_gates=False,
    )

    assert oq3.splitlines() == ["OPENQASM 3.0;", "qubit[3] q;", *body]


def test_to_oq3_rename_gates_false_in_control_flow_block() -> None:
    """Gates in a control-flow block keep their Qiskit names, and the phase is gphase."""
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.cx(0, 1)
        circuit.ch(0, 1)
        circuit.append(GlobalPhaseGate(0.5), [])
        circuit.append(U1Gate(0.1), [0])

    oq3 = to_oq3(circuit, basis_gates=["cx", "ch", "u1", "global_phase"], rename_gates=False)

    lines = oq3.splitlines()
    block = lines[lines.index("if (b[0]) {") + 1 : -1]
    assert lines[-1] == "}"
    assert sorted(block) == ["ch q[0], q[1];", "cx q[0], q[1];", "gphase(0.5);", "u1(0.1) q[0];"]


@pytest.mark.parametrize(
    ("basis_gates", "match"),
    [(None, "basis_gates is required"), (["u"], r"\['u1'\]")],
    ids=["no_basis_gates", "u1_not_in_basis"],
)
def test_to_oq3_rename_gates_false_rejects(basis_gates: list[str] | None, match: str) -> None:
    """Without renaming, basis_gates is required and u1 is not allowed as u."""
    circuit = QuantumCircuit(1)
    circuit.append(U1Gate(0.1), [0])

    with pytest.raises(ValueError, match=match):
        to_oq3(circuit, basis_gates=basis_gates, rename_gates=False)
