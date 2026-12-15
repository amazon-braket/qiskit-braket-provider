"""Tests for dynamic circuit support (if/else, for loops, while loops) in the Qiskit adapter."""

import math

import pytest
from qiskit import transpile
from qiskit.circuit import (
    CircuitInstruction,
    Clbit,
    ForLoopOp,
    IfElseOp,
    QuantumCircuit,
    WhileLoopOp,
)
from qiskit.circuit.library import CXGate, HGate, Measure, XGate, YGate, ZGate
from qiskit.transpiler import Target

from braket.default_simulator.openqasm.parser.openqasm_ast import (
    BooleanLiteral,
    BoolType,
    Cast,
    DiscreteSet,
    FunctionCall,
    Identifier,
    IntegerLiteral,
    RangeDefinition,
    UnaryExpression,
    UnaryOperator,
)
from qiskit_braket_provider import to_qiskit
from qiskit_braket_provider.providers.adapter import _compile, _QiskitProgramContext


def _get_if_else_ops(circuit: QuantumCircuit) -> list[CircuitInstruction]:
    """Extract all IfElseOp instructions from a circuit."""
    return [instr for instr in circuit.data if isinstance(instr.operation, IfElseOp)]


def _measure_clbit_indices(circuit: QuantumCircuit) -> list[int]:
    """Return the flat clbit index each measure in the given circuit writes to, in order."""
    return [
        circuit.clbits.index(instr.clbits[0])
        for instr in circuit.data
        if instr.operation.name == "measure"
    ]


def _get_ops_with_qubits(
    circuit: QuantumCircuit,
) -> list[tuple[str, list[int]]]:
    """Get (gate_name, qubit_indices) tuples for all non-measure ops in a circuit."""
    return [
        (instr.operation.name, [circuit.find_bit(q).index for q in instr.qubits])
        for instr in circuit.data
        if instr.operation.name != "measure"
    ]


@pytest.mark.parametrize(
    "qasm, expected_true_ops, expected_false_ops",
    [
        pytest.param(
            """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
} else {
    x q[1];
}
""",
            [("h", [1])],
            [("x", [1])],
            id="if_else_with_single_gates",
        ),
        pytest.param(
            """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
    x q[0];
} else {
    y q[0];
    z q[1];
}
""",
            [("h", [1]), ("x", [0])],
            [("y", [0]), ("z", [1])],
            id="if_else_with_multiple_gates_different_qubits",
        ),
        pytest.param(
            """
OPENQASM 3.0;
qubit[3] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 0) {
    h q[1];
    x q[2];
} else {
    y q[0];
}
""",
            [("h", [1]), ("x", [2])],
            [("y", [0])],
            id="asymmetric_branches_different_qubits",
        ),
        pytest.param(
            """
OPENQASM 3.0;
bit[1] c;
c[0] = measure $0;
if (c[0] == 1) {
    x $1;
} else {
    h $1;
}
""",
            [("x", [1])],
            [("h", [1])],
            id="physical_qubit_first_used_in_both_branches",
        ),
        pytest.param(
            """
OPENQASM 3.0;
bit[1] c;
c[0] = measure $0;
if (c[0] == 1) {
    x $1;
} else {
    h $2;
}
""",
            [("x", [1])],
            [("h", [2])],
            id="different_physical_qubits_first_used_in_each_branch",
        ),
        pytest.param(
            """
OPENQASM 3.0;
bit[1] c;
c[0] = measure $0;
if (c[0] == 1) {
    x $0;
} else {
    h $1;
}
""",
            [("x", [0])],
            [("h", [1])],
            id="physical_qubit_first_used_in_else_branch",
        ),
    ],
)
def test_if_else_branch_bodies(
    qasm: str,
    expected_true_ops: list[tuple[str, list[int]]],
    expected_false_ops: list[tuple[str, list[int]]],
):
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1

    op = if_else_ops[0].operation
    true_body, false_body = op.params

    assert _get_ops_with_qubits(true_body) == expected_true_ops
    assert _get_ops_with_qubits(false_body) == expected_false_ops


def test_if_only_no_else():
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1

    op = if_else_ops[0].operation
    true_body, false_body = op.params

    assert _get_ops_with_qubits(true_body) == [("h", [1])]
    assert false_body is None


@pytest.mark.parametrize(
    "body",
    ["int[8] x = 0;", ""],
    ids=["classical_only", "empty"],
)
def test_mcm_branch_empty_bodies(body: str):
    qasm = f"""
OPENQASM 3.0;
qubit[1] q;
bit c;
c = measure q[0];
if (c == 1) {{
    {body}
}}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1
    true_body, false_body = if_else_ops[0].operation.params
    assert list(true_body.data) == []
    assert false_body is None


@pytest.mark.parametrize(
    "condition_value, expected_value",
    [
        ("1", 1),
        ("0", 0),
    ],
    ids=["condition_1", "condition_0"],
)
def test_condition_value(condition_value: str, expected_value: int):
    qasm = f"""
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == {condition_value}) {{
    h q[1];
}}
"""
    qc = to_qiskit(qasm)
    op = _get_if_else_ops(qc)[0].operation
    clbit, value = op.condition
    assert isinstance(clbit, Clbit)
    assert qc.clbits.index(clbit) == 0
    assert value == expected_value


def test_condition_references_correct_clbit():
    """When multiple bit variables are declared, the condition should reference the right clbit."""
    qasm = """
OPENQASM 3.0;
qubit[3] q;
bit[2] a;
bit[2] b;
a[0] = measure q[0];
b[1] = measure q[1];
if (b[1] == 1) {
    h q[2];
}
"""
    qc = to_qiskit(qasm)
    instr = _get_if_else_ops(qc)[0]
    op = instr.operation
    clbit, value = op.condition

    # b starts at offset 2 (after a's 2 bits), b[1] is clbit index 3
    assert qc.clbits.index(clbit) == 3
    assert value == 1

    # IfElseOp should span all qubits and clbits
    assert [qc.find_bit(q).index for q in instr.qubits] == [0, 1, 2]
    assert [qc.find_bit(c).index for c in instr.clbits] == [0, 1, 2, 3]

    # Branch body gate targets correct qubit
    true_body = op.params[0]
    assert _get_ops_with_qubits(true_body) == [("h", [2])]


def test_if_else_circuit_dimensions():
    """Branch body circuits should have the same qubit/clbit counts as the main circuit."""
    qasm = """
OPENQASM 3.0;
qubit[3] q;
bit[2] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
} else {
    x q[2];
}
"""
    qc = to_qiskit(qasm)
    instr = _get_if_else_ops(qc)[0]
    op = instr.operation
    true_body, false_body = op.params

    assert true_body.num_qubits == qc.num_qubits
    assert true_body.num_clbits == qc.num_clbits
    assert false_body.num_qubits == qc.num_qubits
    assert false_body.num_clbits == qc.num_clbits

    assert _get_ops_with_qubits(true_body) == [("h", [1])]
    assert _get_ops_with_qubits(false_body) == [("x", [2])]

    # IfElseOp spans all qubits/clbits on the main circuit
    assert [qc.find_bit(q).index for q in instr.qubits] == [0, 1, 2]
    assert [qc.find_bit(c).index for c in instr.clbits] == [0, 1]


def test_gates_before_and_after_branch():
    """Gates outside the branch should appear on the main circuit, not inside the branch."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
x q[0];
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
}
y q[1];
"""
    qc = to_qiskit(qasm)

    main_ops = [
        (instr.operation.name, [qc.find_bit(q).index for q in instr.qubits]) for instr in qc.data
    ]
    assert main_ops[0] == ("x", [0])
    assert main_ops[1] == ("measure", [0])
    assert main_ops[2][0] == "if_else"
    assert main_ops[2][1] == [0, 1]
    assert main_ops[3] == ("y", [1])


def test_multiple_branches():
    """Multiple sequential if/else blocks should each produce their own IfElseOp."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
}
c[1] = measure q[1];
if (c[1] == 1) {
    x q[0];
}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 2

    # First branch: condition on c[0], h on q[1]
    op0 = if_else_ops[0].operation
    assert qc.clbits.index(op0.condition[0]) == 0
    assert _get_ops_with_qubits(op0.params[0]) == [("h", [1])]

    # Second branch: condition on c[1], x on q[0]
    op1 = if_else_ops[1].operation
    assert qc.clbits.index(op1.condition[0]) == 1
    assert _get_ops_with_qubits(op1.params[0]) == [("x", [0])]


def test_for_loop_before_measurement_works():
    """For loops that appear before any measurement produce a ForLoopOp."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
for int[8] i in [0:1] {
    h q[0];
}
c[0] = measure q[0];
"""
    qc = to_qiskit(qasm)
    for_ops = [instr for instr in qc.data if isinstance(instr.operation, ForLoopOp)]
    assert len(for_ops) == 1
    indexset, _, body = for_ops[0].operation.params
    assert indexset == range(2)
    assert len(body.data) == 1
    assert body.data[0].operation.name == "h"


def test_for_loop_after_unrelated_measurement_works():
    """A for loop after a measurement produces a ForLoopOp."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
for int[8] i in [0:1] {
    h q[1];
}
"""
    qc = to_qiskit(qasm)
    assert qc.data[0].operation.name == "measure"
    for_ops = [instr for instr in qc.data if isinstance(instr.operation, ForLoopOp)]
    assert len(for_ops) == 1
    indexset, _, body = for_ops[0].operation.params
    assert indexset == range(2)
    assert len(body.data) == 1
    assert body.data[0].operation.name == "h"


def test_for_loop_body_references_loop_var():
    """ForLoopOp body should reference the loop parameter symbolically."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
for int[8] i in [0:2] {
    rx(i * 0.5) q[0];
}
"""
    qc = to_qiskit(qasm)
    for_op = next(d.operation for d in qc.data if isinstance(d.operation, ForLoopOp))
    _, loop_param, body = for_op.params
    assert loop_param in body.parameters


def test_for_loop_var_as_qubit_index():
    """Using the loop variable as a qubit index should raise an error."""
    qasm = """
OPENQASM 3.0;
qubit[3] q;
for int[8] i in [0:3] {
    h q[i];
}
"""
    with pytest.raises(AttributeError):
        to_qiskit(qasm)


def test_for_loop_var_as_qubit_index_program():
    """Using the loop variable as a qubit index via Program should raise an error."""
    from braket.ir.openqasm import Program

    qasm = """
OPENQASM 3.0;
qubit[3] q;
for int[8] i in [0:3] {
    h q[i];
}
"""
    with pytest.raises(AttributeError):
        to_qiskit(Program(source=qasm))


def test_for_loop_mixed_classical_quantum_body():
    """A for loop with both quantum ops and classical side effects should raise."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
int[8] counter = 0;
for int[8] i in [0:3] {
    counter = counter + 1;
    rx(i * 0.5) q[0];
}
"""
    with pytest.raises(ValueError, match="modifies classical variable"):
        to_qiskit(qasm)


def test_for_loop_empty_range():
    """A for loop with an empty range should produce no operations."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
for int[8] i in [0:-1] {
    h q[0];
}
"""
    qc = to_qiskit(qasm)
    assert len(qc.data) == 0


def test_mcm_branch_inside_for_loop():
    """An MCM branching statement inside a for loop should produce a ForLoopOp."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
for int[8] i in [0:1] {
    if (c[0] == 1) {
        h q[1];
    } else {
        x q[1];
    }
}
"""
    qc = to_qiskit(qasm)
    for_ops = [instr for instr in qc.data if isinstance(instr.operation, ForLoopOp)]
    assert len(for_ops) == 1

    op = for_ops[0].operation
    indexset, _, body = op.params
    assert indexset == range(2)

    # The body should contain the IfElseOp
    if_else_ops = [instr for instr in body.data if isinstance(instr.operation, IfElseOp)]
    assert len(if_else_ops) == 1

    true_body, false_body = if_else_ops[0].operation.params
    assert _get_ops_with_qubits(true_body) == [("h", [1])]
    assert _get_ops_with_qubits(false_body) == [("x", [1])]


@pytest.fixture
def mcm_target() -> Target:
    t = Target(num_qubits=3)
    t.add_instruction(HGate())
    t.add_instruction(XGate())
    t.add_instruction(YGate())
    t.add_instruction(ZGate())
    t.add_instruction(CXGate())
    t.add_instruction(Measure())
    t.add_instruction(IfElseOp, name="if_else")
    return t


@pytest.mark.parametrize(
    "qasm, expected_if_else_count",
    [
        pytest.param(
            """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
} else {
    x q[1];
}
""",
            1,
            id="single_if_else",
        ),
        pytest.param(
            """
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
}
c[1] = measure q[1];
if (c[1] == 1) {
    x q[0];
}
""",
            2,
            id="multiple_if_else",
        ),
        pytest.param(
            """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
}
""",
            1,
            id="if_only_no_else",
        ),
    ],
)
def test_compile_preserves_if_else_ops(qasm: str, expected_if_else_count: int, mcm_target: Target):
    """IfElseOps should survive compilation through _compile."""
    result = _compile(to_qiskit(qasm), target=mcm_target)
    compiled_circuit = result.circuits[0]
    if_else_ops = [
        instr for instr in compiled_circuit.data if isinstance(instr.operation, IfElseOp)
    ]
    assert len(if_else_ops) == expected_if_else_count


def test_compile_if_else_branch_bodies_intact(mcm_target: Target):
    """Branch body gate content and qubit targets should be preserved after compilation."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
} else {
    x q[1];
}
"""
    result = _compile(to_qiskit(qasm), target=mcm_target)
    compiled_circuit = result.circuits[0]
    op = next(
        instr for instr in compiled_circuit.data if isinstance(instr.operation, IfElseOp)
    ).operation
    true_body, false_body = op.params

    assert _get_ops_with_qubits(true_body) == [("h", [1])]
    assert _get_ops_with_qubits(false_body) == [("x", [1])]


def test_compile_if_else_condition_preserved(mcm_target: Target):
    """The condition clbit and value should be preserved after compilation."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    h q[1];
}
"""
    result = _compile(to_qiskit(qasm), target=mcm_target)
    compiled_circuit = result.circuits[0]
    instr = next(i for i in compiled_circuit.data if isinstance(i.operation, IfElseOp))
    op = instr.operation
    clbit, value = op.condition
    assert isinstance(clbit, Clbit)
    assert compiled_circuit.clbits.index(clbit) == 0
    assert value == 1

    # Verify the IfElseOp spans the right qubits on the compiled circuit
    qubit_indices = [compiled_circuit.find_bit(q).index for q in instr.qubits]
    assert 0 in qubit_indices
    assert 1 in qubit_indices


def test_static_true_condition_takes_if_branch():
    """A static true condition should execute only the if block."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
if (1 == 1) {
    h q[0];
} else {
    x q[0];
}
c[0] = measure q[0];
"""
    qc = to_qiskit(qasm)
    ops = _get_ops_with_qubits(qc)
    assert ("h", [0]) in ops
    assert ("x", [0]) not in ops


def test_static_false_condition_takes_else_branch():
    """A static false condition should execute only the else block."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
if (0 == 1) {
    h q[0];
} else {
    x q[0];
}
c[0] = measure q[0];
"""
    qc = to_qiskit(qasm)
    ops = _get_ops_with_qubits(qc)
    assert ("x", [0]) in ops
    assert ("h", [0]) not in ops


def test_while_loop_before_measurement():
    """A while loop with a static condition should execute normally."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
int[8] i = 0;
while (i < 2) {
    h q[0];
    i += 1;
}
c[0] = measure q[0];
"""
    qc = to_qiskit(qasm)
    h_count = sum(1 for name, _ in _get_ops_with_qubits(qc) if name == "h")
    assert h_count == 2


def test_for_loop_with_break():
    """break statements in for loops are not supported."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
for int[8] i in {0, 1, 2} {
    h q[0];
    break;
}
c[0] = measure q[0];
"""
    with pytest.raises(NotImplementedError, match="break statements are not supported"):
        to_qiskit(qasm)


def test_for_loop_with_continue():
    """continue statements in for loops are not supported."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
for int[8] i in {0, 1} {
    continue;
    h q[0];
}
c[0] = measure q[0];
"""
    with pytest.raises(NotImplementedError, match="continue statements are not supported"):
        to_qiskit(qasm)


def test_condition_literal_on_lhs():
    """Condition with literal on the left side: if (1 == c[0])."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (1 == c[0]) {
    h q[1];
}
"""
    qc = to_qiskit(qasm)
    op = _get_if_else_ops(qc)[0].operation
    clbit, value = op.condition
    assert qc.clbits.index(clbit) == 0
    assert value == 1


def test_condition_bare_identifier():
    """Condition on a single-bit variable without indexing: if (c == 1)."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
if (c == 1) {
    h q[1];
}
"""
    qc = to_qiskit(qasm)
    op = _get_if_else_ops(qc)[0].operation
    clbit, value = op.condition
    assert qc.clbits.index(clbit) == 0
    assert value == 1
    assert _get_ops_with_qubits(op.params[0]) == [("h", [1])]


def test_while_loop_with_break():
    """break statements in while loops are not supported."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
int[8] i = 0;
while (i < 5) {
    h q[0];
    i += 1;
    break;
}
c[0] = measure q[0];
"""
    with pytest.raises(NotImplementedError, match="break statements are not supported"):
        to_qiskit(qasm)


def test_while_loop_with_continue():
    """continue statements in while loops are not supported."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
int[8] i = 0;
while (i < 2) {
    i += 1;
    continue;
    h q[0];
}
c[0] = measure q[0];
"""
    with pytest.raises(NotImplementedError, match="continue statements are not supported"):
        to_qiskit(qasm)


def test_resolve_clbit_index_unsupported_type():
    ctx = _QiskitProgramContext()
    with pytest.raises(TypeError, match="Unsupported condition operand type"):
        ctx._resolve_clbit_index(IntegerLiteral(value=0))


def test_bare_indexed_identifier_condition():
    """Condition `if (c[0])` should be treated as `if (c[0] == 1)`."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0]) {
    h q[1];
} else {
    x q[1];
}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1

    op = if_else_ops[0].operation
    clbit, value = op.condition
    assert qc.clbits.index(clbit) == 0
    assert value == 1

    true_body, false_body = op.params
    assert _get_ops_with_qubits(true_body) == [("h", [1])]
    assert _get_ops_with_qubits(false_body) == [("x", [1])]


def test_bare_identifier_condition_mcm():
    """Condition `if (c)` on a single-bit variable should be treated as `if (c == 1)`."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
if (c) {
    h q[1];
}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1

    op = if_else_ops[0].operation
    clbit, value = op.condition
    assert qc.clbits.index(clbit) == 0
    assert value == 1
    assert _get_ops_with_qubits(op.params[0]) == [("h", [1])]


@pytest.mark.parametrize(
    "condition, expected_clbit",
    [
        pytest.param("c[-1]", 2, id="bare_last_bit"),
        pytest.param("c[-2]", 1, id="bare_second_to_last_bit"),
        pytest.param("c[-3]", 0, id="bare_first_bit"),
        pytest.param("c[-1] == 1", 2, id="eq_lhs"),
        pytest.param("1 == c[-2]", 1, id="eq_rhs"),
        pytest.param("c[1]", 1, id="bare_positive"),
        pytest.param("c[2] == 1", 2, id="eq_positive"),
    ],
)
def test_indexed_condition_resolves_clbit(condition: str, expected_clbit: int):
    """Negative indices into a bit register count back from its end."""
    qasm = f"""
OPENQASM 3.0;
qubit[3] q;
bit[3] c;
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
if ({condition}) {{
    h q[0];
}}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1
    clbit, value = if_else_ops[0].operation.condition
    assert qc.clbits.index(clbit) == expected_clbit
    assert value == 1


@pytest.mark.parametrize(
    "declarations, expected_clbit",
    [
        pytest.param("bit[2] c;", 1, id="only_register"),
        pytest.param("bit[1] a;\nbit[2] c;", 2, id="offset_register"),
    ],
)
def test_negative_index_condition_end_to_end(declarations: str, expected_clbit: int):
    """`if (c[-1])` conditions on the last bit of `c`, even when `c` is not the first register."""
    qasm = f"""
OPENQASM 3.0;
qubit[2] q;
{declarations}
x q[0];
c[1] = measure q[0];
if (c[-1]) {{
    x q[1];
}}
c[0] = measure q[1];
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1
    clbit, value = if_else_ops[0].operation.condition
    assert qc.clbits.index(clbit) == expected_clbit
    assert value == 1
    assert _get_ops_with_qubits(if_else_ops[0].operation.params[0]) == [("x", [1])]
    assert _measure_clbit_indices(qc) == [expected_clbit, expected_clbit - 1]


@pytest.mark.parametrize(
    "condition, match",
    [
        pytest.param("c[-3]", r"Index -3 is out of range for 'c', which has size 2\.", id="neg"),
        pytest.param("c[2] == 1", r"Index 2 is out of range for 'c', which has size 2\.", id="pos"),
    ],
)
def test_out_of_range_index_condition_raises(condition: str, match: str):
    """An index outside the declared register size is rejected."""
    qasm = f"""
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
c[0] = measure q[0];
if ({condition}) {{
    h q[1];
}}
"""
    with pytest.raises(IndexError, match=match):
        to_qiskit(qasm)


def test_symbolic_loop_index_condition_raises():
    """A condition indexed by the variable of a loop that is not unrolled is not supported yet."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
c[0] = measure q[0];
for int i in [0:1] {
    if (c[i]) {
        h q[1];
    }
}
"""
    with pytest.raises(
        NotImplementedError,
        match=r"Index into 'c' in a branching condition does not evaluate to an integer.*"
        r"symbolic indices in branching conditions are not supported yet",
    ):
        to_qiskit(qasm)


@pytest.mark.parametrize(
    "declarations, expected_clbit",
    [
        pytest.param("bit[2] c;", 1, id="only_register"),
        pytest.param("bit[1] a;\nbit[2] c;", 2, id="offset_register"),
    ],
)
def test_negative_index_measure_destination(declarations: str, expected_clbit: int):
    """`c[-1] = measure q[0]` measures into the last bit of `c`."""
    qasm = f"""
OPENQASM 3.0;
qubit[1] q;
{declarations}
c[-1] = measure q[0];
"""
    qc = to_qiskit(qasm)
    assert _measure_clbit_indices(qc) == [expected_clbit]


@pytest.mark.parametrize(
    "declarations, measurement, match",
    [
        pytest.param(
            "bit[2] c;\nbit[2] d;",
            "c[2] = measure q[0];",
            r"Index 2 is out of range for 'c', which has size 2\.",
            id="index_past_end",
        ),
        pytest.param(
            "bit[2] c;\nbit[2] d;",
            "c[{0, 3}] = measure q;",
            r"Index 3 is out of range for 'c', which has size 2\.",
            id="discrete_set",
        ),
        pytest.param(
            "bit[2] c;\nbit[2] d;",
            "c[1:2] = measure q;",
            r"Index 2 is out of range for 'c', which has size 2\.",
            id="range",
        ),
        pytest.param(
            "bit c;\nbit[2] d;",
            "c[0] = measure q[0];",
            r"'c' is a scalar bit and cannot be indexed\.",
            id="scalar_bit",
        ),
    ],
)
def test_out_of_range_measure_destination_raises(declarations: str, measurement: str, match: str):
    """A measurement into an index outside its register is rejected, not written to another bit."""
    qasm = f"""
OPENQASM 3.0;
qubit[2] q;
{declarations}
{measurement}
"""
    with pytest.raises(IndexError, match=match):
        to_qiskit(qasm)


def test_unsupported_operator_in_condition():
    """Operators other than == should raise TypeError."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] != 1) {
    h q[1];
}
"""
    with pytest.raises(NotImplementedError, match=r"Unsupported operator.*Only '==' is supported"):
        to_qiskit(qasm)


def test_is_mcm_dependent_for_loop_set_declarations():
    """For-loop set_declaration nodes (``RangeDefinition`` / ``DiscreteSet``)
    are always treated as MCM-dependent so the interpreter routes them
    through ``evaluate_for_range`` (to produce a ``ForLoopOp``) even when
    the range is static.
    """
    ctx = _QiskitProgramContext()
    assert ctx.is_mcm_dependent(
        RangeDefinition(start=IntegerLiteral(0), end=IntegerLiteral(1), step=None)
    )
    assert ctx.is_mcm_dependent(DiscreteSet(values=[IntegerLiteral(0), IntegerLiteral(1)]))


def test_evaluate_expression_unary():
    """UnaryExpression should be handled by _evaluate_expression."""
    ctx = _QiskitProgramContext()
    result = ctx._evaluate_expression(
        UnaryExpression(op=UnaryOperator["!"], expression=BooleanLiteral(value=True))
    )
    assert result.value is False


def test_evaluate_expression_cast():
    """Cast should be handled by _evaluate_expression."""
    ctx = _QiskitProgramContext()
    result = ctx._evaluate_expression(Cast(type=BoolType(), argument=IntegerLiteral(value=1)))
    assert result.value is True


def test_evaluate_expression_unsupported_type():
    """An unsupported expression type should raise TypeError."""
    ctx = _QiskitProgramContext()
    with pytest.raises(TypeError, match="Cannot evaluate expression of type"):
        ctx._evaluate_expression(FunctionCall(name=None, arguments=[]))


def test_evaluate_expression_list():
    """A list input should evaluate each element."""
    ctx = _QiskitProgramContext()
    result = ctx._evaluate_expression([IntegerLiteral(value=1), IntegerLiteral(value=2)])
    assert len(result) == 2
    assert result[0].value == 1
    assert result[1].value == 2


def test_multi_bit_register_condition_raises():
    """Using a multi-bit register as a bare condition should raise TypeError."""
    qasm = """
OPENQASM 3.0;
qubit[3] q;
bit[3] c;
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
if (c == 3) {
    h q[0];
}
"""
    with pytest.raises(
        TypeError, match=r"Multi-bit register.*cannot be used as a single-bit condition"
    ):
        to_qiskit(qasm)


def test_single_bit_sized_register_condition():
    """Using a 1-bit sized register (bit[1]) as an unindexed condition should succeed."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
c[0] = measure q[0];
if (c == 1) {
    h q[0];
}
"""
    qc = to_qiskit(qasm)
    if_ops = [inst for inst in qc.data if inst.operation.name == "if_else"]
    assert len(if_ops) == 1
    assert if_ops[0].operation.condition == (qc.clbits[0], True)


def test_nested_if_else():
    """Nested if/else should produce an IfElseOp inside the outer IfElseOp's true body."""
    qasm = """
OPENQASM 3.0;
qubit[3] q;
bit[2] c;
c[0] = measure q[0];
c[1] = measure q[1];
if (c[0] == 1) {
    if (c[1] == 1) {
        h q[2];
    } else {
        x q[2];
    }
}
"""
    qc = to_qiskit(qasm)
    outer_ops = _get_if_else_ops(qc)
    assert len(outer_ops) == 1

    outer = outer_ops[0].operation
    true_body, false_body = outer.params
    assert false_body is None

    # The outer true body should contain a nested IfElseOp
    inner_ops = _get_if_else_ops(true_body)
    assert len(inner_ops) == 1

    inner = inner_ops[0].operation
    inner_true, inner_false = inner.params
    assert _get_ops_with_qubits(inner_true) == [("h", [2])]
    assert _get_ops_with_qubits(inner_false) == [("x", [2])]


def test_physical_qubit_inside_branch_expands_circuit():
    """A physical qubit reference inside a branch should expand the main circuit."""
    qasm = """
OPENQASM 3.0;
bit[1] c;
x $0;
c[0] = measure $0;
if (c[0] == 1) {
    h $4;
}
"""
    qc = to_qiskit(qasm)
    assert qc.num_qubits == 5
    op = _get_if_else_ops(qc)[0].operation
    true_body = op.params[0]
    assert _get_ops_with_qubits(true_body) == [("h", [4])]


def test_mcm_while_loop():
    """A while loop conditioned on a measurement result produces a WhileLoopOp."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
while (c == 0) {
    x q[1];
    c = measure q[0];
}
"""
    qc = to_qiskit(qasm)
    while_ops = [instr for instr in qc.data if isinstance(instr.operation, WhileLoopOp)]
    assert len(while_ops) == 1

    op = while_ops[0].operation
    clbit, value = op.condition
    assert qc.clbits.index(clbit) == 0
    assert value == 0

    body = op.params[0]
    body_ops = [
        (instr.operation.name, [body.find_bit(q).index for q in instr.qubits])
        for instr in body.data
    ]
    assert body_ops == [("x", [1]), ("measure", [0])]


def test_mcm_while_loop_bare_identifier():
    """A while loop with a bare identifier condition (no ==) produces a WhileLoopOp."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
while (c) {
    h q[1];
    c = measure q[0];
}
"""
    qc = to_qiskit(qasm)
    while_ops = [instr for instr in qc.data if isinstance(instr.operation, WhileLoopOp)]
    assert len(while_ops) == 1

    op = while_ops[0].operation
    clbit, value = op.condition
    assert qc.clbits.index(clbit) == 0
    assert value == 1  # bare identifier implies == 1


def test_mcm_while_loop_circuit_dimensions():
    """WhileLoopOp body should have the same dimensions as the main circuit."""
    qasm = """
OPENQASM 3.0;
qubit[3] q;
bit[2] c;
c[0] = measure q[0];
while (c[0] == 1) {
    x q[1];
    c[0] = measure q[0];
}
"""
    qc = to_qiskit(qasm)
    while_ops = [instr for instr in qc.data if isinstance(instr.operation, WhileLoopOp)]
    assert len(while_ops) == 1

    body = while_ops[0].operation.params[0]
    assert body.num_qubits == qc.num_qubits
    assert body.num_clbits == qc.num_clbits


def test_mcm_while_loop_with_branch_inside():
    """A while loop containing an MCM branch should produce WhileLoopOp with IfElseOp body."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
while (c == 1) {
    if (c == 1) {
        x q[1];
    }
    c = measure q[0];
}
"""
    qc = to_qiskit(qasm)
    while_ops = [instr for instr in qc.data if isinstance(instr.operation, WhileLoopOp)]
    assert len(while_ops) == 1

    body = while_ops[0].operation.params[0]
    body_op_names = [instr.operation.name for instr in body.data]
    assert "if_else" in body_op_names
    assert "measure" in body_op_names


def test_static_while_loop_unchanged():
    """A while loop with a static condition should still unroll normally."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bool flag = true;
while (flag) {
    h q[0];
    flag = false;
}
"""
    qc = to_qiskit(qasm)
    while_ops = [instr for instr in qc.data if isinstance(instr.operation, WhileLoopOp)]
    assert len(while_ops) == 0
    op_names = [instr.operation.name for instr in qc.data]
    assert "h" in op_names


def test_mcm_while_loop_empty_body():
    """A while loop conditioned on MCM with no quantum ops in body raises ValueError."""
    qasm = """
OPENQASM 3.0;
qubit[1] q;
bit c;
c = measure q[0];
while (c == 1) {
    int[8] x = 0;
}
"""
    with pytest.raises(ValueError, match="empty body"):
        to_qiskit(qasm)


def test_mcm_while_loop_break():
    """break in an MCM while loop raises NotImplementedError."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
while (c == 1) {
    x q[1];
    break;
}
"""
    with pytest.raises(NotImplementedError, match="break statements are not supported"):
        to_qiskit(qasm)


def test_mcm_while_loop_unsupported_operator():
    """A while loop with != operator raises NotImplementedError."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
while (c != 0) {
    x q[1];
    c = measure q[0];
}
"""
    with pytest.raises(NotImplementedError, match="Unsupported operator"):
        to_qiskit(qasm)


def test_for_loop_body_expands_circuit():
    """A physical qubit reference inside a for-loop body expands the main circuit."""
    qasm = """
OPENQASM 3.0;
bit[1] c;
x $0;
c[0] = measure $0;
for int[8] i in [0:1] {
    if (c[0] == 1) {
        h $4;
    }
    bit[1] extra;
    extra[0] = measure $1;
}
"""
    qc = to_qiskit(qasm)
    assert qc.num_qubits == 5
    assert qc.num_clbits == 2


def test_while_loop_body_expands_circuit():
    """A physical qubit reference inside a while-loop body expands the main circuit."""
    qasm = """
OPENQASM 3.0;
bit[1] c;
x $0;
c[0] = measure $0;
while (c[0] == 1) {
    h $4;
    bit[1] extra;
    extra[0] = measure $1;
    c[0] = measure $0;
}
"""
    qc = to_qiskit(qasm)
    assert qc.num_qubits == 5
    assert qc.num_clbits == 2


def test_classical_bit_declared_inside_branch_expands_circuit():
    """A classical bit declared inside a branch should expand the main circuit."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
if (c == 1) {
    bit d;
    d = measure q[1];
}
"""
    qc = to_qiskit(qasm)
    assert qc.num_clbits == 2


def test_mark_mcm_dependent_makes_variable_mcm_dependent():
    context = _QiskitProgramContext()
    context.add_qubits("q", 2)
    context.declare_variable("c", BoolType())
    context.mark_mcm_dependent("c")
    assert context.is_mcm_dependent(Identifier("c"))


def test_unmarked_variable_is_not_mcm_dependent():
    context = _QiskitProgramContext()
    context.add_qubits("q", 1)
    context.declare_variable("c", BoolType())
    assert not context.is_mcm_dependent(Identifier("c"))


def test_track_mcm_dependency_propagates_from_mcm_variable():
    context = _QiskitProgramContext()
    context.add_qubits("q", 1)
    context.declare_variable("c", BoolType())
    context.declare_variable("d", BoolType())
    context.mark_mcm_dependent("c")
    context.track_mcm_dependency("d", Identifier("c"))
    assert context.is_mcm_dependent(Identifier("d"))


def test_track_mcm_dependency_clears_when_rvalue_not_mcm():
    context = _QiskitProgramContext()
    context.add_qubits("q", 1)
    context.declare_variable("c", BoolType())
    context.declare_variable("d", BoolType())
    context.mark_mcm_dependent("d")
    assert context.is_mcm_dependent(Identifier("d"))
    context.track_mcm_dependency("d", Identifier("c"))
    assert not context.is_mcm_dependent(Identifier("d"))


def test_iter_classical_scopes_yields_once():
    context = _QiskitProgramContext()
    count = sum(1 for _ in context.iter_classical_scopes(IntegerLiteral(0)))
    assert count == 1


def test_is_mcm_dependent_range_definition():
    context = _QiskitProgramContext()
    assert context.is_mcm_dependent(RangeDefinition(IntegerLiteral(0), IntegerLiteral(3), None))


def test_is_mcm_dependent_discrete_set():
    context = _QiskitProgramContext()
    assert context.is_mcm_dependent(DiscreteSet([IntegerLiteral(1), IntegerLiteral(2)]))


def test_is_mcm_dependent_literal_not_dependent():
    context = _QiskitProgramContext()
    assert not context.is_mcm_dependent(IntegerLiteral(42))


def test_is_mcm_dependent_through_full_program():
    """End-to-end: measure marks variable, which is then detected as MCM-dependent."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) {
    x q[1];
}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1


def test_classical_assignment_propagates_mcm():
    """Variable assigned from MCM result should be detected as MCM-dependent."""
    context = _QiskitProgramContext()
    context.add_qubits("q", 2)
    context.declare_variable("c", BoolType())
    context.declare_variable("d", BoolType())
    context.mark_mcm_dependent("c")
    context.track_mcm_dependency("d", Identifier("c"))
    assert context.is_mcm_dependent(Identifier("d"))


def test_negated_condition_raises_not_implemented():
    """A negated MCM condition like !c should raise NotImplementedError."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
if (!c) {
    x q[1];
}
"""
    with pytest.raises(NotImplementedError, match="Unsupported condition type"):
        to_qiskit(qasm)


def test_negated_while_condition_raises_not_implemented():
    """A negated MCM condition in a while loop should raise NotImplementedError."""
    qasm = """
OPENQASM 3.0;
qubit[2] q;
bit c;
c = measure q[0];
while (!c) {
    x q[1];
    c = measure q[0];
}
"""
    with pytest.raises(NotImplementedError, match="Unsupported condition type"):
        to_qiskit(qasm)


def test_mcm_propagation_through_classical_assignment():
    """MCM dependency should propagate through intermediate classical assignments."""
    qasm = """
OPENQASM 3.0;
qubit[3] __qubits__;
bit[1] mcm;
bit __bit_1__;
__bit_1__ = measure __qubits__[1];
mcm[0] = __bit_1__;
if (mcm[0] == 1) {
    x __qubits__[2];
}
"""
    qc = to_qiskit(qasm)
    if_else_ops = _get_if_else_ops(qc)
    assert len(if_else_ops) == 1


@pytest.mark.parametrize(
    "qasm",
    [
        """
        OPENQASM 3.0;
        bit[1] b;
        qubit[1] q;
        b[0] = measure q[0];
        if (b[0] == 1) { x q[0]; } else { h q[0]; }
        """,
        """
        OPENQASM 3.0;
        bit[1] b;
        qubit[1] q;
        b[0] = measure q[0];
        while (b[0] == 0) { x q[0]; b[0] = measure q[0]; }
        """,
        """
        OPENQASM 3.0;
        bit[1] b;
        qubit[1] q;
        for int i in [0:2] { h q[0]; b[0] = measure q[0]; }
        """,
    ],
    ids=["if-else", "while", "for"],
)
def test_control_flow_body_circuit_is_drawable(qasm: str):
    """Control-flow body sub-circuits share the parent's bit objects so the drawer works."""
    qc = to_qiskit(qasm)
    print(qc)

    ctrl_op = next(
        inst for inst in qc.data if isinstance(inst.operation, (IfElseOp, ForLoopOp, WhileLoopOp))
    )
    for block in ctrl_op.operation.blocks:
        assert list(block.qubits) == list(qc.qubits)
        assert list(block.clbits) == list(qc.clbits)


@pytest.mark.parametrize(
    "parent_gphase,expected_parent,body_gphase,expected_body",
    [
        ("", 0, "", 0),
        ("gphase(pi/4);", math.pi / 4, "", math.pi / 4),
        ("", 0, "gphase(pi/2);", math.pi / 2),
        ("gphase(pi/4);", math.pi / 4, "gphase(pi/2);", math.pi / 4 + math.pi / 2),
    ],
    ids=["no-phase", "parent-only", "body-only", "both"],
)
def test_control_flow_body_global_phase_behavior(
    parent_gphase: str, expected_parent: float, body_gphase: str, expected_body: float
):
    """Document the full global_phase behavior across control-flow scope boundaries."""
    qasm = f"""
    OPENQASM 3.0;
    bit[1] b;
    qubit[1] q;
    {parent_gphase}
    b[0] = measure q[0];
    if (b[0] == 1) {{ {body_gphase} x q[0]; }}
    """
    qc = to_qiskit(qasm)
    if_op = next(inst for inst in qc.data if isinstance(inst.operation, IfElseOp))
    [body] = if_op.operation.blocks

    assert qc.global_phase == pytest.approx(expected_parent)
    assert body.global_phase == pytest.approx(expected_body)


@pytest.mark.parametrize(
    "qasm",
    [
        """
OPENQASM 3;
c[0] = measure $1;
""",
        """
OPENQASM 3;
c[1] = measure $1;
""",
        """
OPENQASM 3;
bit[1] z;
h $0;
z[0] = measure $0;
if (z[0] == 0) {
    c[1] = measure $0;
}
""",
        """
OPENQASM 3;
#pragma braket verbatim
box {
    rx(0.1) $0;
    c[1] = measure $0;
}
""",
        """
OPENQASM 3;
bit[1] z;
h $0;
z[0] = measure $0;
if (z[0] == 0) {
    if (z[0] == 0) {
        c[1] = measure $0;
    }
}
""",
        """
OPENQASM 3;
bit[1] z;
h $0;
z[0] = measure $0;
#pragma braket verbatim
box {
    rx(0.1) $0;
}
if (z[0] == 0) {
    c[1] = measure $0;
}
""",
    ],
    ids=["idx-0", "idx-1", "if-body", "verbatim-box", "nested-if", "if-after-verbatim"],
)
def test_measure_assignment_to_undeclared_register_raises(qasm: str):
    with pytest.raises(ValueError, match=r"Classical bit register 'c' is not declared"):
        to_qiskit(qasm)


@pytest.mark.parametrize(
    ("qasm", "expected_clbit_indices"),
    [
        (
            """
OPENQASM 3;
qubit[2] q;
bit[2] a;
bit[2] b;
a[0] = measure q[0];
b[1] = measure q[1];
""",
            [0, 3],
        ),
        (
            """
OPENQASM 3;
qubit[3] q;
bit[1] a;
bit[2] b;
bit[1] c;
b[0] = measure q[0];
b[1] = measure q[1];
""",
            [1, 2],
        ),
        (
            """
OPENQASM 3;
qubit[2] q;
bit[1] a;
bit[3] b;
a[0] = measure q[0];
b[2] = measure q[1];
""",
            [0, 3],
        ),
        (
            """
OPENQASM 3;
qubit[2] q;
bit[1] a;
bit[1] b;
bit[2] c;
c[1] = measure q[0];
""",
            [3],
        ),
    ],
    ids=["two-registers", "three-registers-middle", "mixed-sizes", "three-registers-last"],
)
def test_indexed_measure_routes_to_correct_register(qasm: str, expected_clbit_indices: list[int]):
    qc = to_qiskit(qasm)
    assert _measure_clbit_indices(qc) == expected_clbit_indices


def test_whole_register_measure_routes_to_correct_register_with_multiple_bit_registers():
    qasm = """
OPENQASM 3;
qubit[2] q;
bit[2] a;
bit[2] c;
c = measure q;
"""
    qc = to_qiskit(qasm)
    assert _measure_clbit_indices(qc) == [2, 3]  # c starts at flat 2


def test_indexed_measure_inside_if_body_routes_to_correct_register():
    qasm = """
OPENQASM 3;
qubit[2] q;
bit[2] a;
bit[2] b;
h q[0];
a[0] = measure q[0];
if (a[0] == 1) {
    b[1] = measure q[1];
}
"""
    qc = to_qiskit(qasm)
    body = _get_if_else_ops(qc)[0].operation.params[0]
    assert _measure_clbit_indices(body) == [3]  # b[1]


def test_indexed_measure_routes_correctly_for_register_declared_inside_if_body():
    qasm = """
OPENQASM 3;
qubit[2] q;
bit[2] c;
c[0] = measure q[0];
if (c[0] == 1) {
    bit[2] d;
    d[1] = measure q[1];
}
"""
    qc = to_qiskit(qasm)
    assert qc.num_clbits == 4  # d's clbits propagate back to the parent
    body = _get_if_else_ops(qc)[0].operation.params[0]
    assert _measure_clbit_indices(body) == [3]  # d[1]: d starts at flat 2


@pytest.mark.parametrize(
    "body",
    [
        "measure q[1];",
        "measure q;",
        "bit[1] c;\nc[0] = measure q[0];\nmeasure q[1];",
        "bit[1] c;\nc[0] = measure q[0];\nif (c[0] == 1) {\n    measure q[1];\n}",
    ],
    ids=["single_qubit", "register", "after_assigned_measure", "inside_branch"],
)
def test_bare_measure_without_classical_destination_raises(body: str):
    """A measurement whose result isn't assigned to a bit is rejected."""
    with pytest.raises(ValueError, match="without a classical destination"):
        to_qiskit(f"OPENQASM 3.0;\nqubit[2] q;\n{body}")


def test_output_bit_register_named_after_variable():
    """An output bit register becomes a classical register of the same name and size."""
    qasm = """
OPENQASM 3.0;
output bit[2] c;
qubit[2] q;
h q[0];
cnot q[0], q[1];
c[0] = measure q[0];
c[1] = measure q[1];
"""
    qc = to_qiskit(qasm)
    assert [(creg.name, creg.size) for creg in qc.cregs] == [("c", 2)]
    assert qc.num_clbits == 2


def test_scalar_output_bit_register():
    """A scalar output bit becomes a single-bit classical register."""
    qasm = """
OPENQASM 3.0;
output bit c;
qubit[1] q;
h q[0];
c = measure q[0];
"""
    qc = to_qiskit(qasm)
    assert [(creg.name, creg.size) for creg in qc.cregs] == [("c", 1)]
    assert qc.num_clbits == 1


def test_multiple_output_variables():
    """Each output variable gets its own register, in declaration order."""
    qasm = """
OPENQASM 3.0;
output bit[2] first;
output bit second;
qubit[3] q;
first[0] = measure q[0];
first[1] = measure q[1];
second = measure q[2];
"""
    qc = to_qiskit(qasm)
    assert [(creg.name, creg.size) for creg in qc.cregs] == [("first", 2), ("second", 1)]
    assert qc.num_clbits == 3


def test_output_register_starts_after_earlier_declarations():
    """An output register covers only its own bits, offset past earlier declarations."""
    qasm = """
OPENQASM 3.0;
bit[3] scratch;
output bit[2] c;
qubit[2] q;
c[0] = measure q[0];
c[1] = measure q[1];
"""
    qc = to_qiskit(qasm)
    (creg,) = qc.cregs
    assert (creg.name, creg.size) == ("c", 2)
    assert qc.find_bit(creg[0]).index == 3  # c starts after scratch's 3 bits
    assert qc.num_clbits == 5


def test_measurement_lands_in_output_register_bit():
    """A measurement into an indexed output element targets that element's bit."""
    qasm = """
OPENQASM 3.0;
output bit[2] c;
qubit[1] q;
c[1] = measure q[0];
"""
    qc = to_qiskit(qasm)
    (creg,) = qc.cregs
    assert _measure_clbit_indices(qc) == [1]  # c[1]
    assert qc.clbits[1] == creg[1]


def test_const_sized_output_register():
    """An output register sized by a constant expression resolves to that size."""
    qasm = """
OPENQASM 3.0;
const int n = 3;
output bit[n] c;
qubit[3] q;
c = measure q;
"""
    qc = to_qiskit(qasm)
    assert [(creg.name, creg.size) for creg in qc.cregs] == [("c", 3)]


def test_output_register_with_mid_circuit_measurement_branch():
    """An output register coexists with branching on a mid-circuit measurement."""
    qasm = """
OPENQASM 3.0;
output bit[1] c;
qubit[2] q;
h q[0];
c[0] = measure q[0];
if (c[0]) {
    x q[1];
}
"""
    qc = to_qiskit(qasm)
    assert [(creg.name, creg.size) for creg in qc.cregs] == [("c", 1)]
    assert len(_get_if_else_ops(qc)) == 1


def test_output_variables_recorded_in_metadata():
    """Output declarations are marked in metadata, since a register cannot carry that fact."""
    qasm = """
OPENQASM 3.0;
output bit[2] first;
output bit second;
qubit[2] q;
"""
    qc = to_qiskit(qasm)
    declared = qc.metadata["braket_output_variables"]
    assert list(declared) == ["first", "second"]
    assert declared["first"].size.value == 2
    assert declared["second"].size is None  # scalar bit, not bit[1]


def test_output_metadata_survives_transpilation():
    """The output marker reaches a serializer, which runs after transpilation."""
    qasm = """
OPENQASM 3.0;
output bit[2] c;
qubit[2] q;
h q[0];
cnot q[0], q[1];
c[0] = measure q[0];
c[1] = measure q[1];
"""
    qc = transpile(to_qiskit(qasm), basis_gates=["rz", "sx", "cx"])
    assert list(qc.metadata["braket_output_variables"]) == ["c"]


def test_plain_bit_declaration_records_no_output_metadata():
    """A non-output bit declaration leaves no output marker to misread."""
    qasm = """
OPENQASM 3.0;
bit[2] c;
qubit[2] q;
c[0] = measure q[0];
"""
    qc = to_qiskit(qasm)
    assert "braket_output_variables" not in qc.metadata


def test_plain_bit_declaration_creates_no_register():
    """A non-output bit declaration stays as loose classical bits."""
    qasm = """
OPENQASM 3.0;
bit[2] c;
qubit[2] q;
c[0] = measure q[0];
c[1] = measure q[1];
"""
    qc = to_qiskit(qasm)
    assert qc.cregs == []
    assert qc.num_clbits == 2


@pytest.mark.parametrize(
    "declaration, type_name",
    [
        ("output int x;", "IntType"),
        ("output uint x;", "UintType"),
        ("output float x;", "FloatType"),
        ("output bool x;", "BoolType"),
        ("output angle[4] x;", "AngleType"),
    ],
)
def test_unsupported_output_type(declaration: str, type_name: str):
    """Output variables that a Qiskit circuit cannot report are rejected."""
    qasm = f"""
OPENQASM 3.0;
{declaration}
qubit[1] q;
h q[0];
"""
    with pytest.raises(
        TypeError, match=rf"Output variable 'x' of type {type_name} is not supported"
    ):
        to_qiskit(qasm)
