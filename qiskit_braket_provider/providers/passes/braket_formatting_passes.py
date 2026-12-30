"""Transpiler passes and string post-processing helpers for Braket-compatible OQ3 emission."""

import re
from collections.abc import Callable, Collection, Iterable, Sequence
from math import pi

import numpy as np
from qiskit.circuit import (
    CONTROL_FLOW_OP_NAMES,
    ClassicalRegister,
    ControlledGate,
    Gate,
    IfElseOp,
    Instruction,
    Measure,
    QuantumCircuit,
    QuantumRegister,
)
from qiskit.circuit.classical import expr
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit_ionq import ionq_gates

from braket.circuits.gates import format_complex
from qiskit_braket_provider.providers.braket_annotations import (
    _BRAKET_VERBATIM_ANNOTATION_LINE,
    BraketVerbatimBox,
)
from qiskit_braket_provider.providers.gate_mappings import (
    _BRAKET_VERBATIM_PRAGMA_LINE,
    _CONTROL_MODIFIER_PLACEHOLDER,
    _GPHASE_PLACEHOLDER,
    _OUTPUT_VARIABLES_KEY,
    _PRAGMA_PLACEHOLDER,
    _QISKIT_TO_BRAKET_SHIM,
    _SHIM_CLASSES,
    BraketGPhaseGate,
    BraketUGate,
)

_QUBIT_DECL_RE = re.compile(r"^qubit\[(\d+)\]\s+(\w+);\n?", re.MULTILINE)

_PHYSICAL_QUBIT_RE = re.compile(r"\$(\d+)")
_CONTROL_PLACEHOLDER_RE = re.compile(rf"\b{_CONTROL_MODIFIER_PLACEHOLDER}(\d+)_(\w+)")
_GPHASE_PLACEHOLDER_RE = re.compile(rf"^{_GPHASE_PLACEHOLDER}\((.*)\) ;$")
_PRAGMA_PLACEHOLDER_RE = re.compile(rf"^{_PRAGMA_PLACEHOLDER}(\d+) (.*);$")
_LOOSE_QUBIT_DECL_RE = re.compile(r"^qubit\s+_qubit\d+;\n?", re.MULTILINE)
_LOOSE_QUBIT_RE = re.compile(r"\b_qubit(\d+)\b")
_OUTPUT_DECL_RE = re.compile(r"^output bit\[\d+\] (\w+);$", re.MULTILINE)

_IONQ_GATES = (ionq_gates.GPIGate, ionq_gates.GPI2Gate, ionq_gates.MSGate, ionq_gates.ZZGate)

# Braket's OpenQASM has no u1, u2 or u3; each is U with these (theta, phi, lambda).
_U_GATE_PARAMS: dict[str, Callable[..., tuple]] = {
    "u1": lambda lam: (0.0, 0.0, lam),
    "u2": lambda phi, lam: (pi / 2, phi, lam),
    "u3": lambda theta, phi, lam: (theta, phi, lam),
}


class MarkOutputRegisters(TransformationPass):
    def __init__(self, output_registers: Sequence[str]) -> None:
        """Mark classical registers as OpenQASM ``output`` variables.

        Args:
            output_registers (Sequence[str]): Names of classical registers to mark.

        Raises:
            TypeError: If ``output_registers`` is a single string instead of a sequence.
        """
        super().__init__()
        if isinstance(output_registers, str):
            raise TypeError(
                f"output_registers must be a sequence of register names, not a string. "
                f"Use [{output_registers!r}]."
            )
        self._output_registers = tuple(output_registers)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Add the output register names to the DAG metadata.

        Raises:
            ValueError: If the circuit has no classical register with one of the names.
        """
        if missing := set(self._output_registers) - set(dag.cregs):
            raise ValueError(f"Circuit has no classical register named {sorted(missing)}.")
        metadata = dag.metadata or {}

        dag.metadata = {
            **metadata,
            _OUTPUT_VARIABLES_KEY: {
                **dict.fromkeys(self._output_registers),
                **metadata.get(_OUTPUT_VARIABLES_KEY, {}),
            },
        }
        return dag


class ConsolidateQubits(TransformationPass):
    """Replace multiple quantum registers with one, because Braket supports at most one.

    The new register holds the circuit's qubits in circuit order, so qubit ``i`` of the
    circuit is element ``i`` of the register. Circuits with fewer than two quantum
    registers are unchanged.

    The register is named ``"q"``, or the first of ``"q0"``, ``"q1"``, ... that isn't the
    name of a classical register.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Consolidate the quantum registers into a single register."""
        if len(dag.qregs) < 2:
            return dag
        dag.remove_qregs(*dag.qregs.values())
        name = _free_register_name("q", set(dag.cregs))
        dag.add_qreg(QuantumRegister(name=name, bits=list(dag.qubits)))
        return dag


class ConsolidateClbits(TransformationPass):
    """Expose every plain Clbit under a single ClassicalRegister named ``"b"``.

    "Plain" means any bit not declared ``output`` in the source program.
    Registers named in the circuit's ``"braket_output_variables"`` metadata
    (recorded by :func:`~qiskit_braket_provider.providers.adapter.to_qiskit` for
    OpenQASM ``output`` declarations) are kept as-is.

    The underlying Clbit objects are reused as the new register's members, so
    Measure cargs and single-bit conditions keep pointing at the same bits, which
    are now also members of ``"b"``. ``qasm3.dumps`` then emits ``bit[N] b;`` plus
    ``b[i]`` references automatically. A condition on a register that is squashed
    into ``b`` is rewritten to use that register's bit. A condition may only use a
    register with a single bit; one on a register with more than one bit raises
    ``ValueError``.

    If ``"b"`` collides with an output variable or quantum register name, the
    fallback is ``"b0"``, ``"b1"``, ... — whichever is first not shadowed.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Consolidate plain classical bits into a single register.

        Raises:
            ValueError: If a condition uses more than one bit.
        """
        if not dag.clbits:
            return dag
        output_names = set((dag.metadata or {}).get(_OUTPUT_VARIABLES_KEY, {}))
        squashed = {creg for creg in dag.cregs.values() if creg.name not in output_names}
        for node in dag.op_nodes():
            if getattr(node.op, "blocks", None):
                dag.substitute_node(node, _condition_on_bits(node.op, squashed))
        # Keep output-variable registers; drop the rest but keep their Clbits.
        kept_bits = set()
        for creg in list(dag.cregs.values()):
            if creg.name in output_names:
                kept_bits.update(creg)
            else:
                dag.remove_cregs(creg)
        plain = [bit for bit in dag.clbits if bit not in kept_bits]
        if plain:
            taken = output_names | set(dag.qregs)
            dag.add_creg(ClassicalRegister(name=_free_register_name("b", taken), bits=plain))
        return dag


def _condition_on_bits(op: Instruction, squashed: set[ClassicalRegister]) -> Instruction:
    """Return a copy of a ``.blocks``-carrying op with conditions on ``squashed`` registers on bits.

    In ``op`` and in every block nested in it, an ``IfElseOp`` condition ``(register, value)``
    or ``register == value`` on a one-bit squashed register becomes a condition on ``register[0]``.

    Raises:
        ValueError: If a condition uses more than one bit.
    """
    blocks = []
    for block in op.blocks:
        new_block = block.copy_empty_like()
        for instruction in block.data:
            if getattr(instruction.operation, "blocks", None):
                operation = _condition_on_bits(instruction.operation, squashed)
                new_block.append(instruction.replace(operation=operation))
            else:
                new_block.append(instruction)
        blocks.append(new_block)
    new_op = op.replace_blocks(blocks)
    condition = new_op.condition if isinstance(new_op, IfElseOp) else None
    if isinstance(condition, expr.Binary) and condition.op is expr.Binary.Op.EQUAL:
        for var, value in ((condition.left, condition.right), (condition.right, condition.left)):
            if isinstance(var, expr.Var) and isinstance(value, expr.Value):
                condition = (var.var, value.value) if var.var in squashed else condition
    if isinstance(condition, expr.Expr):
        for var in expr.iter_vars(condition):
            if var.var in squashed:
                raise ValueError(
                    f"The condition on register '{var.var.name}' can't be written for Braket. "
                    "A condition may only use a register with a single bit; "
                    "condition on a single bit instead."
                )
    elif isinstance(condition, tuple):
        register, value = condition
        if isinstance(register, ClassicalRegister) and register in squashed:
            if len(register) != 1:
                raise ValueError(
                    f"The condition on register '{register.name}' can't be written for Braket. "
                    "A condition may only use a register with a single bit; "
                    "condition on a single bit instead."
                )
            new_op.condition = (register[0], value)
    return new_op


def _free_register_name(prefix: str, taken: set) -> str:
    """Return ``prefix``, or the first ``"<prefix><i>"`` not in ``taken``."""
    if prefix not in taken:
        return prefix
    i = 0
    while f"{prefix}{i}" in taken:
        i += 1
    return f"{prefix}{i}"


class WrapInVerbatimBox(TransformationPass):
    """Wrap operations in a ``BoxOp`` labeled ``"verbatim"``.

    Args:
        include_measurement: If ``True``, trailing measurements go inside the box
            with everything else. If ``False`` (default), the run of measurements at
            the end of the circuit is placed outside; earlier measurements always
            stay inside so circuit order is preserved.
    """

    def __init__(self, include_measurement: bool = False):
        super().__init__()
        self._include_measurement = include_measurement

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Wrap operations in a verbatim ``BoxOp``."""
        circuit = dag_to_circuit(dag)
        split = len(circuit.data)
        if not self._include_measurement:
            while split > 0 and isinstance(circuit.data[split - 1].operation, Measure):
                split -= 1

        # Keep the bits as well as the registers: register-less circuits have no registers.
        inner = QuantumCircuit(circuit.qubits, circuit.clbits, *circuit.qregs, *circuit.cregs)
        for instr in circuit.data[:split]:
            inner.append(instr.operation, instr.qubits, instr.clbits)

        result = QuantumCircuit(
            circuit.qubits,
            circuit.clbits,
            *circuit.qregs,
            *circuit.cregs,
            global_phase=circuit.global_phase,
        )
        result.append(BraketVerbatimBox(inner), result.qubits, result.clbits)
        for instr in circuit.data[split:]:
            result.append(instr.operation, instr.qubits, instr.clbits)

        result.metadata = dag.metadata
        return circuit_to_dag(result)


class RenameGates(TransformationPass):
    """Substitute Qiskit gates with Braket-named shim subclasses.

    ``qasm3.dumps`` reads ``Gate.name`` for serialization, so replacing e.g.
    ``CXGate`` with its shim (same semantics, ``name = "cnot"``) makes the
    serializer emit the Braket-native gate name. Recurses into
    ``.blocks``-carrying ops so nested gates are renamed too.

    qiskit-ionq gates become opaque gates with their angles in radians, as Braket
    expects. The output is only meant for Braket OpenQASM serialization.

    Args:
        rename: If ``False``, gates keep their Qiskit names, and a global phase gate
            is still written as ``gphase``. Default: ``True``.
    """

    def __init__(self, rename: bool = True):
        super().__init__()
        self._rename = rename

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Substitute renameable Qiskit gates with their shims and convert IonQ angles."""
        for node in dag.op_nodes():
            if (braket_op := _braket_op(node.op, self._rename)) is not None:
                dag.substitute_node(node, braket_op)
            elif getattr(node.op, "blocks", None):
                dag.substitute_node(node, _rename_gates_in_block_op(node.op, self._rename))
        return dag


def _braket_op(op: Instruction, rename: bool = True) -> Instruction | None:
    """Return ``op`` as Braket's OpenQASM expects it, or ``None`` if it needs no change.

    qiskit-ionq gates take angles in turns, while Braket's IonQ gates take radians. With
    ``rename``, u1, u2 and u3 become Braket's ``U``, as ``to_braket`` converts them, and
    other gates take their Braket names. A global phase gate is written as ``gphase``
    either way, since ``gphase`` is OpenQASM 3's own name for it.
    """
    if isinstance(op, _IONQ_GATES):
        params = [2 * pi * param for param in op.params]
        return Gate(op.name, op.num_qubits, params, label=op.label)
    shim_cls = _shim_class_for(op)
    if not rename:
        return _construct_shim(op, shim_cls) if shim_cls is BraketGPhaseGate else None
    if op.name in _U_GATE_PARAMS:
        return BraketUGate(*_U_GATE_PARAMS[op.name](*op.params), label=op.label)
    return _construct_shim(op, shim_cls) if shim_cls is not None else None


def _shim_class_for(op: Instruction) -> type | None:
    """Return the shim class for ``op``, or ``None`` if no shim applies.

    Walks ``type(op).__mro__`` so ops that are Qiskit-generated singleton
    subclasses (e.g. ``_SingletonCXGate`` for ``CXGate``) match their mapped
    parent. Returns ``None`` if ``op`` is already a shim instance, or if it has
    an open control, since the shims only write closed controls.
    """
    if isinstance(op, ControlledGate) and op.ctrl_state != 2**op.num_ctrl_qubits - 1:
        return None
    for cls in type(op).__mro__:
        if cls in _SHIM_CLASSES:
            return None
        if cls in _QISKIT_TO_BRAKET_SHIM:
            return _QISKIT_TO_BRAKET_SHIM[cls]
    return None


def _construct_shim(op: Instruction, shim_cls: type) -> Instruction:
    """Construct a shim instance mirroring ``op``'s parameters and label.

    Passing ``label`` at construction time (rather than mutating afterwards)
    yields a fresh, non-singleton instance from Qiskit's singleton machinery.
    """
    if op.label is not None:
        return shim_cls(*op.params, label=op.label)
    return shim_cls(*op.params)


def _rename_gates_in_circuit(circuit: QuantumCircuit, rename: bool = True) -> QuantumCircuit:
    """Return a new circuit with each renameable Qiskit gate replaced by its shim.

    Recurses into ``.blocks``-carrying ops (``IfElseOp`` / ``BoxOp`` / ...)
    at arbitrary nesting depth, so gates buried inside nested control-flow
    blocks are also renamed. Returns a fresh ``QuantumCircuit`` instead of
    mutating in place to avoid Qiskit's shared-block invariants.
    """
    new_circuit = circuit.copy_empty_like()
    for inst in circuit.data:
        op = inst.operation
        if (braket_op := _braket_op(op, rename)) is not None:
            new_circuit.append(braket_op, inst.qubits, inst.clbits)
        elif getattr(op, "blocks", None):
            # By default, the `append` method will copy `for` loops that have a loop variable.
            # The copy turns the renamed gates back into standard Qiskit gates. `copy=False`
            # prevents it.
            new_circuit.append(
                _rename_gates_in_block_op(op, rename), inst.qubits, inst.clbits, copy=False
            )
        else:
            new_circuit.append(op, inst.qubits, inst.clbits)
    return new_circuit


def _rename_gates_in_block_op(op: Instruction, rename: bool = True) -> Instruction:
    """Return a copy of a ``.blocks``-carrying op with each block's gates renamed."""
    return op.replace_blocks([_rename_gates_in_circuit(block, rename) for block in op.blocks])


def _remap_qubits(
    oq3_source: str,
    qubit_labels: Sequence[int] | None,
    physical_qubits: Sequence[int] | None = None,
) -> str:
    """Replace qubit references with physical qubit notation.

    Handles three cases produced by ``qasm3.dumps()``:

    1. **Layout-aware output** (``$N`` notation, no ``qubit[N] q;`` declaration):
       when the circuit's ``layout`` property is set, Qiskit emits physical
       qubit references directly. Remap ``$N`` → ``$qubit_labels[N]``.

    2. **Virtual register output** (``qubit[N] q; ... q[i]``): when no layout
       is attached, Qiskit falls back to virtual register syntax. Remove the
       ``qubit[N] q;`` declaration and remap ``q[i]`` → ``$qubit_labels[i]``.
       This path primarily serves Qiskit circuits submitted with
       ``verbatim=True``, where physical ``$N`` output is required but no
       Qiskit ``.layout`` has been attached to the circuit.

    3. **Physical qubit output** (``qubit _qubitN;`` per qubit): ``to_qiskit`` output
       for a program on physical qubits, which has no quantum register. When
       ``physical_qubits`` gives the physical label of each qubit, remove the
       declarations and write ``_qubitN`` as ``$physical_qubits[N]``.
       ``qubit_labels`` is not applied, because these are already device qubits.

    Raises:
        ValueError: If the source contains more than one ``qubit[N] ...;``
            declaration. Braket supports at most one quantum register.
        ValueError: If ``len(qubit_labels)`` does not match the ``N`` declared
            in the ``qubit[N] q;`` register (virtual-register case), or if a
            physical qubit reference ``$N`` in the source is out of range for
            ``qubit_labels`` (layout-aware case).
    """
    declarations = _QUBIT_DECL_RE.findall(oq3_source)
    if len(declarations) > 1:
        raise ValueError(
            f"Braket does not support multiple quantum registers; "
            f"got {len(declarations)}: {[name for _, name in declarations]}."
        )

    if physical_qubits is not None and _LOOSE_QUBIT_DECL_RE.search(oq3_source):
        oq3_source = _LOOSE_QUBIT_DECL_RE.sub("", oq3_source)
        return _LOOSE_QUBIT_RE.sub(lambda m: f"${physical_qubits[int(m.group(1))]}", oq3_source)

    if not qubit_labels:
        return oq3_source

    match = _QUBIT_DECL_RE.search(oq3_source)
    if match:
        num_qubits = int(match.group(1))
        reg_name = match.group(2)
        if len(qubit_labels) != num_qubits:
            raise ValueError(
                f"qubit_labels length ({len(qubit_labels)}) does not match "
                f"the circuit's qubit count ({num_qubits})."
            )
        oq3_source = _QUBIT_DECL_RE.sub("", oq3_source, count=1)
        for i, label in enumerate(qubit_labels):
            oq3_source = oq3_source.replace(f"{reg_name}[{i}]", f"${label}")
        return oq3_source

    referenced = [int(m) for m in _PHYSICAL_QUBIT_RE.findall(oq3_source)]
    if referenced and max(referenced) >= len(qubit_labels):
        raise ValueError(
            f"qubit_labels length ({len(qubit_labels)}) is too short for "
            f"physical qubit reference ${max(referenced)} in the source."
        )
    # Rewrite each virtual physical-qubit reference $i to $qubit_labels[i]
    # (the caller-provided physical qubit for that position).
    return _PHYSICAL_QUBIT_RE.sub(lambda m: f"${qubit_labels[int(m.group(1))]}", oq3_source)


def _replace_pragma_ops(
    circuit: QuantumCircuit, names: Collection[str]
) -> tuple[QuantumCircuit, list[str]]:
    """Replace each ``unitary`` or ``kraus`` named in ``names`` with a placeholder gate.

    Returns the new circuit and, by placeholder index, the pragma each one stands for.

    Raises:
        ValueError: If a ``unitary`` or ``kraus`` is inside a control-flow block, because
            Braket only allows pragmas at the top level.
    """
    ops = circuit.count_ops()
    # Scanning the instructions is slow, so only do it when there are blocks to check.
    if not CONTROL_FLOW_OP_NAMES.isdisjoint(ops):
        _reject_pragma_ops_in_blocks(circuit)
    if ops.keys().isdisjoint(names):
        return circuit, []
    replaced = circuit.copy_empty_like()
    pragmas: list[str] = []
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name in names:
            placeholder = Gate(f"{_PRAGMA_PLACEHOLDER}{len(pragmas)}", operation.num_qubits, [])
            replaced.append(placeholder, instruction.qubits)
            pragmas.append(_pragma(operation))
        else:
            replaced.append(instruction)
    return replaced, pragmas


def _reject_pragma_ops_in_blocks(circuit: QuantumCircuit) -> None:
    """Raise if a control-flow block in ``circuit`` has a ``unitary`` or ``kraus``."""
    for instruction in circuit.data:
        for block in getattr(instruction.operation, "blocks", ()):
            if nested := {"unitary", "kraus"} & set(block.count_ops()):
                raise ValueError(
                    f"{sorted(nested)} can't be inside control flow, because Braket writes "
                    "them as pragmas, which are only allowed at the top level."
                )
            _reject_pragma_ops_in_blocks(block)


def _pragma(operation: Instruction) -> str:
    """Return Braket's pragma for a ``unitary`` or ``kraus`` operation, without its qubits."""
    matrices = ", ".join(
        np.array2string(
            np.asarray(matrix, dtype=complex),
            separator=", ",
            formatter={"all": format_complex},
            threshold=float("inf"),
        ).replace("\n", "")
        for matrix in operation.params
    )
    if operation.name == "unitary":
        return f"#pragma braket unitary({matrices})"
    return f"#pragma braket noise kraus({matrices})"


def _normalize_formatting(
    oq3_source: str, output_names: Iterable[str] = (), pragmas: Sequence[str] = ()
) -> str:
    """Normalize OQ3 formatting to match Braket service conventions.

    - Strips leading indentation from all lines
    - Replaces ``float[64]`` with ``float``
    - Rewrites the Braket-verbatim annotation prefix emitted by ``qasm3.dumps``
      to Braket's canonical ``#pragma braket verbatim`` directive.
    - Restores ``output`` keyword on registers listed in ``output_names``
    - Rewrites the controlled-gate placeholders written for Braket's ``ctrl``
      modifier, such as ``_braket_ctrl1_h``, as ``ctrl @ h``
    - Rewrites the ``gphase`` placeholder, ``_braket_gphase(θ) ;``, as ``gphase(θ);``
    - Rewrites each pragma placeholder, ``_braket_pragma<i>``, as ``pragmas[i]``
    - Removes empty lines

    Raises:
        ValueError: If a register in ``output_names`` clashes with a gate or keyword
            name. See :func:`_check_output_declarations`.
    """
    output_set = set(output_names)
    lines: list[str] = []
    for raw_line in oq3_source.split("\n"):
        line = raw_line.lstrip().replace("float[64]", "float")
        line = _CONTROL_PLACEHOLDER_RE.sub(_control_modifier, line)
        line = _GPHASE_PLACEHOLDER_RE.sub(r"gphase(\1);", line)
        line = _PRAGMA_PLACEHOLDER_RE.sub(lambda match: _pragma_line(match, pragmas), line)
        if _BRAKET_VERBATIM_ANNOTATION_LINE.match(line):
            lines.append(_BRAKET_VERBATIM_PRAGMA_LINE)
            continue
        lines.append(_restore_output_declaration(line, output_set))
    source = "\n".join(line for line in lines if line != "")
    _check_output_declarations(source, output_set)
    return source


def _check_output_declarations(source: str, output_names: set[str]) -> None:
    """Raise if a register in ``output_names`` lost its ``output`` declaration.

    ``qasm3.dumps`` renames a register whose name clashes with a gate or keyword,
    for example ``z`` to ``z_0``, so the ``output`` keyword is never restored.

    Raises:
        ValueError: If a register in ``output_names`` has no output declaration in
            ``source``.
    """
    if renamed := sorted(output_names - set(_OUTPUT_DECL_RE.findall(source))):
        raise ValueError(
            f"Output registers {renamed} clash with an OpenQASM gate or keyword name. "
            "Rename the registers."
        )


def _control_modifier(placeholder: re.Match) -> str:
    """Rewrite a controlled-gate placeholder as Braket's ``ctrl`` modifier on its base gate."""
    num_controls, base_name = placeholder.groups()
    modifier = "ctrl" if num_controls == "1" else f"ctrl({num_controls})"
    return f"{modifier} @ {base_name}"


def _pragma_line(placeholder: re.Match, pragmas: Sequence[str]) -> str:
    """Rewrite a pragma placeholder as its pragma on the same qubits."""
    index, qubits = placeholder.groups()
    # Braket orders a matrix's qubits big-endian, Qiskit little-endian.
    return f"{pragmas[int(index)]} {', '.join(reversed(qubits.split(', ')))}"


def _restore_output_declaration(line: str, output_names: set[str]) -> str:
    """Re-add the ``output`` keyword to bit declarations whose name is in ``output_names``."""
    if not line.startswith("bit["):
        return line
    name = line.removesuffix(";").rpartition(" ")[2]
    return f"output {line}" if name in output_names else line
