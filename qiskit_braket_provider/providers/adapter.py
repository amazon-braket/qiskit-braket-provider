"""Util function for provider.

This module provides utilities for converting between Braket and Qiskit quantum circuits,
including support for Braket verbatim pragmas. Verbatim boxes in OpenQASM 3 programs are
converted to Qiskit BoxOp operations, which treat blocks of gates atomically to preserve
sequences that should not be optimized.
"""

import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any, TypeAlias, TypeVar, overload

import numpy as np
import qiskit.circuit.library as qiskit_gates
import qiskit.quantum_info as qiskit_qi
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit import (
    CONTROL_FLOW_OP_NAMES,
    BoxOp,
    CircuitInstruction,
    ControlFlowOp,
    ControlledGate,
    Gate,
    Parameter,
    ParameterExpression,
    ParameterVectorElement,
)
from qiskit.circuit import Instruction as QiskitInstruction
from qiskit.quantum_info import Pauli, SparsePauliOp
from qiskit.transpiler import PassManager, Target
from qiskit.transpiler.passes import RemoveBarriers
from qiskit_ionq import add_equivalences

from braket import experimental_capabilities as braket_expcaps
from braket.aws import AwsDevice, AwsDeviceType  # ruff:ignore[unused-import]
from braket.circuits import Circuit, Instruction, compiler_directives, measure
from braket.circuits import Observable as BraketObservable
from braket.circuits import gates as braket_gates
from braket.circuits import noises as braket_noises
from braket.circuits import observables as braket_observables
from braket.default_simulator.openqasm.interpreter import Interpreter
from braket.devices import Device
from braket.ir.openqasm import Program
from braket.parametric import FreeParameter, FreeParameterExpression, Parameterizable
from qiskit_braket_provider.providers.braket_annotations import (
    _BRAKET_ANNOTATION_HANDLERS,
    BraketVerbatimBox,
)
from qiskit_braket_provider.providers.compilation import (
    _CompilationContext,  # ruff:ignore[unused-import]
    _compile,
    _default_target,  # ruff:ignore[unused-import]
)
from qiskit_braket_provider.providers.gate_mappings import (
    _ADDITIONAL_U_GATES,
    _BRAKET_SUPPORTED_NOISES,  # ruff:ignore[unused-import]
    _BRAKET_VERBATIM_BOX_NAME,
    _CONTROLLED_GATES_BY_QUBIT_COUNT,  # ruff:ignore[unused-import]
    _EPS,
    _NON_GATE_TARGET_OPS,
    _PAULI_MAP,
    _PRAGMA_PLACEHOLDER,
    _QISKIT_CONTROL_FLOW_OPS,
    _QISKIT_CONTROLLED_GATE_NAMES_TO_BRAKET_GATES,
    _QISKIT_GATE_NAME_TO_BRAKET_GATE,
    _QISKIT_GLOBAL_PHASE,
    _QISKIT_TO_OQ3_NAMES,
    BraketGPhaseGate,
    _reverse_endianness,
)
from qiskit_braket_provider.providers.passes import (
    ConsolidateClbits,
    ConsolidateQubits,
    MarkOutputRegisters,
    RenameGates,
    WrapInVerbatimBox,
)
from qiskit_braket_provider.providers.passes.braket_formatting_passes import (
    _normalize_formatting,
    _remap_qubits,
    _replace_pragma_ops,
)
from qiskit_braket_provider.providers.qasm_context import (
    _create_qiskit_gate,
    _QiskitProgramContext,
)
from qiskit_braket_provider.providers.target import (
    _get_controlled_gateset,  # ruff:ignore[unused-import]
    _SubstitutedTarget,
    aws_device_to_target,  # ruff:ignore[unused-import]
    gateset_from_properties,  # ruff:ignore[unused-import]
    local_simulator_to_target,  # ruff:ignore[unused-import]
    native_angle_restrictions,  # ruff:ignore[unused-import]
    native_gate_connectivity,  # ruff:ignore[unused-import]
    native_gate_set,  # ruff:ignore[unused-import]
)

add_equivalences()

_Translatable: TypeAlias = QuantumCircuit | Circuit | Program | str
_T = TypeVar("_T")


def _get_circuits(
    circuits: _Translatable | Iterable[_Translatable] | None,
    circuit: _Translatable | Iterable[_Translatable] | None,
    add_measurements: bool,
) -> tuple[list[QuantumCircuit], bool]:
    """Normalize circuit inputs to a list of QuantumCircuits.

    Handles deprecated `circuit` kwarg, single vs list detection,
    and conversion of Circuit/Program/str to QuantumCircuit.
    """
    if circuit is not None and circuits is not None:
        raise ValueError("Cannot specify both circuits and circuit")
    if circuit is None and circuits is None:
        raise ValueError("Must specify circuits to transpile")
    if circuit is not None:
        warnings.warn(
            "circuit is deprecated; use circuits instead.", DeprecationWarning, stacklevel=1
        )
        circuits = circuit
    single_instance = isinstance(circuits, _Translatable) or not isinstance(circuits, Iterable)
    if single_instance:
        circuits = [circuits]
    return [
        to_qiskit(c, add_measurements=add_measurements)
        if isinstance(c, (Circuit, Program, str))
        else c
        for c in circuits
    ], single_instance


def _check_positional(pos: _T, kw: _T, name: str) -> _T:
    """Deprecation shim for legacy positional arguments."""
    if pos is None:
        return kw
    if kw is not None:
        raise TypeError(f"Multiple values for {name}: {pos, kw}")
    warnings.warn(
        f"Passing {name} as a positional argument is deprecated.",
        DeprecationWarning,
        stacklevel=3,
    )
    return pos


def _has_nontrivial_layout(circuit: QuantumCircuit) -> bool:
    """Return True if the transpiler assigned a non-identity qubit permutation."""
    if circuit.layout is None:
        return False
    layout = circuit.layout.initial_index_layout(filter_ancillas=False)
    return layout is not None and layout != list(range(len(layout)))


def _physical_qubits(circuit: QuantumCircuit) -> list[int] | None:
    """Return the physical qubit labels of a ``to_qiskit`` circuit on physical qubits.

    Returns ``None`` for other circuits, including ones a transpiler has laid out
    onto a quantum register.
    """
    if circuit.qregs:
        return None
    return (circuit.metadata or {}).get("braket_physical_qubits")


def _has_control_flow(circuit: QuantumCircuit) -> bool:
    """Return True if ``circuit`` contains any top-level control-flow op.

    Does not descend into ``BoxOp`` bodies — verbatim regions are the caller's.
    """
    return any(instr.operation.name in _QISKIT_CONTROL_FLOW_OPS for instr in circuit.data)


def _contains_control_flow(circuit: QuantumCircuit) -> bool:
    """Return whether ``circuit`` has control flow, including inside verbatim boxes."""
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, BoxOp):
            if _contains_control_flow(operation.body):
                return True
        elif isinstance(operation, ControlFlowOp):
            return True
    return False


def _is_iqm_target(target: Target | None) -> bool:
    """Return True if ``target`` was built from an IQM device.

    Braket device ARNs have the form ``arn:aws:braket:<region>::device/qpu/<provider>/<name>``.
    """
    arn = getattr(target, "device_arn", None)
    if not isinstance(arn, str):
        return False
    parts = arn.split("/")
    return len(parts) == 4 and parts[1] == "qpu" and parts[2].lower() == "iqm"


def _gate_names(circuit: QuantumCircuit) -> set[str]:
    """Return the names of all gates in ``circuit``, including those in nested blocks."""
    names: set[str] = set()
    for instr in circuit.data:
        op = instr.operation
        if isinstance(op, Gate):
            names.add(op.name)
        for block in getattr(op, "blocks", ()):
            names |= _gate_names(block)
    return names


@overload
def to_braket(
    circuits: _Translatable = ...,
    *args,
    **kwargs,
) -> Circuit: ...


@overload
def to_braket(
    circuits: Iterable[_Translatable],
    *args,
    **kwargs,
) -> list[Circuit]: ...


def to_braket(
    circuits: _Translatable | Iterable[_Translatable] = None,
    *args,
    qubit_labels: Sequence[int] | None = None,
    target: Target | None = None,
    verbatim: bool | None = None,
    basis_gates: Collection[str] | None = None,
    coupling_map: list[list[int]] | None = None,
    angle_restrictions: Mapping[str, Mapping[int, set[float] | tuple[float, float]]] | None = None,
    optimization_level: int = 0,
    callback: Callable | None = None,
    num_processes: int | None = None,
    pass_manager: PassManager | None = None,
    braket_device: Device | None = None,
    add_measurements: bool = True,
    circuit: _Translatable | Iterable[_Translatable] | None = None,
    connectivity: list[list[int]] | None = None,
    verbatim_box_name: str = _BRAKET_VERBATIM_BOX_NAME,
    layout_method: str | None = None,
    routing_method: str | None = None,
    seed_transpiler: int | None = None,
) -> Circuit | list[Circuit]:
    """Converts a single or list of Qiskit QuantumCircuits to a single or list of Braket Circuits.

    The recommended way to use this method is to minimally pass in qubit labels and a target
    (instead of basis gates and coupling map). This ensures that the translated circuit is actually
    supported by the device (and doesn't, for example, include unsupported parameters for gates).
    The latter guarantees that the output Braket circuit uses the qubit labels of the Braket device,
    which are not necessarily contiguous.

    Args:
        circuits (QuantumCircuit | Circuit | Program | str | Iterable): Qiskit or Braket
            circuit(s) or OpenQASM 3 program(s) to transpile and translate to Braket.
        qubit_labels (Sequence[int] | None): A list of (not necessarily contiguous) indices of
            qubits in the underlying Amazon Braket device. If not supplied, then the indices are
            assumed to be contiguous. Default: ``None``.
        target (Target | None): A backend transpiler target. Can only be provided
            if basis_gates is ``None``. Default: ``None``.
        verbatim (bool): Whether to translate the circuit without any modification, in other
            words without transpiling it. Default: ``False``.
        basis_gates (Collection[str] | None): The gateset to transpile to. Can only be provided
            if target is ``None``. If ``None`` and target is ``None``, the transpiler will use
            all gates defined in the Braket SDK. Default: ``None``.
        coupling_map (list[list[int]] | None): If provided, will transpile to a circuit
            with this coupling map (reflects Qiskit physical qubits). Default: ``None``.
        angle_restrictions (Mapping[str, Mapping[int, set[float] | tuple[float, float]]] | None):
            Mapping of gate names to parameter angle constraints used to
            validate numeric parameters. Default: ``None``.
        optimization_level (int): The optimization level to pass to ``qiskit.transpile``.
            From Qiskit:

            * 0: no optimization - basic translation, no optimization, trivial layout
            * 1: light optimization - routing + potential SaberSwap, some gate cancellation
              and 1Q gate folding
            * 2: medium optimization - better routing (noise aware) and commutative cancellation
            * 3: high optimization - gate resynthesis and unitary-breaking passes

            Default: 0.
        callback (Callable | None): A callback function that will be called after each transpiler
            pass execution. Default: ``None``.
        num_processes (int | None): The maximum number of parallel transpilation processes for
            multiple circuits. Default: ``None``.
        pass_manager (PassManager): `PassManager` to transpile the circuit; will raise an error if
            used in conjunction with a target, basis gates, or connectivity. Default: ``None``.
        braket_device (Device): Braket device to transpile to. Can only be provided if `target`
            and ``basis_gates`` are ``None``. Default: ``None``.
        add_measurements (bool): Whether to add measurements when translating Braket circuits.
            Default: True.
        circuit (QuantumCircuit | Circuit | Program | str | Iterable | None): Qiskit or Braket
            circuit(s) or OpenQASM 3 program(s) to transpile and translate to Braket.
            Default: ``None``. DEPRECATED: use first positional argument or ``circuits`` instead.
        connectivity (list[list[int]] | None): If provided, will transpile to a circuit
            with this connectivity. Default: ``None``. DEPRECATED: use ``coupling_map`` instead.
        verbatim_box_name (str): The label name used to identify verbatim BoxOp operations
            in Qiskit circuits. When circuits contain BoxOp operations with this label, they
            will be preserved during transpilation by temporarily replacing them with barriers.
            Default: ``"verbatim"``.
        layout_method (str | None): The layout method to use during transpilation. If ``None``
            and the circuit contains verbatim boxes, defaults to ``'trivial'`` to preserve
            physical qubit mappings. Otherwise uses Qiskit's default. Default: ``None``.
        routing_method (str | None): The routing method to use during transpilation. If ``None``
            and the circuit contains verbatim boxes, defaults to ``'none'`` to disable routing
            and preserve physical qubit structure. Otherwise uses Qiskit's default. Default: ``None``.
        seed_transpiler (int | None): This specifies a seed used for the stochastic parts
            of the transpiler. Default: ``None``.

    Raises:
        ValueError: If more than one of `target`, ``basis_gates``
            or ``coupling_map``/``connectivity``, ``pass_manager``, and ``braket_device``
            are passed together, or if `qubit_labels` is passed with ``braket_device``.

    Returns:
        Circuit | list[Circuit]: Braket circuit or circuits
    """
    qc_circuits, single_instance = _get_circuits(circuits, circuit, add_measurements)
    if any(_contains_control_flow(qc) for qc in qc_circuits if isinstance(qc, QuantumCircuit)):
        raise NotImplementedError(
            "A Braket Circuit cannot represent control flow. "
            "Use compile_to_oq3 to compile circuits with control flow to OpenQASM 3."
        )

    if len(args) > 4:
        raise ValueError(f"Unknown arguments passed: {args[4:]}")
    padded = args + (None,) * max(0, 4 - len(args))
    basis_gates = _check_positional(padded[0], basis_gates, "basis_gates")
    verbatim = _check_positional(padded[1], verbatim, "verbatim")
    connectivity = _check_positional(padded[2], connectivity, "connectivity")
    angle_restrictions = _check_positional(padded[3], angle_restrictions, "angle_restrictions")

    result = _compile(
        qc_circuits,
        qubit_labels=qubit_labels,
        target=target,
        verbatim=verbatim,
        basis_gates=basis_gates,
        coupling_map=coupling_map,
        angle_restrictions=angle_restrictions,
        optimization_level=optimization_level,
        callback=callback,
        num_processes=num_processes,
        pass_manager=pass_manager,
        braket_device=braket_device,
        connectivity=connectivity,
        verbatim_box_name=verbatim_box_name,
        layout_method=layout_method,
        routing_method=routing_method,
        seed_transpiler=seed_transpiler,
    )
    translated = [
        _translate_to_braket(
            circ,
            result.target,
            result.qubit_labels,
            result.verbatim,
            result.basis_gates,
            result.angle_restrictions,
            result.pass_manager,
        )
        for circ in result.circuits
    ]
    if not add_measurements and any(_has_nontrivial_layout(c) for c in result.circuits):
        warnings.warn(
            "Transpilation with optimization_level > 0 and a coupling_map or target "
            "may remap qubits. When add_measurements=False the logical-to-physical "
            "qubit mapping is not reflected by measurement assignments and can be "
            "hard to recover from the output circuit. "
            "Consider using add_measurements=True, optimization_level=0, or "
            "removing the coupling_map (which implicitly assumes a virtual-to-physical "
            "mapping) if qubit correspondence must be preserved.",
            UserWarning,
            stacklevel=2,
        )
    return translated[0] if single_instance else translated


def _translate_to_braket(
    circuit: QuantumCircuit,
    target: Target | None,
    qubit_labels: Sequence[int] | None,
    verbatim: bool,
    basis_gates: Iterable[str] | None,
    angle_restrictions: Mapping[str, Mapping[int, set[float] | tuple[float, float]]] | None,
    pass_manager: PassManager | None,
) -> Circuit:
    # Verify that ParameterVector would not collide with scalar variables after renaming.
    _validate_name_conflicts(circuit.parameters)
    # Handle qiskit to braket conversion
    measured_qubits: dict[int, int] = {}
    braket_circuit = Circuit()
    qubit_labels = qubit_labels or _default_qubit_labels(circuit)
    for circuit_instruction in circuit.data:
        operation = circuit_instruction.operation
        qubits = circuit_instruction.qubits

        match gate_name := operation.name:
            case "measure":
                qubit = qubits[0]  # qubit count = 1 for measure
                qubit_index = qubit_labels[circuit.find_bit(qubit).index]
                if qubit_index in measured_qubits.values():
                    raise ValueError(f"Cannot measure previously measured qubit {qubit_index}")
                clbit = circuit.find_bit(circuit_instruction.clbits[0]).index
                measured_qubits[clbit] = qubit_index
            case "barrier":
                if target and "barrier" in target.operation_names:
                    qubit_indices = [
                        qubit_labels[circuit.find_bit(qubit).index] for qubit in qubits
                    ]
                    braket_circuit.barrier(target=qubit_indices or None)
                else:
                    warnings.warn(
                        "Barrier is not included in the current Target and will be ignored.",
                        stacklevel=2,
                    )
            case "reset":
                raise NotImplementedError(
                    "reset operation not supported by qiskit to braket adapter"
                )
            case "unitary" | "kraus":
                params = _create_free_parameters(operation)
                qubit_indices = [qubit_labels[circuit.find_bit(qubit).index] for qubit in qubits][
                    ::-1
                ]  # reversal for little to big endian notation

                for gate in _QISKIT_GATE_NAME_TO_BRAKET_GATE[gate_name](params):
                    braket_circuit += Instruction(
                        operator=gate,
                        target=qubit_indices,
                    )
            case _:
                if (
                    isinstance(operation, ControlledGate)
                    and operation.ctrl_state != 2**operation.num_ctrl_qubits - 1
                ):
                    raise ValueError("Negative control is not supported")
                # Getting the index from the bit mapping
                qubit_indices = [qubit_labels[circuit.find_bit(qubit).index] for qubit in qubits]
                if intersection := set(measured_qubits.values()).intersection(qubit_indices):
                    raise ValueError(
                        f"Cannot apply operation {gate_name} to measured qubits {intersection}"
                    )
                params = _create_free_parameters(operation)
                # TODO: Use angle_bounds in Target.add_instruction instead of validating here
                _validate_angle_restrictions(gate_name, params, angle_restrictions)
                if gate_name in _QISKIT_CONTROLLED_GATE_NAMES_TO_BRAKET_GATES:
                    for gate in _QISKIT_CONTROLLED_GATE_NAMES_TO_BRAKET_GATES[gate_name](*params):
                        gate_qubit_count = gate.qubit_count
                        braket_circuit += Instruction(
                            operator=gate,
                            target=qubit_indices[-gate_qubit_count:],
                            control=qubit_indices[:-gate_qubit_count],
                        )
                else:
                    for gate in _QISKIT_GATE_NAME_TO_BRAKET_GATE[gate_name](*params):
                        braket_circuit += Instruction(
                            operator=gate,
                            target=qubit_indices,
                        )
    global_phase = circuit.global_phase
    has_nonzero_phase = isinstance(global_phase, ParameterExpression) or abs(global_phase) > _EPS
    if has_nonzero_phase:
        if (target and _QISKIT_GLOBAL_PHASE in target) or (
            basis_gates and _QISKIT_GLOBAL_PHASE in basis_gates
        ):
            if isinstance(global_phase, ParameterExpression):
                global_phase = FreeParameterExpression(rename_parameter(global_phase))
            braket_circuit.gphase(global_phase)
        else:
            warnings.warn(
                f"Device does not support global phase; "
                f"global phase of {global_phase} will not be included in Braket circuit",
                stacklevel=2,
            )

    # QPU targets will have qubits/pairs specified for each instruction;
    # Targets whose values consist solely of {None: None} are either simulator or default targets
    if verbatim or (target and any(v != {None: None} for v in target.values())) or pass_manager:
        braket_circuit = Circuit(braket_circuit.result_types).add_verbatim_box(
            Circuit(braket_circuit.instructions)
        )

    for clbit in sorted(measured_qubits):
        braket_circuit.measure(measured_qubits[clbit])

    return braket_circuit


def _default_qubit_labels(circuit: QuantumCircuit) -> tuple[int, ...]:
    bits = sorted(circuit.find_bit(q).index for q in circuit.qubits)
    return tuple(range(max(bits) + 1)) if bits else ()


def _create_free_parameters(operation: QiskitInstruction) -> list[Any]:
    for i, param in enumerate(params := operation.params):
        match param:
            case Parameter() | ParameterVectorElement():
                params[i] = FreeParameter(rename_parameter(param))
            case ParameterExpression():
                params[i] = FreeParameterExpression(rename_parameter(param))
    return params


def _validate_circuit_angles(
    circuit: QuantumCircuit,
    angle_restrictions: Mapping[str, Mapping[int, set[float] | tuple[float, float]]] | None,
) -> None:
    """Validate the numeric angles of every gate in ``circuit``, including nested blocks."""
    if not angle_restrictions:
        return
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, Gate):
            _validate_angle_restrictions(operation.name, operation.params, angle_restrictions)
        for block in getattr(operation, "blocks", ()):
            _validate_circuit_angles(block, angle_restrictions)


def _validate_angle_restrictions(
    gate_name: str,
    params: Iterable,
    angle_restrictions: Mapping[str, Mapping[int, set[float] | tuple[float, float]]] | None,
) -> None:
    """Validate gate parameter angles against a restriction map.

    Parameters that are ``FreeParameter`` or ``ParameterExpression`` instances
    are ignored. Numeric angles are validated against the entry in
    ``angle_restrictions`` for the ``gate_name``. Each restriction can be a set
    of discrete allowed values or a ``(min, max)`` tuple describing an inclusive
    range.
    """
    if not angle_restrictions or gate_name not in angle_restrictions:
        return
    restrictions = angle_restrictions[gate_name]
    params = list(params)
    for index, restriction in restrictions.items():
        if index >= len(params):
            continue
        param = params[index]
        if isinstance(
            param,
            (
                FreeParameter,
                FreeParameterExpression,
                ParameterExpression,
            ),
        ):
            continue
        angle = float(param)
        if isinstance(restriction, set):
            if not any(abs(angle - allowed) <= _EPS for allowed in restriction):
                raise ValueError(
                    f"Angle {angle} for {gate_name} parameter {index} is not supported"
                )
        else:
            min_angle, max_angle = restriction
            if angle < min_angle - _EPS or angle > max_angle + _EPS:
                raise ValueError(
                    f"Angle {angle} for {gate_name} parameter {index} "
                    f"not in range [{min_angle}, {max_angle}]"
                )


def rename_parameter(parameter: Parameter) -> str:
    """Translates a parameter in a ParameterVector to a Braket-compatible parameter name.

    Args:
        parameter (Parameter): The Qiskit parameter to translate.

    Returns:
        str: The Braket-compatible parameter name.
    """
    return str(parameter).replace("[", "_").replace("]", "")


def _validate_name_conflicts(parameters: Collection[Parameter]) -> None:
    renamed_parameters = {rename_parameter(param) for param in parameters}
    if len(renamed_parameters) != len(parameters):
        raise ValueError(
            "ParameterVector elements are renamed from v[i] to v_i, which resulted "
            "in a conflict with another parameter. Please rename your parameters."
        )


def translate_sparse_pauli_op(op: SparsePauliOp) -> BraketObservable:
    """
    Translate a SparsePauliOp to a Braket observable.

    Args:
        op (SparsePauliOp): Operation to translate.

    Returns:
        BraketObservable: Corresponding Braket observable.
    """
    return (
        braket_observables.Sum([
            _translate_pauli(pauli, np.real(coeff))
            for pauli, coeff in zip(op.paulis, op.coeffs, strict=True)
        ])
        if len(op) > 1
        else _translate_pauli(op.paulis[0], np.real(op.coeffs[0]))
    )


def _translate_pauli(pauli: Pauli, coeff: float = 1.0) -> BraketObservable:
    """
    Translate a single Pauli and a coefficient to a Braket observable.

    Args:
        pauli (Pauli): Pauli observable to translate.
        coeff (float): Coefficient of the Pauli. Default: 1.

    Returns:
        BraketObservable: Corresponding Braket observable.
    """
    factors = [
        _PAULI_MAP[pauli_char](i)
        for i, pauli_char in enumerate(reversed(str(pauli)))
        if pauli_char != "I"
    ]
    if not factors:
        return (
            braket_observables.I(0) * coeff
        )  # Still include trivial term so expectation is correct
    return (braket_observables.TensorProduct(factors) if len(factors) > 1 else factors[0]) * coeff


def to_qiskit(
    circuit: Circuit | Program | str,
    add_measurements: bool = True,
    verbatim_box_name: str = _BRAKET_VERBATIM_BOX_NAME,
    physical_qubit_labels: Sequence[int] | None = None,
) -> QuantumCircuit:
    """Return a Qiskit quantum circuit from a Braket quantum circuit.

    Args:
        circuit (Circuit | Program | str): Braket quantum circuit or OpenQASM 3 program.
        add_measurements (bool): Whether to append measurements in the conversion
        verbatim_box_name (str): Name to use for BoxOp labels when converting verbatim boxes.
            Default: "verbatim"
        physical_qubit_labels (Sequence[int] | None): Device physical qubit labels in
            Qiskit-index order (as ``sorted(topology.nodes)``). When provided, ``$N``
            references in a ``Program`` or ``str`` source resolve to the matching
            Qiskit index; unknown labels raise ``ValueError``. When ``None``, ``$N``
            maps to Qiskit index ``N``. Ignored for ``Circuit`` inputs.
            Default: ``None``.

    Returns:
        QuantumCircuit: Qiskit quantum circuit

    Examples:
        Convert an OpenQASM 3 program with a verbatim box:

        >>> openqasm_program = '''
        ... OPENQASM 3.0;
        ... #pragma braket verbatim
        ... box {
        ...     h $0;
        ...     cnot $0, $1;
        ... }
        ... '''
        >>> qiskit_circuit = to_qiskit(openqasm_program)
        >>> # The verbatim box is represented as a BoxOp in the circuit
        >>> # You can inspect it by iterating through the circuit operations
        >>> for instruction in qiskit_circuit.data:
        ...     if hasattr(instruction.operation, 'label') and instruction.operation.label == 'verbatim':
        ...         print(f"Found verbatim box: {instruction.operation}")

        Use a custom name for verbatim boxes:

        >>> qiskit_circuit = to_qiskit(openqasm_program, verbatim_box_name="my_verbatim")
        >>> # All verbatim boxes will have the label "my_verbatim"
    """
    if isinstance(circuit, Program):
        return (
            Interpreter(_QiskitProgramContext(verbatim_box_name, physical_qubit_labels))
            .run(circuit.source, inputs=circuit.inputs)
            .circuit
        )
    if isinstance(circuit, str):
        return (
            Interpreter(_QiskitProgramContext(verbatim_box_name, physical_qubit_labels))
            .run(circuit)
            .circuit
        )
    if not isinstance(circuit, Circuit):
        raise TypeError(f"Expected a Circuit, got {type(circuit)} instead.")

    num_measurements = sum(
        isinstance(instr.operator, measure.Measure) for instr in circuit.instructions
    )
    qiskit_circuit = QuantumCircuit(circuit.qubit_count, num_measurements)
    verbatim_buffer: QuantumCircuit | None = None
    qubit_map = {int(qubit): index for index, qubit in enumerate(sorted(circuit.qubits))}
    parameter_map: dict[str, Parameter] = {}
    cbit = 0
    for instruction in circuit.instructions:
        operator = instruction.operator
        gate_name = operator.name.lower()
        match operator:
            case compiler_directives.Barrier():
                active = verbatim_buffer if verbatim_buffer is not None else qiskit_circuit
                if instruction.target:
                    active.barrier([active.qubits[qubit_map[i]] for i in instruction.target])
                else:
                    active.barrier()
                continue
            case braket_noises.Noise() | braket_noises.Kraus():
                gate = _create_qiskit_kraus(operator.to_matrix())
            case braket_gates.Unitary():
                gate = _create_qiskit_unitary(operator.to_matrix())
            case braket_expcaps.iqm.classical_control.ExperimentalQuantumOperator():
                gate = _create_qiskit_gate(operator._qasm_name, operator.parameters, parameter_map)
            case compiler_directives.StartVerbatimBox():
                if verbatim_buffer is not None:
                    raise ValueError("Nested verbatim boxes are not supported")
                verbatim_buffer = QuantumCircuit(circuit.qubit_count, num_measurements)
            case compiler_directives.EndVerbatimBox():
                pass
            case _:
                gate = _create_qiskit_gate(
                    gate_name,
                    (operator.parameters if isinstance(operator, Parameterizable) else []),
                    parameter_map,
                )
        if (power := instruction.power) != 1:
            gate = gate**power
        if control_qubits := instruction.control:
            ctrl_state = instruction.control_state.as_string[::-1]
            gate = gate.control(len(control_qubits), ctrl_state=ctrl_state)

        target = [qiskit_circuit.qubits[qubit_map[i]] for i in control_qubits]
        target += [qiskit_circuit.qubits[qubit_map[i]] for i in instruction.target]

        match operator, verbatim_buffer is None:
            case measure.Measure(), _:
                qiskit_circuit.append(gate, target, [cbit])
                cbit += 1
            case compiler_directives.StartVerbatimBox(), _:
                continue
            case compiler_directives.EndVerbatimBox(), _:
                qiskit_circuit = qiskit_circuit.compose(BraketVerbatimBox(verbatim_buffer))
                verbatim_buffer = None
            case _, False:
                verbatim_buffer.append(gate, target)
            case _, True:
                qiskit_circuit.append(gate, target)
    if num_measurements == 0 and add_measurements:
        qiskit_circuit.measure_all()
    return qiskit_circuit


def _create_qiskit_unitary(matrix: np.ndarray) -> qiskit_gates.UnitaryGate:
    return qiskit_gates.UnitaryGate(_reverse_endianness(matrix))


def _create_qiskit_kraus(gate_params: list[np.ndarray]) -> QiskitInstruction:
    """create qiskit.quantum_info.Kraus from Braket Kraus operators and reorder axes"""
    for i, param in enumerate(gate_params):
        assert param.shape[0] == param.shape[1], "Kraus operators must be square matrices."
        gate_params[i] = _reverse_endianness(param)
    return qiskit_qi.Kraus(gate_params)


def convert_qiskit_to_braket_circuit(circuit: QuantumCircuit) -> Circuit:
    """Return a Braket quantum circuit from a Qiskit quantum circuit.

    Args:
        circuit (QuantumCircuit): Qiskit Quantum Circuit

    Returns:
        Circuit: Braket circuit
    """
    warnings.warn(
        "convert_qiskit_to_braket_circuit() is deprecated and "
        "will be removed in a future release. "
        "Use to_braket() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return to_braket(circuit)


def convert_qiskit_to_braket_circuits(
    circuits: list[QuantumCircuit],
) -> Iterable[Circuit]:
    """Converts all Qiskit circuits to Braket circuits.

    Args:
        circuits (List(QuantumCircuit)): Qiskit quantum circuit

    Returns:
        Iterable[Circuit]: Braket circuit
    """
    warnings.warn(
        "convert_qiskit_to_braket_circuits() is deprecated and "
        "will be removed in a future release. "
        "Use to_braket() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    for circuit in circuits:
        yield to_braket(circuit)


def to_oq3(
    circuit: QuantumCircuit,
    *,
    basis_gates: Collection[str] | None = None,
    qubit_labels: Sequence[int] | None = None,
    should_wrap_verbatim: bool = False,
    include_measurement_in_verbatim: bool = False,
    output_registers: Sequence[str] = (),
    rename_gates: bool = True,
) -> str:
    """Convert a compiled Qiskit QuantumCircuit to a Braket-compatible OpenQASM 3 string.

    This function applies OQ3-preparation passes (quantum register and classical bit
    consolidation, optional verbatim wrapping) and serializes the circuit to OpenQASM 3 with
    Braket-compatible gate names and qubit addressing.

    Args:
        circuit: A compiled Qiskit QuantumCircuit ready for serialization. Its gates
            must be standard Qiskit gates: do not run ``RenameGates`` on it first,
            since ``to_oq3`` runs it and the renamed gates fail the basis check.
            Circuits already renamed to Braket names are not supported.
        basis_gates: Gate names to treat as basis gates during serialization.
            These must be **Qiskit** gate names, such as ``"r"`` and ``"rzz"``; with
            ``rename_gates``, the function renames them to Braket names (``prx``,
            ``zz``) itself. Braket names such as ``"prx"`` are not recognized, so a
            circuit of standard Qiskit gates raises ``ValueError`` against them. If
            ``None``, defaults to the full set of Braket-supported gates.
        qubit_labels: Physical qubit indices for the target device. If provided,
            virtual qubits are remapped to physical qubit notation (``$0``, ``$1``, etc.).
            Ignored, with a warning, for ``to_qiskit`` output of a program on physical
            qubits, which keeps its physical qubits.
        should_wrap_verbatim: Whether to wrap the circuit in a verbatim box.
        include_measurement_in_verbatim: Whether trailing measurements go inside the
            verbatim box rather than after it. Only used when ``should_wrap_verbatim``
            is ``True``. Default: ``False``.
        output_registers: Names of classical registers to declare as OpenQASM
            output variables. Default: ``()``.
        rename_gates: Whether to write gates by their Braket names, such as ``cnot``
            for ``cx``, with u1, u2 and u3 written as ``U`` and allowed when ``u`` is a
            basis gate. Set it to ``False`` for a device whose supported operations use
            Qiskit's gate names, such as ``cx``; gates then keep their Qiskit names,
            ``basis_gates`` is required, and u1, u2 and u3 are only allowed when they
            are in ``basis_gates``. A global phase is written as ``gphase`` either
            way. Default: ``True``.

    Returns:
        An OpenQASM 3 string compatible with Amazon Braket.

    Raises:
        ValueError: If the circuit contains gates outside ``basis_gates``,
            including gates already renamed to Braket names. Such gates would
            otherwise be serialized as ``gate`` definitions that Braket cannot
            run; transpile the circuit to the basis gates first.
            Also raised if the circuit has no classical register named in
            ``output_registers``, or if an output register's name clashes with an
            OpenQASM gate or keyword, such as ``z``. Also raised if ``rename_gates``
            is ``False`` and ``basis_gates`` is ``None``.
        TypeError: If ``output_registers`` is a single string instead of a sequence.
    """
    if not rename_gates and basis_gates is None:
        raise ValueError(
            "basis_gates is required when rename_gates is False. Pass the device's "
            "supported gates by their Qiskit names, such as ['h', 'cx']."
        )
    physical_qubits = _physical_qubits(circuit)
    if qubit_labels is not None and physical_qubits is not None:
        warnings.warn(
            "qubit_labels is ignored for circuits on physical qubits, which keep their "
            "physical qubits in the output.",
            UserWarning,
            stacklevel=2,
        )

    # A global phase is either the circuit's or a GlobalPhaseGate; treat both the same.
    writes_global_phase = basis_gates is not None and _QISKIT_GLOBAL_PHASE in basis_gates
    circuit = _fold_global_phase_gates(circuit, recurse=not writes_global_phase)
    if not writes_global_phase and _has_global_phase(circuit):
        warnings.warn(
            "The basis gates don't include global_phase, so the circuit's global phase "
            "will not be included in the OpenQASM program.",
            UserWarning,
            stacklevel=2,
        )

    if basis_gates is None:
        basis_gates = _QISKIT_TO_OQ3_NAMES.keys() - {_QISKIT_GLOBAL_PHASE}

    # Kraus isn't a gate, so callers don't list it in basis_gates; to_braket converts it regardless.
    pragma_ops = {"kraus", "unitary"} if "unitary" in basis_gates else {"kraus"}
    circuit, pragmas = _replace_pragma_ops(circuit, pragma_ops)

    # Check before RenameGates, while every gate still has its Qiskit name. u1, u2 and u3
    # are allowed when u is, because RenameGates writes all four as U.
    placeholders = [f"{_PRAGMA_PLACEHOLDER}{i}" for i in range(len(pragmas))]
    u_aliases = _ADDITIONAL_U_GATES if rename_gates and "u" in basis_gates else ()
    allowed = {*basis_gates, *placeholders, *u_aliases}
    if unsupported := sorted(_gate_names(circuit) - allowed - _NON_GATE_TARGET_OPS):
        raise ValueError(
            f"Gates {unsupported} are not in the basis gate set and cannot be "
            "serialized for Braket. Transpile the circuit to the basis gates first."
        )

    pm = PassManager()
    if output_registers:
        pm.append(MarkOutputRegisters(output_registers))
    pm.append(ConsolidateQubits())
    pm.append(ConsolidateClbits())
    if should_wrap_verbatim:
        pm.append(WrapInVerbatimBox(include_measurement=include_measurement_in_verbatim))
    pm.append(RenameGates(rename=rename_gates))
    circuit = pm.run(circuit)

    # basis_gates arrives as Qiskit names; RenameGates has already substituted
    # shims for renameable gates, so translate to the names the shims carry.
    # The global phase is written as gphase either way.
    oq3_names = (
        _QISKIT_TO_OQ3_NAMES
        if rename_gates
        else {_QISKIT_GLOBAL_PHASE: _QISKIT_TO_OQ3_NAMES[_QISKIT_GLOBAL_PHASE]}
    )
    basis_gates = [
        translated
        for g in basis_gates
        if (translated := oq3_names.get(g, g)) not in _NON_GATE_TARGET_OPS
    ]
    basis_gates += placeholders

    if writes_global_phase and _is_nonzero_phase(circuit.global_phase):
        circuit.data.insert(0, CircuitInstruction(BraketGPhaseGate(circuit.global_phase)))
        circuit.global_phase = 0

    oq3_source = qasm3.dumps(
        circuit,
        includes=[],
        basis_gates=list(basis_gates),
        disable_constants=True,
        annotation_handlers=_BRAKET_ANNOTATION_HANDLERS,
    )

    output_names = (circuit.metadata or {}).get("braket_output_variables", {})
    oq3_source = _remap_qubits(oq3_source, qubit_labels, physical_qubits)
    return _normalize_formatting(oq3_source, output_names, pragmas)


def _is_nonzero_phase(phase: float | ParameterExpression) -> bool:
    """Return whether ``phase`` is parameterized or nonzero."""
    return isinstance(phase, ParameterExpression) or abs(phase) > _EPS


def _has_global_phase(circuit: QuantumCircuit) -> bool:
    """Return whether ``circuit``, or a control-flow block in it, has a global phase."""
    return _is_nonzero_phase(circuit.global_phase) or any(
        _has_global_phase(block)
        for instruction in circuit.data
        for block in getattr(instruction.operation, "blocks", ())
    )


def _contains_barrier(circuit: QuantumCircuit) -> bool:
    """Return whether ``circuit``, or a control-flow block in it, has a barrier."""
    ops = circuit.count_ops()
    if "barrier" in ops:
        return True
    # Scanning the instructions is slow, so only do it when there are blocks to check.
    return not CONTROL_FLOW_OP_NAMES.isdisjoint(ops) and any(
        _contains_barrier(block)
        for instruction in circuit.data
        if isinstance(instruction.operation, ControlFlowOp)
        for block in instruction.operation.blocks
    )


def _contains_global_phase_gate(circuit: QuantumCircuit, recurse: bool) -> bool:
    """Return whether ``circuit`` has a ``GlobalPhaseGate``, or, with ``recurse``, a block does."""
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, qiskit_gates.GlobalPhaseGate):
            return True
        if (
            recurse
            and isinstance(operation, ControlFlowOp)
            and any(_contains_global_phase_gate(block, recurse) for block in operation.blocks)
        ):
            return True
    return False


def _fold_global_phase_gates(circuit: QuantumCircuit, recurse: bool) -> QuantumCircuit:
    """Return a copy of ``circuit`` with each ``GlobalPhaseGate`` added to its global phase.

    With ``recurse``, the gates in control-flow blocks are folded into their block's phase.
    Returns ``circuit`` itself when it has no ``GlobalPhaseGate`` to fold.
    """
    if not _contains_global_phase_gate(circuit, recurse):
        return circuit
    folded = circuit.copy_empty_like()
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, qiskit_gates.GlobalPhaseGate):
            folded.global_phase += operation.params[0]
        elif recurse and isinstance(operation, ControlFlowOp):
            blocks = [_fold_global_phase_gates(block, recurse=True) for block in operation.blocks]
            folded.append(operation.replace_blocks(blocks), instruction.qubits, instruction.clbits)
        else:
            folded.append(instruction)
    return folded


def _compile_to_oq3(
    circuits: _Translatable | Iterable[_Translatable],
    *,
    qubit_labels: Sequence[int] | None = None,
    target: Target | None = None,
    verbatim: bool = False,
    basis_gates: Collection[str] | None = None,
    coupling_map: list[list[int]] | None = None,
    optimization_level: int = 0,
    callback: Callable | None = None,
    num_processes: int | None = None,
    pass_manager: PassManager | None = None,
    braket_device: Device | None = None,
    layout_method: str | None = None,
    routing_method: str | None = None,
    seed_transpiler: int | None = None,
    output_registers: Sequence[str] = (),
    angle_restrictions: Mapping[str, Mapping[int, set[float] | tuple[float, float]]] | None = None,
) -> str | list[str]:
    """Internal implementation of :func:`compile_to_oq3`. Signature may change.

    ``angle_restrictions``, which isn't in the public API, validates numeric gate angles
    after compilation.
    """
    qiskit_circuits, single_instance = _get_circuits(circuits, None, add_measurements=True)

    result = _compile(
        qiskit_circuits,
        qubit_labels=qubit_labels,
        target=target,
        verbatim=verbatim if not pass_manager else None,
        basis_gates=basis_gates,
        coupling_map=coupling_map,
        optimization_level=optimization_level,
        callback=callback,
        num_processes=num_processes,
        pass_manager=pass_manager,
        braket_device=braket_device,
        layout_method=layout_method,
        routing_method=routing_method,
        seed_transpiler=seed_transpiler,
    )

    # Simulator targets list every gate as {None: None}; only QPU targets list them per qubit.
    target_is_qpu = result.target is not None and any(
        properties != {None: None} for properties in result.target.values()
    )
    native_path = target_is_qpu or bool(pass_manager)
    is_iqm = _is_iqm_target(result.target)
    effective_basis_gates = result.basis_gates
    if effective_basis_gates is None and result.target is not None:
        effective_basis_gates = set(result.target.operation_names) - _NON_GATE_TARGET_OPS
        if isinstance(result.target, _SubstitutedTarget):
            effective_basis_gates |= result.target.substituted_gate_names()

    circuits = result.circuits
    keeps_barriers = result.target is not None and "barrier" in result.target.operation_names
    if not keeps_barriers and any(_contains_barrier(circ) for circ in circuits):
        warnings.warn(
            "Barrier is not included in the current Target and will be ignored.",
            stacklevel=2,
        )
        circuits = PassManager(RemoveBarriers()).run(circuits)

    oq3_strings: list[str] = []
    for circ in circuits:
        _validate_circuit_angles(circ, angle_restrictions)
        if verbatim:
            should_wrap = True
        elif not native_path:
            should_wrap = False
        elif _has_control_flow(circ) and is_iqm:
            raise ValueError(
                "Circuits with 'if' statements on IQM devices need a further compilation "
                "pass that runs in the Braket service, so the service will alter the "
                "circuit after qiskit-braket-provider compiles it. That conflicts with "
                "compiling against a specific target, braket_device, or pass_manager. "
                "Omit those arguments so the service compiles the circuit."
            )
        else:
            should_wrap = True

        circ_qubit_labels = result.qubit_labels
        if qubit_labels is None and _physical_qubits(circ) is not None:
            # The device's labels don't apply to circuits on physical qubits.
            circ_qubit_labels = None
        elif circ_qubit_labels is None and should_wrap:
            # A verbatim box needs physical qubits; to_braket numbers them from 0.
            circ_qubit_labels = range(circ.num_qubits)
        if circ_qubit_labels is not None and len(circ_qubit_labels) > circ.num_qubits:
            circ_qubit_labels = circ_qubit_labels[: circ.num_qubits]

        oq3_strings.append(
            to_oq3(
                circ,
                basis_gates=effective_basis_gates,
                qubit_labels=circ_qubit_labels,
                should_wrap_verbatim=should_wrap,
                include_measurement_in_verbatim=is_iqm,
                output_registers=output_registers,
            )
        )

    return oq3_strings[0] if single_instance else oq3_strings


@overload
def compile_to_oq3(
    circuits: _Translatable,
    **kwargs,
) -> str: ...


@overload
def compile_to_oq3(
    circuits: Iterable[_Translatable],
    **kwargs,
) -> list[str]: ...


def compile_to_oq3(  # type: ignore[misc]
    circuits: _Translatable | Iterable[_Translatable],
    *,
    qubit_labels: Sequence[int] | None = None,
    target: Target | None = None,
    verbatim: bool = False,
    basis_gates: Collection[str] | None = None,
    coupling_map: list[list[int]] | None = None,
    optimization_level: int = 0,
    callback: Callable | None = None,
    num_processes: int | None = None,
    pass_manager: PassManager | None = None,
    braket_device: Device | None = None,
    layout_method: str | None = None,
    routing_method: str | None = None,
    seed_transpiler: int | None = None,
    output_registers: Sequence[str] = (),
) -> str | list[str]:
    """Compile Qiskit circuits to Braket-compatible OpenQASM 3 strings.

    This is the primary entry point for the OQ3 output path. It orchestrates:
    1. Compilation via Qiskit's transpiler (with verbatim box preservation)
    2. Serialization to OpenQASM 3 with Braket-compatible formatting

    The compilation step reuses the existing ``_compile()`` pipeline, including
    verbatim box extraction/restoration and device-aware transpilation.

    Args:
        circuits: One or more circuits to compile. Qiskit ``QuantumCircuit``,
            Braket ``Circuit``, OpenQASM 3 ``Program``, or an OpenQASM 3 source
            string. An iterable produces a list of results.
        qubit_labels: Physical qubit indices on the target device.
        target: A Qiskit transpiler target describing device constraints.
        verbatim: If ``True``, wrap the circuit in a verbatim box so neither QBP
            nor the service compiles it further. Honored unconditionally.

            When ``False`` (default), the output is wrapped in a verbatim box if the
            ``target`` or ``braket_device`` lists gates per qubit, as QPU targets do,
            or a non-empty ``pass_manager`` is given. Circuits containing control-flow
            ops on an IQM target raise instead, because the service must post-process them.
        basis_gates: Gate names supported by the target device (Qiskit names).
        coupling_map: Qubit connectivity as ``[control, target]`` pairs.
        optimization_level: Transpiler optimization level (0-3). Default: 0.
        callback: Callback function passed to the transpiler.
        num_processes: Number of parallel processes for transpilation.
        pass_manager: A custom Qiskit PassManager.
        braket_device: A Braket Device to derive target and qubit labels from.
        layout_method: Layout method for the transpiler.
        routing_method: Routing method for the transpiler.
        seed_transpiler: Seed for reproducible transpilation.
        output_registers: Names of classical registers to declare as OpenQASM
            output variables. Default: ``()``.

    Returns:
        An OpenQASM 3 string (single circuit) or list of strings (multiple circuits).

    Raises:
        ValueError: If mutually exclusive compilation options are specified, or if
            a circuit with control-flow ops is compiled against an IQM ``target`` or
            ``braket_device`` without ``verbatim=True``.
        TypeError: If inputs are not QuantumCircuits.
    """
    return _compile_to_oq3(
        circuits,
        qubit_labels=qubit_labels,
        target=target,
        verbatim=verbatim,
        basis_gates=basis_gates,
        coupling_map=coupling_map,
        optimization_level=optimization_level,
        callback=callback,
        num_processes=num_processes,
        pass_manager=pass_manager,
        braket_device=braket_device,
        layout_method=layout_method,
        routing_method=routing_method,
        seed_transpiler=seed_transpiler,
        output_registers=output_registers,
    )
