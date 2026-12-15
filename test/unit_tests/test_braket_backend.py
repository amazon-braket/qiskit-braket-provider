"""Tests for Amazon Braket backends."""

import copy
import unittest
from collections.abc import Callable
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from botocore import errorfactory
from networkx import DiGraph, complete_graph
from qiskit import (
    ClassicalRegister,
    QuantumCircuit,
    QuantumRegister,
    generate_preset_pass_manager,
    transpile,
)
from qiskit.circuit import Instruction as QiskitInstruction
from qiskit.circuit.library import n_local
from qiskit.circuit.random import random_circuit
from qiskit.primitives import BackendEstimatorV2, BackendSamplerV2
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import PassManager, Target
from qiskit.transpiler.passes import RemoveBarriers
from qiskit_algorithms.minimum_eigensolvers import VQE, VQEResult
from qiskit_algorithms.optimizers import SLSQP

from braket.aws import AwsDevice, AwsQuantumTaskBatch
from braket.aws.queue_information import QueueDepthInfo, QueueType
from braket.circuits import Circuit, Gate
from braket.device_schema import DeviceActionType
from braket.device_schema.openqasm_program_set_device_action_properties import (
    OpenQASMProgramSetDeviceActionProperties,
)
from braket.emulation.emulator import Emulator
from braket.emulation.local_emulator import LocalEmulator
from braket.ir.openqasm import Program
from braket.program_sets import ProgramSet
from braket.tasks.local_quantum_task import LocalQuantumTask
from qiskit_braket_provider import (
    AWSBraketBackend,
    BraketAwsBackend,
    BraketLocalBackend,
    BraketProvider,
    __version__,
    exception,
    to_qiskit,
)
from qiskit_braket_provider.providers.adapter import native_gate_connectivity
from qiskit_braket_provider.providers.braket_sampler import BraketSampler
from qiskit_braket_provider.providers.target import aws_device_to_target

from .mocks import (
    MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES,
    MOCK_RIGETTI_M_3_QPU_CAPABILITIES,
    MOCK_RIGETTI_STANARDIZED_PROPERTIES,
    MOCK_RIGETTI_TOPOLOGY_GRAPH,
    MockMeasLevelEnum,
    mock_calibrated_rigetti_device,
    mock_emulator_capabilities,
    mock_emulator_topology,
    mock_simulator_device,
)


def combine_dicts(dict1: dict[str, float], dict2: dict[str, float]) -> dict[str, list[float]]:
    """Combines dictionaries with different keys.

    Args:
        dict1: first
        dict2: second

    Returns:
        merged dicts with list of keys
    """
    combined_dict: dict[str, list[float]] = {}
    for key, value in dict1.items():
        if key in combined_dict:
            combined_dict[key].append(value)
        else:
            combined_dict[key] = [value]
    for key, value in dict2.items():
        if key in combined_dict:
            combined_dict[key].append(value)
        else:
            combined_dict[key] = [value]
    return combined_dict


def _two_register_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(QuantumRegister(1, "a"), QuantumRegister(1, "b"))
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure_all()
    return circuit


def _measured_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    return circuit


class TestBraketBackend(TestCase):
    """Test class for BraketBackend."""

    def test_repr(self):
        """Test the repr method of BraketBackend."""
        backend = BraketLocalBackend(name="default")
        self.assertEqual(repr(backend), "BraketBackend[default]")


class TestBraketLocalBackend(TestCase):
    """Tests class for BraketLocalBackend."""

    def test_local_backend(self):
        """Tests local backend."""
        backend = BraketLocalBackend(name="default")
        self.assertTrue(backend)
        self.assertIsInstance(backend.target, Target)
        self.assertIsNone(backend.max_circuits)
        with self.assertRaises(NotImplementedError):
            backend.dtm()
        with self.assertRaises(NotImplementedError):
            backend.meas_map()
        with self.assertRaises(NotImplementedError):
            backend.qubit_properties(0)
        with self.assertRaises(NotImplementedError):
            backend.drive_channel(0)
        with self.assertRaises(NotImplementedError):
            backend.acquire_channel(0)
        with self.assertRaises(NotImplementedError):
            backend.measure_channel(0)
        with self.assertRaises(NotImplementedError):
            backend.control_channel([0, 1])

    def test_local_backend_output(self):
        """Test local backend output"""
        first_backend = BraketLocalBackend(name="braket_dm")
        self.assertEqual(first_backend.name, "braket_dm")

    def test_local_backend_circuit(self):
        """Tests local backend with circuit."""
        backend = BraketLocalBackend(name="default")
        circuits = []

        # Circuit 0
        q_c = QuantumCircuit(2)
        q_c.x(0)
        q_c.cx(0, 1)
        circuits.append(q_c)

        # Circuit 1
        q_c = QuantumCircuit(2)
        q_c.h(0)
        q_c.cx(0, 1)
        circuits.append(q_c)

        results = [backend.run(circuit).result() for circuit in circuits]

        # Result 0
        self.assertEqual(results[0].get_counts(), {"11": 1024})
        # Result 1
        count_00 = results[1].get_counts()["00"]
        count_11 = results[1].get_counts()["11"]
        self.assertEqual(count_00 + count_11, 1024)

    def test_local_backend_circuit_shots0(self):
        """Tests local backend with circuit with shots=0."""
        backend = BraketLocalBackend(name="default")

        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.x(1)

        result = backend.run(circuit, shots=0).result()

        inv_sqrt_2 = 1 / np.sqrt(2)
        self.assertTrue(
            np.allclose(result.get_statevector(), np.array([0, 0, inv_sqrt_2, inv_sqrt_2]))
        )

    @patch(
        "braket.devices.LocalSimulator.run",
        side_effect=[
            Mock(return_value=Mock(id="0", spec=LocalQuantumTask)),
            Exception("Mock exception"),
        ],
    )
    def test_local_backend_run_exception(self, braket_devices_run: MagicMock):
        """Tests local backend with exception thrown during second run"""
        backend = BraketLocalBackend(name="default")

        circuit = QuantumCircuit(1)
        circuit.h(0)

        with self.assertRaises(Exception):  # ruff:ignore[assert-raises-exception-or-base-exception]
            backend.run([circuit, circuit], shots=0)  # First run should pass
        braket_devices_run.assert_called()

    def test_meas_level_enum(self):
        """Check that enum meas level can be successfully accessed without error"""
        backend = BraketLocalBackend(name="default")
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        backend.run(circuit, shots=10, meas_level=MockMeasLevelEnum.LEVEL_TWO)

    def test_meas_level_2(self):
        """Check that there's no error for asking for classified measurement results."""
        backend = BraketLocalBackend(name="default")
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        backend.run(circuit, shots=10, meas_level=2)

    def test_meas_level_1(self):
        """Check that there's an exception for asking for raw measurement results."""
        backend = BraketLocalBackend(name="default")
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        with self.assertRaises(exception.QiskitBraketException):
            backend.run(circuit, shots=10, meas_level=1)

    def test_vqe(self):
        """Tests VQE."""
        local_simulator = BraketLocalBackend(name="default")
        h2_op = SparsePauliOp(
            ["II", "IZ", "ZI", "ZZ", "XX"],
            coeffs=[
                -1.052373245772859,
                0.39793742484318045,
                -0.39793742484318045,
                -0.01128010425623538,
                0.18093119978423156,
            ],
        )

        estimator = BackendEstimatorV2(backend=local_simulator)

        ansatz = n_local(2, rotation_blocks="ry", entanglement_blocks="cz")
        slsqp = SLSQP(maxiter=1)

        vqe = VQE(estimator=estimator, ansatz=ansatz, optimizer=slsqp)

        result = vqe.compute_minimum_eigenvalue(h2_op)

        self.assertIsInstance(result, VQEResult)
        self.assertEqual(len(result.optimal_parameters), 8)
        self.assertEqual(len(list(result.optimal_point)), 8)

    def test_random_circuits(self):
        """Tests with random circuits."""
        backend = BraketLocalBackend(name="braket_sv")

        for i in range(1, 10):
            circuit = random_circuit(i, 5, seed=42)
            qiskit_sv = Statevector(circuit)
            with self.subTest(f"Random circuit with {i} qubits and 0 shots."):
                self.assertTrue(
                    np.allclose(
                        backend.run(circuit, shots=0).result().get_statevector(),
                        qiskit_sv.data,
                    )
                )
            with self.subTest(f"Random circuit with {i} qubits and {(shots := 10000)} shots."):
                braket_result = backend.run(circuit, shots=shots).result().get_counts()
                qiskit_result = qiskit_sv.probabilities_dict()

                combined_results = combine_dicts(
                    {k: float(v) / shots for k, v in braket_result.items()},
                    qiskit_result,
                )

                for key, values in combined_results.items():
                    if len(values) == 1:
                        self.assertTrue(
                            values[0] < 0.05,
                            f"Missing {key} key in one of the results.",
                        )
                    else:
                        percent_diff = abs(((float(values[0]) - values[1]) / values[0]) * 100)
                        abs_diff = abs(values[0] - values[1])
                        self.assertTrue(
                            percent_diff < 10 or abs_diff < 0.05,
                            f"Key {key} with percent difference {percent_diff} "
                            f"and absolute difference {abs_diff}. Original values {values}",
                        )


class TestBraketAwsBackend(TestCase):
    """Tests class for BraketAwsBackend."""

    @patch("qiskit_braket_provider.providers.braket_backend.AwsDevice")
    def test_session_used_to_construct_device_from_arn(self, mock_aws_device: MagicMock):
        """Direct backend construction uses the supplied AWS session."""
        session = Mock()
        device = mock_aws_device.return_value
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        device.gate_calibrations = None
        device.type = "QPU"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH

        BraketAwsBackend(arn="device-arn", aws_session=session)

        mock_aws_device.assert_called_once_with("device-arn", aws_session=session)

    def test_device_backend(self):
        """Tests device backend."""
        device = Mock()
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        device.gate_calibrations = None
        device.type = "QPU"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
        backend = BraketAwsBackend(device=device)
        self.assertTrue(backend)
        self.assertIsInstance(backend.target, Target)
        self.assertIsNone(backend.max_circuits)
        user_agent = f"QiskitBraketProvider/{__version__}"
        device.aws_session.add_braket_user_agent.assert_called_with(user_agent)
        with self.assertRaises(NotImplementedError):
            backend.dtm()
        with self.assertRaises(NotImplementedError):
            backend.meas_map()
        with self.assertRaises(NotImplementedError):
            backend.qubit_properties(0)
        with self.assertRaises(NotImplementedError):
            backend.drive_channel(0)
        with self.assertRaises(NotImplementedError):
            backend.acquire_channel(0)
        with self.assertRaises(NotImplementedError):
            backend.measure_channel(0)
        with self.assertRaises(NotImplementedError):
            backend.control_channel([0, 1])

    def test_invalid_identifiers(self):
        """Test the invalid identifiers of BraketAwsBackend."""
        with self.assertRaises(ValueError):
            BraketAwsBackend()

        with self.assertRaises(ValueError):
            BraketAwsBackend(arn="some_arn", device="some_device")

    def test_deprecation_warning_on_init(self):
        """Test that a deprecation warning is raised when initializing AWSBraketBackend"""
        mock_aws_device = Mock(spec=AwsDevice)
        mock_aws_device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        mock_aws_device.gate_calibrations = None
        mock_aws_device.type = "QPU"
        mock_aws_device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH

        with self.assertWarns(DeprecationWarning):
            AWSBraketBackend(device=mock_aws_device)

    def test_deprecation_warning_on_subclass(self):
        """Test that a deprecation warning is raised when subclassing AWSBraketBackend"""

        with self.assertWarns(DeprecationWarning):

            class SubclassAWSBraketBackend(AWSBraketBackend):
                """A subclass of AWSBraketBackend for testing purposes"""

    def test_run_multiple_circuits(self):
        """Tests run with multiple circuits"""
        device = Mock()
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES.copy()
        device.properties.standardized = MOCK_RIGETTI_STANARDIZED_PROPERTIES
        device.gate_calibrations = None
        device.type = "QPU"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
        backend = BraketAwsBackend(device=device)
        mock_task_1 = Mock(spec=LocalQuantumTask)
        mock_task_1.id = "0"
        mock_task_2 = Mock(spec=LocalQuantumTask)
        mock_task_2.id = "1"
        mock_batch = Mock(spec=AwsQuantumTaskBatch)
        mock_batch.tasks = [mock_task_1, mock_task_2]
        backend._device.run_batch = Mock(return_value=mock_batch)
        circuit = QuantumCircuit(1)
        circuit.h(0)

        backend.run([circuit, circuit], shots=0, meas_level=2)
        program = Program(source="OPENQASM 3.0;\nqubit[1] q;\nh q[0];")
        device.run_batch.assert_called_once_with([program, program], shots=0)

        backend.run([circuit, circuit], shots=0, native=True, num_processes=2)
        native_program = Program(
            source=(
                "OPENQASM 3.0;\n#pragma braket verbatim\nbox {\nrz(1.5707963267948966) $1;\n"
                "rx(1.5707963267948966) $1;\nrz(1.5707963267948966) $1;\n}"
            )
        )
        device.run_batch.assert_called_with([native_program, native_program], shots=0)
        self.assertEqual(device.run_batch.call_count, 2)

    def test_run_multiple_circuits_program_set(self):
        """Tests run with multiple circuits for a device that supports program sets"""
        device = Mock()
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES.copy()
        device.properties.action[DeviceActionType.OPENQASM_PROGRAM_SET] = (
            OpenQASMProgramSetDeviceActionProperties.parse_obj({
                "actionType": "braket.ir.openqasm.program_set",
                "version": ["1"],
                "maximumExecutables": 500,
                "maximumTotalShots": 1000000,
            })
        )
        device.properties.standardized = MOCK_RIGETTI_STANARDIZED_PROPERTIES
        device.gate_calibrations = None
        device.type = "QPU"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
        backend = BraketAwsBackend(device=device)
        self.assertEqual(backend._max_program_set_executables, 500)
        backend._device.run = Mock(return_value=Mock(spec=LocalQuantumTask))
        circuit = QuantumCircuit(1)
        circuit.h(0)

        backend.run([circuit, circuit], shots=5, meas_level=2)
        program = Program(source="OPENQASM 3.0;\nqubit[1] q;\nh q[0];")
        device.run.assert_called_once_with(ProgramSet([program, program], shots_per_executable=5))

        backend.run([circuit, circuit], shots=5, native=True, num_processes=2)
        native_program = Program(
            source=(
                "OPENQASM 3.0;\n#pragma braket verbatim\nbox {\nrz(1.5707963267948966) $1;\n"
                "rx(1.5707963267948966) $1;\nrz(1.5707963267948966) $1;\n}"
            )
        )
        device.run.assert_called_with(
            ProgramSet([native_program, native_program], shots_per_executable=5)
        )
        self.assertEqual(device.run.call_count, 2)

    def test_run_with_pass_manager(self):
        """Tests run with pass_manager"""
        device = Mock()
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        device.gate_calibrations = None
        device.type = "QPU"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
        backend = BraketAwsBackend(device=device)

        mock_task_1 = Mock(spec=LocalQuantumTask)
        mock_task_1.id = "0"
        mock_task_2 = Mock(spec=LocalQuantumTask)
        mock_task_2.id = "1"
        mock_batch = Mock(spec=AwsQuantumTaskBatch)
        mock_batch.tasks = [mock_task_1, mock_task_2]
        backend._device.run_batch = Mock(return_value=mock_batch)
        circuit = QuantumCircuit(1)
        circuit.h(0)

        backend.run(circuit, shots=0, pass_manager=generate_preset_pass_manager(1, backend))
        native_program = Program(
            source=(
                "OPENQASM 3.0;\n#pragma braket verbatim\nbox {\nrz(1.5707963267948966) $1;\n"
                "rx(1.5707963267948966) $1;\nrz(1.5707963267948966) $1;\n}"
            )
        )
        device.run_batch.assert_called_once_with([native_program], shots=0)

    def test_run_invalid_run_input(self):
        """Tests run with invalid input to run"""
        device = Mock()
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        device.gate_calibrations = None
        device.type = "QPU"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
        backend = BraketAwsBackend(device=device)
        with self.assertRaises(exception.QiskitBraketException):
            backend.run(1, shots=0)

    @patch("qiskit_braket_provider.providers.braket_backend.AwsQuantumTask")
    @patch("qiskit_braket_provider.providers.braket_backend.BraketQuantumTask")
    def test_retrieve_job_task_ids(
        self, mock_braket_quantum_task: MagicMock, mock_aws_quantum_task: MagicMock
    ):
        """Test method for retrieving job task IDs."""
        device = Mock()
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        device.gate_calibrations = None
        device.type = "QPU"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
        backend = BraketAwsBackend(device=device)
        task_id = "task1;task2;task3"
        expected_task_ids = task_id.split(";")

        backend.retrieve_job(task_id)

        # Assert
        mock_aws_quantum_task.assert_any_call(
            arn=expected_task_ids[0], aws_session=device.aws_session
        )
        mock_aws_quantum_task.assert_any_call(
            arn=expected_task_ids[1], aws_session=device.aws_session
        )
        mock_aws_quantum_task.assert_any_call(
            arn=expected_task_ids[2], aws_session=device.aws_session
        )
        mock_braket_quantum_task.assert_called_once_with(
            task_id=task_id,
            backend=backend,
            tasks=[
                mock_aws_quantum_task(arn=task_id, aws_session=device.aws_session)
                for task_id in expected_task_ids
            ],
        )

    @unittest.skip("Call to external resources.")
    def test_retrieve_job(self):
        """Tests retrieve task by id."""
        backend = BraketProvider().get_backend("SV1")
        circuits = [
            transpile(random_circuit(3, 2, seed=seed), backend=backend, seed_transpiler=42)
            for seed in range(3)
        ]
        job = backend.run(circuits, shots=10)
        task_id = job.task_id()
        retrieved_job = backend.retrieve_job(task_id)

        job_result = job.result()
        retrieved_job_result = retrieved_job.result()

        self.assertEqual(job_result.task_id, retrieved_job_result.task_id)
        self.assertEqual(job_result.status, retrieved_job_result.status)
        self.assertEqual(job_result.backend_version, retrieved_job_result.backend_version)
        self.assertEqual(job_result.backend_name, retrieved_job_result.backend_name)

    @unittest.skip("Call to external resources.")
    def test_running_incompatible_verbatim_circuit_on_aspen_raises_error(self):
        """Tests working of verbatim=True and disable_qubit_rewiring=True.

        Note that in case of Rigetti devices, both of those parameters are
        needed if one wishes to run instructions wrapped in verbatim boxes.
        """
        device = BraketProvider().get_backend("Aspen-M-2")
        circuit = QuantumCircuit(2)
        circuit.cx(0, 1)

        with self.assertRaises(errorfactory.ClientError):
            device.run(circuit, verbatim=True, disable_qubit_rewiring=True)

    @unittest.skip("Call to external resources.")
    def test_running_circuit_with_disabled_rewiring_requires_matching_topolog(self):
        """Tests working of disable_qubit_rewiring=True."""
        device = BraketProvider().get_backend("Aspen-M-2")
        circuit = QuantumCircuit(4)
        circuit.cz(0, 3)

        with self.assertRaises(errorfactory.ClientError):
            device.run(circuit, disable_qubit_rewiring=True)

    @unittest.skip("Call to external resources.")
    def test_native_circuits_with_measurements_can_be_run_in_verbatim_mode(self):
        """Tests running circuit with measurement in verbatim mode."""
        backend = BraketProvider().get_backend("Aspen-M-2")
        circuit = QuantumCircuit(2)
        circuit.cz(0, 1)
        circuit.measure_all()

        result = backend.run(circuit, shots=10, verbatim=True, disable_qubit_rewiring=True).result()

        self.assertEqual(sum(result.get_counts().values()), 10)

    @patch("qiskit_braket_provider.providers.braket_backend._compile_programs")
    def test_native_transpilation(self, mock_compile_programs: MagicMock):
        """Tests running circuit with native mode"""
        mock_device = Mock()
        mock_device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        mock_device.gate_calibrations = None
        mock_device.type = "QPU"
        mock_device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH

        mock_batch = Mock()
        mock_batch.tasks = [Mock(id="abcd1234")]
        mock_device.run_batch.return_value = mock_batch

        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.cx(0, 2)

        backend = AWSBraketBackend(device=mock_device)

        backend.run(circuit, native=True)
        assert mock_compile_programs.call_args.kwargs["target"] == backend.target

        backend.run(circuit, verbatim=True)
        assert mock_compile_programs.call_args.kwargs["verbatim"] is True

    @patch("qiskit_braket_provider.providers.braket_provider.AwsDevice")
    def test_queue_depth(self, mocked_device: MagicMock):
        """Tests queue depth."""

        mock_return_value = QueueDepthInfo(
            quantum_tasks={QueueType.NORMAL: "19", QueueType.PRIORITY: "3"},
            jobs="0 (3 prioritized job(s) running)",
        )
        mocked_device.properties = MOCK_RIGETTI_M_3_QPU_CAPABILITIES
        mocked_device.type = "QPU"
        mocked_device.queue_depth.return_value = mock_return_value
        backend = BraketAwsBackend(device=mocked_device)
        result = backend.queue_depth()

        mocked_device.queue_depth.assert_called_once()
        assert isinstance(result, QueueDepthInfo)
        self.assertEqual(result, mock_return_value)

    def test_fully_connected(self):
        """Tests if instruction_props is correctly populated for fully connected topology."""
        mock_device = Mock()
        mock_device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES.copy(deep=True)
        mock_device.properties.paradigm.connectivity.fullyConnected = True
        qubit_count = 2
        mock_device.properties.paradigm.qubitCount = qubit_count
        mock_device.properties.paradigm.nativeGateSet = ["CNOT"]
        mock_device.gate_calibrations = None
        mock_device.type = "QPU"
        mock_device.topology_graph = complete_graph(qubit_count, create_using=DiGraph())
        backend = BraketAwsBackend(device=mock_device)

        self.assertEqual(backend.get_gateset(True), {"cx"})
        self.assertIsNone(native_gate_connectivity(mock_device))

        cx_instruction = QiskitInstruction(
            name="cx", num_qubits=qubit_count, num_clbits=0, params=[]
        )
        measure_instruction = QiskitInstruction(
            name="measure", num_qubits=1, num_clbits=1, params=[]
        )
        expected_instruction_props = [
            (cx_instruction, (0, 1)),
            (cx_instruction, (1, 0)),
            (measure_instruction, (0,)),
            (measure_instruction, (1,)),
        ]

        for index, instruction in enumerate(backend.target.instructions):
            self.assertEqual(
                instruction[0].num_qubits,
                expected_instruction_props[index][0].num_qubits,
            )
            self.assertEqual(
                instruction[0].num_clbits,
                expected_instruction_props[index][0].num_clbits,
            )
            self.assertEqual(instruction[0].params, expected_instruction_props[index][0].params)
            self.assertEqual(instruction[0].name, expected_instruction_props[index][0].name)

            self.assertEqual(instruction[1], expected_instruction_props[index][1])

    def test_backend_deepcopy(self):
        """Tests deepcopy of device."""
        device = Mock()
        device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
        device.type = "QPU"
        device._arn = "MOCK"
        device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
        device.gate_calibrations = None
        backend = BraketAwsBackend(device=device)
        target = backend.target
        deep = copy.deepcopy(backend)
        deep_target = deep.target
        self.assertEqual(deep._device, backend._device)
        self.assertEqual(deep_target.num_qubits, target.num_qubits)
        self.assertEqual(deep_target.instructions, target.instructions)
        self.assertEqual(deep_target.operations, target.operations)
        self.assertEqual(deep_target.operation_names, target.operation_names)
        self.assertNotEqual(deep, backend)

    def test_emulator_method(self):
        """Tests that ``BraketAwsBackend.emulator()`` returns a local emulator backend."""
        device = _mock_emulator_device()
        backend = BraketAwsBackend(device=device)
        emulator_backend = backend.emulator()
        self.assertIsInstance(emulator_backend, BraketLocalBackend)
        self.assertTrue(emulator_backend.emulator)
        self.assertIsNone(emulator_backend.provider)
        self.assertIsInstance(emulator_backend._device, Emulator)


def _mock_emulator_device(*, program_sets: bool = False) -> Mock:
    """Build a mock ``AwsDevice`` whose ``emulator()`` returns a real local emulator."""
    capabilities = mock_emulator_capabilities(program_sets=program_sets)
    device = Mock(spec=AwsDevice)
    device.name = "Emulated-QPU"
    device.properties = capabilities
    device.gate_calibrations = None
    device.type = "QPU"
    device.topology_graph = mock_emulator_topology()
    device.emulator.return_value = LocalEmulator.from_device_properties(capabilities)
    return device


class TestEmulatorBackend(TestCase):
    """Tests the local emulator backend returned by ``BraketAwsBackend.emulator()``."""

    @staticmethod
    def _emulator_backend(*, program_sets: bool = False) -> BraketLocalBackend:
        return BraketAwsBackend(device=_mock_emulator_device(program_sets=program_sets)).emulator()

    def test_emulator_backend(self):
        """Tests the emulator backend attributes."""
        backend = self._emulator_backend()
        self.assertTrue(backend)
        self.assertIsInstance(backend.target, Target)
        self.assertIsNone(backend.max_circuits)
        self.assertTrue(backend.emulator)
        self.assertEqual(backend.qubit_labels, (1, 2))
        self.assertIn("Emulator for AWS Device", backend.description)

    def test_emulator_backend_program_set_support(self):
        """Tests that program-set support tracks the emulated device."""
        self.assertIsNone(self._emulator_backend()._max_program_set_executables)
        self.assertEqual(
            self._emulator_backend(program_sets=True)._max_program_set_executables,
            100,
        )

    def test_emulator_backend_run(self):
        """Tests running a circuit on the emulator backend."""
        backend = self._emulator_backend()
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.measure_all()
        transpiled = transpile(circuit, backend=backend, seed_transpiler=42)

        result = backend.run(transpiled, shots=100).result()
        self.assertEqual(sum(result.get_counts().values()), 100)

    def test_emulator_backend_run_shots0(self):
        """Tests that shots=0 is forwarded to the device rather than special-cased.

        The emulator is not given a state-vector result type (its density-matrix
        backend does not support one); shots=0 reaches the device run unchanged, where
        the SDK validates it.
        """
        backend = self._emulator_backend()
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.measure_all()
        transpiled = transpile(circuit, backend=backend, seed_transpiler=42)
        with patch.object(backend._device, "run") as mock_run:
            mock_run.return_value.id = "task-0"
            backend.run(transpiled, shots=0)
        self.assertEqual(mock_run.call_args.kwargs["shots"], 0)
        forwarded = mock_run.call_args.kwargs["task_specification"]
        self.assertEqual(forwarded.result_types, [])

    def test_emulator_backend_with_sampler(self):
        """Tests that the emulator backend works with a Qiskit primitive."""
        backend = self._emulator_backend()
        sampler = BackendSamplerV2(backend=backend)
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.measure_all()
        transpiled = transpile(circuit, backend=backend, seed_transpiler=42)

        job = sampler.run([transpiled], shots=100)
        counts = job.result()[0].data.meas.get_counts()
        self.assertEqual(sum(counts.values()), 100)

    def test_emulator_backend_with_braket_sampler(self):
        """Tests BraketSampler accepts emulator backends that support program sets."""
        backend = self._emulator_backend(program_sets=True)
        self.assertIsInstance(BraketSampler(backend), BraketSampler)


def test_verbatim_native_rigetti_circuit_preserves_rx_and_barrier():
    """Verbatim submission of a native Rigetti circuit keeps rx/barrier and emits no v/vi."""
    device = mock_calibrated_rigetti_device()
    device.run_batch = Mock()
    device.run_batch.return_value.tasks = [Mock(id="0")]
    circuit = QuantumCircuit(2)
    circuit.rz(1.5707963267948966, 0)
    circuit.sx(0)
    circuit.sxdg(1)
    circuit.barrier()
    circuit.cz(0, 1)

    BraketAwsBackend(device=device).run(circuit, shots=10, verbatim=True)

    (submitted,) = device.run_batch.call_args.args[0]
    assert submitted.source == (
        "OPENQASM 3.0;\n"
        "#pragma braket verbatim\n"
        "box {\n"
        "rz(1.5707963267948966) $1;\n"
        "rx(1.5707963267948966) $1;\n"
        "rx(-1.5707963267948966) $2;\n"
        "barrier $1, $2;\n"
        "cz $1, $2;\n"
        "}"
    )


def test_substitute_leaves_gate_unchanged_without_substitute():
    """_SubstituteGates leaves a node unchanged (no KeyError) when its qubits have no substitute."""
    target = aws_device_to_target(mock_calibrated_rigetti_device())
    assert "sx" in target._gate_substitutes
    target._gate_substitutes["sx"].pop((0,), None)

    circuit = QuantumCircuit(2)
    circuit.sx(0)

    result = target._substitute(circuit)

    assert [instr.operation.name for instr in result.data] == ["sx"]


def test_backend_run_default_options_with_nonstandard_supported_operation():
    """A default run on a QPU advertising a non-standard gate reaches the device."""
    capabilities = copy.deepcopy(MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES)
    capabilities.action[DeviceActionType.OPENQASM].supportedOperations = [
        "RX",
        "RZ",
        "CZ",
        "CPhaseShift01",
    ]
    device = Mock()
    device.properties = capabilities
    device.gate_calibrations = None
    device.type = "QPU"
    device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
    device.run_batch.return_value.tasks = [Mock(id="task-0")]
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    BraketAwsBackend(device=device).run(circuit)

    (submitted,) = device.run_batch.call_args.args[0]
    supported = {
        op.lower() for op in capabilities.action[DeviceActionType.OPENQASM].supportedOperations
    }
    gate_names = {
        instruction.operator.name.lower()
        for instruction in Circuit.from_ir(submitted).instructions
        if isinstance(instruction.operator, Gate)
    }
    assert all(name in supported for name in gate_names)


def test_local_backend_run_writes_each_measurement_to_its_clbit():
    """Measurements land in the clbits they target, not in qubit order."""
    circuit = QuantumCircuit(3, 3)
    circuit.x(0)
    circuit.measure(0, 2)
    circuit.measure(1, 1)
    circuit.measure(2, 0)

    counts = BraketLocalBackend().run(circuit, shots=10).result().get_counts()

    assert counts == {"100": 10}


@pytest.mark.parametrize(
    ("circuit_factory", "shots", "match"),
    [
        (_two_register_circuit, 10, "Braket does not support multiple quantum registers"),
        (_measured_circuit, 0, "can't return a state vector"),
    ],
    ids=["multiple_quantum_registers", "measurements_with_zero_shots"],
)
def test_local_backend_run_rejects_unsupported_circuits(
    circuit_factory: Callable[[], QuantumCircuit], shots: int, match: str
) -> None:
    """Circuits the local backend can't run raise before any task is created."""
    with pytest.raises(ValueError, match=match):
        BraketLocalBackend().run(circuit_factory(), shots=shots)


def test_aws_backend_native_run_rejects_disallowed_native_angle():
    """A native run keeps the device's native angle restrictions, such as Rigetti's rx angles."""
    device = mock_calibrated_rigetti_device()
    device.run_batch = Mock()
    circuit = QuantumCircuit(2, 1)
    circuit.rx(0.3, 0)
    circuit.measure(0, 0)

    with pytest.raises(ValueError, match=r"Angle 0\.3 for rx parameter 0 is not supported"):
        BraketAwsBackend(device=device).run(
            circuit, shots=10, native=True, pass_manager=PassManager([RemoveBarriers()])
        )
    device.run_batch.assert_not_called()


def test_aws_backend_run_on_simulator_submits_unwrapped_program():
    """A default run on an on-demand simulator isn't wrapped in a verbatim box."""
    device = mock_simulator_device()
    device.topology_graph = None
    device.run_batch = Mock()
    device.run_batch.return_value.tasks = [Mock(id="0")]
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])

    BraketAwsBackend(device=device).run(circuit, shots=10)

    (submitted,) = device.run_batch.call_args.args[0]
    assert submitted.source == (
        "OPENQASM 3.0;\n"
        "bit[2] b;\n"
        "qubit[2] q;\n"
        "h q[0];\n"
        "cnot q[0], q[1];\n"
        "b[0] = measure q[0];\n"
        "b[1] = measure q[1];"
    )


def _register_output_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(1, "res"))
    circuit.h(0)
    circuit.measure(0, 0)
    return circuit


def _to_qiskit_output_circuit() -> QuantumCircuit:
    return to_qiskit(
        "OPENQASM 3.0;\noutput bit[1] res;\nqubit[1] q;\nh q[0];\nres[0] = measure q[0];"
    )


# Outputs requested with output_registers, and outputs recorded by to_qiskit without it,
# where an empty output_registers matches the default.
_OUTPUT_CIRCUIT_CASES = [
    pytest.param(_register_output_circuit, ["res"], id="output_registers"),
    pytest.param(_to_qiskit_output_circuit, [], id="to_qiskit"),
]


def _program_set_backend() -> tuple[BraketAwsBackend, Mock]:
    """A backend on a mocked QPU that runs multiple circuits as a program set."""
    device = Mock()
    device.properties = MOCK_RIGETTI_GATE_MODEL_QPU_CAPABILITIES
    device.gate_calibrations = None
    device.type = "QPU"
    device.topology_graph = MOCK_RIGETTI_TOPOLOGY_GRAPH
    device.run_batch.return_value.tasks = [Mock(id="0")]
    backend = BraketAwsBackend(device=device)
    backend._max_program_set_executables = 500
    return backend, device


@pytest.mark.parametrize(("make_circuit", "output_registers"), _OUTPUT_CIRCUIT_CASES)
def test_aws_run_outputs_reject_program_set(
    make_circuit: Callable[[], QuantumCircuit], output_registers: list[str]
) -> None:
    """Program set results can't report outputs, and a batch fallback would cost more."""
    backend, device = _program_set_backend()
    circuit = make_circuit()

    with pytest.raises(ValueError, match="not supported in program sets"):
        backend.run([circuit, circuit], shots=5, output_registers=output_registers)

    device.run.assert_not_called()
    device.run_batch.assert_not_called()


@pytest.mark.parametrize(("make_circuit", "output_registers"), _OUTPUT_CIRCUIT_CASES)
def test_aws_run_single_circuit_with_outputs(
    make_circuit: Callable[[], QuantumCircuit], output_registers: list[str]
) -> None:
    """A single circuit never uses a program set, so outputs run as one task."""
    backend, device = _program_set_backend()

    backend.run(make_circuit(), shots=5, output_registers=output_registers)

    device.run.assert_not_called()
    (programs,) = device.run_batch.call_args.args
    assert device.run_batch.call_args.kwargs == {"shots": 5}
    assert len(programs) == 1
    assert isinstance(programs[0], Program)
    assert "output bit[1] res;" in programs[0].source


@pytest.mark.parametrize(("make_circuit", "output_registers"), _OUTPUT_CIRCUIT_CASES)
def test_emulator_run_rejects_outputs(
    make_circuit: Callable[[], QuantumCircuit], output_registers: list[str]
) -> None:
    """Emulators run Braket circuits, which cannot declare OpenQASM outputs."""
    backend = BraketAwsBackend(device=_mock_emulator_device()).emulator()

    with pytest.raises(ValueError, match="not supported on emulators"):
        backend.run(make_circuit(), shots=10, output_registers=output_registers)
