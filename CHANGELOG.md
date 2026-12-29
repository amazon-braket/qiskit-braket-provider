# Changelog

## v0.31.0 (2026-12-29)

### Features

 * to_oq3 rename gates

## v0.30.5 (2026-12-24)

### Bug Fixes and Other Changes

 * rename gates box for loop
 * Update gate mappings to support reset

## v0.30.4 (2026-12-23)

### Bug Fixes and Other Changes

 * to oq3 reset basis

## v0.30.3 (2026-12-21)

### Bug Fixes and Other Changes

 * rewrite one-bit register conditions in ConsolidateClbits
 * type output register names for mypy 2.5

## v0.30.2 (2026-12-15)

### Bug Fixes and Other Changes

 * rename ruff rules redirected in ruff 0.17.7

## v0.30.1 (2026-11-30)

### Bug Fixes and Other Changes

 * do not install the test package from the wheel

## v0.30.0 (2026-11-23)

### Features

 * Accept an `AwsSession` in `BraketProvider` and `BraketAwsBackend`

### Bug Fixes and Other Changes

 * Keep physical qubits that appear in result types in `to_qiskit`
 * translate OpenQASM reset in to_qiskit

### Documentation Changes

 * Python 3.14

## v0.29.0 (2026-11-16)

### Features

 * support output registers in to_oq3 and device.run

## v0.28.1 (2026-11-12)

### Bug Fixes and Other Changes

 * keep range in for loops

## v0.28.0 (2026-11-06)

### Features

 * run via oq3

### Bug Fixes and Other Changes

 * Require numpy 1.23.2, the first release with Python 3.11 wheels

## v0.27.4 (2026-11-02)

### Bug Fixes and Other Changes

 * convert IonQ angles to radians in OpenQASM output
 * compile_to_oq3 writes controlled gates, U and global phase as Braket defines them
 * Support negative bit indices in branching conditions

## v0.27.3 (2026-10-29)

### Bug Fixes and Other Changes

 * drop calibrated edges missing from device topology

## v0.27.2 (2026-10-27)

### Bug Fixes and Other Changes

 * fix(qasm): Share new physical qubits across if/else branches
 * fix(qasm): Reject measurements without a classical destination

## v0.27.1 (2026-10-26)

### Bug Fixes and Other Changes

 * scale IonQ angles from OpenQASM input in to_qiskit
 * Keep physical qubits in OpenQASM output

### Documentation Changes

 * fix typo in docs/tutorials/5_tutorial_transpilation.ipynb.

## v0.27.0 (2026-10-20)

### Features

 * dynamic circuit support

## v0.26.2 (2026-10-19)

### Bug Fixes and Other Changes

 * nonstandard basis gates

## v0.26.1 (2026-10-15)

### Bug Fixes and Other Changes

 * verbatim rigetti native gates
 * compile to oq3 rigetti rx

## v0.26.0 (2026-10-13)

### Features

 * add compile_to_oq3() public API

## v0.25.0 (2026-09-10)

### Features

 * add Braket-formatting transpiler passes and OQ3 helpers

### Bug Fixes and Other Changes

 * reverse program-set counts keys to little-endian

## v0.24.0 (2026-09-02)

### Features

 * add Braket-formatting transpiler passes

### Documentation Changes

 * add document tutorial testing in amazon-braket-examples
 * add llms.txt generation

## v0.23.2 (2026-08-21)

### Bug Fixes and Other Changes

 * pragma physical qubit labels

## v0.23.1 (2026-08-20)

### Bug Fixes and Other Changes

 * translate physical qubits through device label mapping

## v0.23.0 (2026-08-18)

### Features

 * Support OpenQASM output variables

## v0.22.1 (2026-08-13)

### Bug Fixes and Other Changes

 * typo in 5_tutorial_transpilation.ipynb

## v0.22.0 (2026-08-10)

### Features

 * warn when qubit mapping may be lost with add_measurements=False

## v0.21.1 (2026-08-06)

### Bug Fixes and Other Changes

 * handle empty if statement

## v0.21.0 (2026-08-03)

### Features

 * Automatically split/merge large program sets

## v0.20.2 (2026-07-31)

### Bug Fixes and Other Changes

 * scope 'all' to touched qubits for physical-qubit sources

## v0.20.1 (2026-07-24)

### Bug Fixes and Other Changes

 * resolve panic due to missing clbits on verbatim placeholder
 * remove NotImplemented error for basis-invariant result types

## v0.20.0 (2026-07-22)

### Features

 * support parametric function conversion from OQ3 to qiskit

## v0.19.0 (2026-07-21)

### Features

 * add basis rotation pass

### Bug Fixes and Other Changes

 * fix errors due to new ruff version

## v0.18.1 (2026-07-16)

### Bug Fixes and Other Changes

 * preserve OpenQASM 3 barriers in to_qiskit
 * barrier scope and bare-barrier handling in to_qiskit
 * to_qiskit for IQM experimental operators (cc_prx, measure_ff)

## v0.18.0 (2026-07-10)

### Features

 * changes in the context to parse result pragmas

## v0.17.5 (2026-07-08)

### Bug Fixes and Other Changes

 * register Braket-native two-qubit gates in to_qiskit

## v0.17.4 (2026-07-06)

### Bug Fixes and Other Changes

 * correctly write measures across multiple bit registers in to_qiskit

## v0.17.3 (2026-06-30)

### Bug Fixes and Other Changes

 * update tests & tutorials to current Braket devices

## v0.17.2 (2026-06-29)

### Bug Fixes and Other Changes

 * allocate missing qubits in add_measure for physical-qubit refs
 * Preserve if/measure inside verbatim box in to_qiskit
 * Share parent bits in control-flow body circuits in to_qiskit

## v0.17.1 (2026-06-25)

### Bug Fixes and Other Changes

 * classical bit in box

## v0.17.0 (2026-06-22)

### Features

 * add abelian grouping of commuting observables to BraketEstimator
 * add verbatim support from Circuits to QuantumCircuit

## v0.16.0 (2026-06-17)

### Features

 * add device emulator support

### Bug Fixes and Other Changes

 * Don't use qubit labels for virtual qubits
 * allow empty circuit in _get_circuits

## v0.15.0 (2026-06-16)

### Features

 * support Braket parameter functions in to_qiskit

## v0.14.4 (2026-05-19)

### Bug Fixes and Other Changes

 * use new default simulator interface

## v0.14.3 (2026-05-06)

### Bug Fixes and Other Changes

 * fixed missing layout after _substitute call

## v0.14.2 (2026-04-29)

### Bug Fixes and Other Changes

 * unify MCM-dependency check in _QiskitProgramContext
 * missing layout bug

## v0.14.1 (2026-04-29)

### Bug Fixes and Other Changes

 * Ignore barriers if unsupported

## v0.14.0 (2026-04-27)

### Features

 * adding loop support for OpenQASM

### Bug Fixes and Other Changes

 * remove pylint config and stale pylint comments

## v0.13.1 (2026-04-23)

### Bug Fixes and Other Changes

 * fix / feature: Add barrier to Target
 * add more ruff checks and fix raised errors
 * adjust coupling_map logic
 * Fix documentation wording in 4_tutorial_native_programming.ipynb
