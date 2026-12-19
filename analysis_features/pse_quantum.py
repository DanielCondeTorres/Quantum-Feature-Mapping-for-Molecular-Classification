"""Readouts that do not throw the state away, applied to PSE.

    python -m analysis_features pse-quantum

The control in :mod:`analysis_features.pse_control` found that the circuit is
lossy: its 78 Z-basis moments score 0.8453 while the 57 gate parameters that
produced them score 0.8949 in a random forest. The diagnosis is compression.
A 12-qubit state has 4096 complex amplitudes; projecting it onto 12 <Z_i> and
66 <Z_i Z_j> cannot recover the 45 coupling angles that were loaded, because
Z-basis moments are blind to the phases the Rxx gates create.

So the question this module asks is narrow and fair:

    Does a readout that compresses less close the gap to the circuit's
    own input?

Three readouts, increasingly faithful to the state:

``78 Z moments``      the published readout, kept as the reference
``300 Pauli moments`` <X_i>, <Y_i>, <Z_i> and <X_iX_j>, <Y_iY_j>, <Z_iZ_j>,
                      <X_iY_j>. The X and Y terms see exactly the phase
                      information the Z-basis discards.
``4096 probabilities`` the whole computational-basis distribution: the most a
                      Z-basis measurement can report.
``fidelity kernel``   no feature vector at all. K_ij = |<psi_i|psi_j>|^2 over
                      the full amplitudes, fed to SVC(kernel="precomputed").
                      This is the one readout that discards nothing.

If none of them reaches 0.8949, the evolution adds nothing to this encoding on
this dataset, and the compression was never the real problem.

The Pauli construction follows the collaborators' ``molecular_encoding.quantum.
quantum_algorithms`` (same operator set, same 300 columns), reimplemented here
against this package's circuit so that the states are PSE's. The two bit
conventions agree, and ``tests/test_pse_quantum.py`` pins that by checking the
Z-only subset against the existing ``pauli_z_moments``.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

from .benchmark import SVM_C
from .config import N_QUBITS
from .connected_benchmark import FOLD_SEEDS, N_FOLDS, _paired_delta
from .paper_experiments import PAPER_DIR
from .pharmacophore_embedding import pharmacophore_statevector
from .pse_control import pse_parameters
from .reviewer_response import _auc_over_seeds, _out_of_fold
from .standardize import parse

RDLogger.DisableLog("rdApp.*")

SINGLES = ("X", "Y", "Z")
PAIRS = ("XX", "YY", "ZZ", "XY")
QUBIT_PAIRS = list(itertools.combinations(range(N_QUBITS), 2))
N_PAULI = N_QUBITS * len(SINGLES) + len(QUBIT_PAIRS) * len(PAIRS)  # 300

# Molecules per block when evaluating an observable. Each block materialises
# one permuted copy of its amplitudes, so this caps peak memory rather than
# changing any result.
CHUNK = 256


def pse_states(smiles: list[str]) -> np.ndarray:
    """One PSE state vector per molecule, stacked into (n, 4096) complex128."""
    states = np.empty((len(smiles), 1 << N_QUBITS), dtype=np.complex128)
    for row, text in enumerate(smiles):
        mol = parse(text)
        if mol is None:
            raise ValueError(f"could not parse {text!r}")
        state, *_ = pharmacophore_statevector(mol)
        states[row] = state
    # The circuit is unitary from |0...0>, so this is a guard, not a fix.
    norms = np.linalg.norm(states, axis=1, keepdims=True)
    if not np.allclose(norms, 1.0, atol=1e-10):
        raise ValueError("a PSE state vector is not normalised")
    return states


def _pauli_phase_and_flip(operators: dict[int, str]) -> tuple[np.ndarray, int]:
    """Diagonal phase and bit-flip mask for a tensor product of Paulis.

    X and Y flip their qubit's bit, so the amplitude they pair with is found
    by XOR. Y adds +-i by the original bit, Z multiplies by (-1)^bit. Nothing
    builds the dense 4096x4096 operator.
    """
    indices = np.arange(1 << N_QUBITS)
    phase = np.ones(indices.size, dtype=np.complex128)
    flip = 0
    for qubit, pauli in operators.items():
        if not 0 <= qubit < N_QUBITS:
            raise ValueError(f"qubit {qubit} outside the register")
        bit = (indices >> qubit) & 1
        if pauli == "Z":
            phase = phase * (1 - 2 * bit)
        elif pauli == "X":
            flip |= 1 << qubit
        elif pauli == "Y":
            flip |= 1 << qubit
            phase = phase * np.where(bit == 0, 1j, -1j)
        else:
            raise ValueError(f"unknown Pauli operator {pauli!r}")
    return phase, flip


def pauli_expectation(states: np.ndarray, operators: dict[int, str]) -> np.ndarray:
    """<psi|P|psi> for every row of ``states``. Real for any Pauli string."""
    states = np.atleast_2d(np.asarray(states))
    phase, flip = _pauli_phase_and_flip(operators)
    permutation = np.arange(states.shape[1]) ^ flip

    out = np.empty(states.shape[0], dtype=float)
    for start in range(0, states.shape[0], CHUNK):
        block = states[start:start + CHUNK]
        partner = block if flip == 0 else block[:, permutation]
        out[start:start + CHUNK] = np.real(
            np.einsum("ij,ij->i", block.conj(), phase * partner)
        )
    return out


def pauli_feature_matrix(states: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """The 36 single-qubit and 264 pair Pauli expectations: 300 columns."""
    columns, labels = [], []
    for qubit in range(N_QUBITS):
        for pauli in SINGLES:
            columns.append(pauli_expectation(states, {qubit: pauli}))
            labels.append(f"{pauli}{qubit}")
    for first, second in QUBIT_PAIRS:
        for pair in PAIRS:
            columns.append(
                pauli_expectation(states, {first: pair[0], second: pair[1]})
            )
            labels.append(f"{pair[0]}{first}{pair[1]}{second}")
    matrix = np.column_stack(columns)
    assert matrix.shape[1] == N_PAULI == len(labels)
    return matrix, labels


def fidelity_kernel(states: np.ndarray, *, center: bool = False) -> np.ndarray:
    """K_ij = |<psi_i|psi_j>|^2, the Born-rule overlap of two encoded states.

    Unlike every moment readout, this keeps all 4096 complex amplitudes: two
    molecules are close when their *states* are close, not when a chosen set
    of observables happens to agree.
    """
    overlaps = states @ states.conj().T
    kernel = np.real(np.abs(overlaps) ** 2)
    if center:
        n = kernel.shape[0]
        centering = np.eye(n) - np.ones((n, n)) / n
        kernel = centering @ kernel @ centering
    return kernel


def basis_probabilities(states: np.ndarray) -> np.ndarray:
    """The full 4096-outcome computational-basis distribution per molecule."""
    values = np.abs(states) ** 2
    return values / values.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _out_of_fold_kernel(kernel: np.ndarray, y, groups, seed: int) -> np.ndarray:
    """Out-of-fold scores for a precomputed kernel, same folds as every arm.

    The kernel is sliced, never recomputed: rows are the molecules being
    scored and columns the training molecules, so no test molecule ever enters
    its own fold's training set.
    """
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                    random_state=seed)
    scores = np.zeros(len(y))
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups):
        estimator = SVC(kernel="precomputed", C=SVM_C)
        estimator.fit(kernel[np.ix_(train_idx, train_idx)], y[train_idx])
        scores[test_idx] = estimator.decision_function(
            kernel[np.ix_(test_idx, train_idx)]
        )
    return scores


def _kernel_auc(kernel: np.ndarray, y, groups):
    per_seed = [
        float(roc_auc_score(y, _out_of_fold_kernel(kernel, y, groups, seed)))
        for seed in FOLD_SEEDS
    ]
    return float(np.mean(per_seed)), float(np.std(per_seed)), per_seed


# The number every arm here is trying to reach: PSE's own 57 gate parameters
# handed to a random forest, with the circuit removed (see pse_control).
CLASSICAL_CONTROL = "PSE's 57 gate parameters + RF (no circuit)"
REFERENCE_ARM = "78 Z moments + SVM (published readout)"


def run(outdir: Path | None = None) -> pd.DataFrame:
    from .benchmark import load_frame, scaffold_groups

    outdir = PAPER_DIR if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])
    print(f"{len(smiles)} molecules, {len(set(groups))} scaffolds, "
          f"{len(FOLD_SEEDS)} fold seeds", flush=True)

    print("encoding states ...", flush=True)
    states = pse_states(smiles)
    print(f"  states {states.shape}", flush=True)

    print("Pauli expectations ...", flush=True)
    pauli, _ = pauli_feature_matrix(states)
    probabilities = basis_probabilities(states)
    z_moments = np.hstack(
        [probabilities @ _Z_SINGLE, probabilities @ _Z_DOUBLE])
    parameters = np.asarray([pse_parameters(s) for s in smiles], dtype=float)

    print("fidelity kernel ...", flush=True)
    kernel = fidelity_kernel(states)
    kernel_centered = fidelity_kernel(states, center=True)
    off = kernel[~np.eye(len(y), dtype=bool)]
    print(f"  off-diagonal fidelity: mean {off.mean():.4f}, "
          f"min {off.min():.4f}, max {off.max():.4f}", flush=True)

    vector_arms = {
        REFERENCE_ARM: (z_moments, "svm", 78),
        "300 Pauli moments + SVM": (pauli, "svm", N_PAULI),
        "300 Pauli moments + RF": (pauli, "rf", N_PAULI),
        "4096 basis probabilities + SVM": (probabilities, "svm", 1 << N_QUBITS),
        CLASSICAL_CONTROL: (parameters, "rf", parameters.shape[1]),
    }

    rows, scores = [], {}
    for name, (X, model, width) in vector_arms.items():
        mean, sd, _ = _auc_over_seeds(X, y, groups, model)
        rows.append({"arm": name, "readout": model, "n_features": width,
                     "auc_mean": mean, "auc_sd": sd})
        scores[name] = _out_of_fold(X, y, groups, FOLD_SEEDS[0], model)
        print(f"  {name:44s} AUC={mean:.4f} ± {sd:.4f}", flush=True)

    for name, matrix in (("fidelity kernel + SVC", kernel),
                         ("fidelity kernel, centered + SVC", kernel_centered)):
        mean, sd, _ = _kernel_auc(matrix, y, groups)
        rows.append({"arm": name, "readout": "kernel",
                     "n_features": 1 << N_QUBITS,
                     "auc_mean": mean, "auc_sd": sd})
        scores[name] = _out_of_fold_kernel(matrix, y, groups, FOLD_SEEDS[0])
        print(f"  {name:44s} AUC={mean:.4f} ± {sd:.4f}", flush=True)

    print("\npaired bootstrap against the classical control "
          f"(fold seed {FOLD_SEEDS[0]})", flush=True)
    rng = np.random.default_rng(0)
    control = scores[CLASSICAL_CONTROL]
    for row in rows:
        name = row["arm"]
        if name == CLASSICAL_CONTROL:
            row.update(delta_vs_control=0.0, ci_low=0.0, ci_high=0.0,
                       p_value=1.0)
            continue
        delta, low, high, p = _paired_delta(y, control, scores[name], rng)
        row.update(delta_vs_control=delta, ci_low=low, ci_high=high,
                   p_value=p)
        verdict = ("reaches the control" if p >= 0.05
                   else ("clears it" if delta > 0 else "below it"))
        print(f"  {name:44s} Δ={delta:+.4f} [{low:+.4f}, {high:+.4f}]  "
              f"p={p:.3f}  {verdict}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "pse_quantum.csv", index=False)
    print(f"\nwrote {outdir / 'pse_quantum.csv'}", flush=True)
    return table


def _z_tables() -> tuple[np.ndarray, np.ndarray]:
    basis = np.arange(1 << N_QUBITS)
    single = np.column_stack([
        1 - 2 * ((basis >> qubit) & 1) for qubit in range(N_QUBITS)
    ])
    double = np.column_stack([
        1 - 2 * (((basis >> i) ^ (basis >> j)) & 1) for i, j in QUBIT_PAIRS
    ])
    return single, double


_Z_SINGLE, _Z_DOUBLE = _z_tables()
