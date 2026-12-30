"""The original authors' circuit, run exactly as their notebook builds it.

Why this module exists
----------------------
The paper's "published map" arms (``canonical`` 0.8009, ``source`` 0.8893) are
built by :func:`analysis_features.embedding.embed` with ``tail_mode="global"``.
That keeps the original's atom selection (the first ten heavy atoms in parse
order) but replaces its tail with the chemical/structural summary introduced
for the repaired maps. It is a stronger baseline than the circuit the authors
ran, and the paper must say so.

The authors' circuit (``qmse_hero_normal`` in
``Ablation_Study_ibm_kingston[8192_shots].ipynb`` on their ``main``) differs
from the ``global`` variant in four ways:

1. **Tail.** q10 = (alpha/2) * sum(chi) over the even-indexed tail atoms and q11
   the same over the odd-indexed ones. A sum of chi, not chi^2, and it depends
   on the parse order of the tail.
2. **Interface bonds.** A bond between a backbone atom and a tail atom applies
   Rxx to BOTH q10 and q11. Only tail-tail bonds are dropped.
3. **Element table.** Ten elements (H, Li, Be, B, C, N, O, F, S, Cl). Every
   other element, bromine, iodine and phosphorus included, silently gets
   chi = 1.0, an Ry angle of 0.1 rad against carbon's 0.65.
4. **Readout.** The 4096 basis probabilities, not 78 Pauli moments. We hold the
   readout at 78 moments for every arm, so that readout is not a difference.

:func:`notebook_state` is that circuit, line for line, simulated exactly.
``tests/test_faithful_original.py`` checks it against a Qiskit
``Statevector`` of the notebook's own gate sequence.

What it reports
---------------
For each of the two atom orders, three versions of the original map, all on the
paper's protocol (1955 molecules, scaffold-grouped 5-fold, five fold seeds,
SVM C = 10 with a scaler fitted inside each training fold):

``notebook``  the circuit above, 10-element table and all
``paper``     the repo's ``tail_mode="paper"``: items 1 and 2 exactly, but with
              the extended Pauling table for Br, I and P
``global``    what the paper's tables use

and, for each, the full 78-moment readout and its two blocks (55 backbone
features, 23 that touch a summary qubit).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from .benchmark import Arm, build_features, load_frame, scaffold_groups
from .connected_benchmark import FOLD_SEEDS
from .embedding import (
    N_BACKBONE,
    N_QUBITS,
    _apply_rxx,
    _apply_ry,
    pauli_z_moments,
    probabilities,
)
from .paper_experiments import PAPER_DIR
from .reviewer_response import _out_of_fold

ALPHA = 0.1
TOLERANCE = 5e-4

# Verbatim from the authors' notebook. Ten elements, and `.get(symbol, 1.0)`.
NOTEBOOK_EN = {"H": 2.20, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55,
               "N": 3.04, "O": 3.44, "F": 3.98, "S": 2.58, "Cl": 3.16}

# What the paper's tables report for the two baselines (checked on every run).
PUBLISHED_AUC = {("canonical", "global"): 0.8009, ("source", "global"): 0.8893}

ORDERS = {"canonical": "canonical_smiles", "source": "source_smiles"}
VARIANTS = ("notebook", "paper", "global")

_PAIRS = [(i, j) for i in range(N_QUBITS) for j in range(i + 1, N_QUBITS)]
_NAMES = [(q,) for q in range(N_QUBITS)] + _PAIRS
BLOCKS = {
    "full 78": list(range(len(_NAMES))),
    "backbone 55": [k for k, n in enumerate(_NAMES) if all(q < N_BACKBONE for q in n)],
    "summary 23": [k for k, n in enumerate(_NAMES) if any(q >= N_BACKBONE for q in n)],
}


def notebook_state(smiles: str) -> np.ndarray:
    """The authors' ``qmse_hero_normal``, simulated exactly (little-endian)."""
    state = np.zeros(1 << N_QUBITS, dtype=np.complex128)
    state[0] = 1.0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return state

    atoms = list(mol.GetAtoms())
    backbone, tail = atoms[:N_BACKBONE], atoms[N_BACKBONE:]
    qubit_of = {atom.GetIdx(): q for q, atom in enumerate(backbone)}

    def chi(atom) -> float:
        return NOTEBOOK_EN.get(atom.GetSymbol(), 1.0)

    for atom in backbone:
        _apply_ry(state, ALPHA * chi(atom) ** 2, qubit_of[atom.GetIdx()])

    if tail:
        even, odd = tail[0::2], tail[1::2]
        if even:
            _apply_ry(state, (ALPHA / 2) * sum(chi(a) for a in even), N_BACKBONE)
        if odd:
            _apply_ry(state, (ALPHA / 2) * sum(chi(a) for a in odd), N_BACKBONE + 1)

    for bond in mol.GetBonds():
        q1 = qubit_of.get(bond.GetBeginAtomIdx())
        q2 = qubit_of.get(bond.GetEndAtomIdx())
        theta = bond.GetBondTypeAsDouble() / 2.0
        if q1 is not None and q2 is not None:
            _apply_rxx(state, theta, q1, q2)
        elif q1 is not None or q2 is not None:
            q = q1 if q1 is not None else q2
            _apply_rxx(state, theta, q, N_BACKBONE)
            _apply_rxx(state, theta, q, N_BACKBONE + 1)
    return state


def notebook_features(smiles: str) -> np.ndarray:
    """The notebook circuit read out as 78 Pauli moments."""
    return pauli_z_moments(probabilities(notebook_state(smiles)))


def _features(frame: pd.DataFrame, order: str, variant: str) -> np.ndarray:
    if variant == "notebook":
        return np.asarray([notebook_features(s) for s in frame[ORDERS[order]]])
    return build_features(
        frame,
        Arm(f"{order}_{variant}", order, strip_salts=order == "canonical",
            tail_mode=variant),
    )


def run(outdir: Path = PAPER_DIR) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    print(f"{len(y)} molecules, {len(set(groups))} scaffolds, "
          f"{len(FOLD_SEEDS)} fold seeds", flush=True)

    rows = []
    for order in ORDERS:
        for variant in VARIANTS:
            X = _features(frame, order, variant)
            for block, columns in BLOCKS.items():
                aucs = [roc_auc_score(y, _out_of_fold(X[:, columns], y, groups,
                                                      seed, "svm"))
                        for seed in FOLD_SEEDS]
                rows.append({"order": order, "variant": variant, "block": block,
                             "auc_mean": float(np.mean(aucs)),
                             "auc_sd": float(np.std(aucs, ddof=1))})
                print(f"  {order:<10} {variant:<9} {block:<12} "
                      f"{np.mean(aucs):.4f} +- {np.std(aucs, ddof=1):.4f}",
                      flush=True)

    table = pd.DataFrame(rows)
    path = outdir / "faithful_original.csv"
    table.to_csv(path, index=False, float_format="%.4f")

    print("\nreproduction check against the paper's tables")
    full = table[table["block"] == "full 78"].set_index(["order", "variant"])
    for key, published in PUBLISHED_AUC.items():
        auc = full.loc[key, "auc_mean"]
        flag = "ok" if abs(auc - published) <= TOLERANCE else "MISMATCH"
        print(f"  {key[0]:<10} {key[1]:<7} {auc:.4f}   paper {published:.4f}   {flag}")
    print(f"\nwrote {path}")
    return table
