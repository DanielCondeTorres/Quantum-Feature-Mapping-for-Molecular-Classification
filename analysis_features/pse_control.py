"""The classical control on PSE's own content: does the circuit add anything?

    python -m analysis_features pse-control

Why this experiment decides the paper
-------------------------------------
PSE builds, for every molecule, a small and completely explicit object:

    10 rotation angles   one per chemical role (0.0 when the role is absent)
    45 coupling angles   1/(1 + topological distance) for every pair of
                         filled roles (0.0 when either role is absent)
     2 tail angles       the aggregate summary of everything else

That is 57 numbers, and it is a **pharmacophore fingerprint** in the ordinary
medicinal-chemistry sense: which roles are present, and how far apart they sit.
The quantum circuit never sees anything else. It takes these 57 numbers, loads
them as gate parameters, evolves a 12-qubit state and reports 78 Pauli moments.

So the honest question a reviewer will ask next is:

    If you hand the same 57 numbers straight to a classical classifier,
    with no circuit at all, how much do you lose?

If the answer is "nothing", then PSE's score belongs to the chemistry of the
role assignment, not to the quantum evolution, and the paper must say so. The
circuit would be a fixed, parameter-free, non-linear feature expansion of a
classical descriptor - which is a legitimate thing to be, but not a quantum
advantage.

The comparison is exactly paired: the same 1955 molecules, the same scaffold
groups, the same five fold seeds, the same estimators. Only the presence of the
circuit changes.

Decomposition
-------------
Three further arms separate *what inside PSE* carries the signal:

    angles + tails (12)   role identities + the aggregate, geometry removed
    angles only (10)      role identities alone
    distances only (45)   the pharmacophore geometry, chemistry removed
    occupancy only (10)   just which roles exist - a 10-bit fingerprint
    tails only (2)        the two aggregate numbers, nothing else

The last two are floors. If ten yes/no answers, or two aggregate numbers,
already reach PSE's AUC, then neither the circuit nor the role geometry is
doing work and the encoding is an elaborate way of counting functional groups.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .config import N_BACKBONE
from .connected_benchmark import FOLD_SEEDS, _paired_delta
from .paper_experiments import PAPER_DIR
from .embedding import global_tail_angles
from .pharmacophore_embedding import (
    assign_slots,
    pharmacophore_embed,
    slot_angle,
)
from .reviewer_response import _auc_over_seeds, _out_of_fold
from .role_angles import role_angles
from .standardize import parse

RDLogger.DisableLog("rdApp.*")

ROLE_PAIRS = list(itertools.combinations(range(N_BACKBONE), 2))
N_PARAMETERS = N_BACKBONE + len(ROLE_PAIRS) + 2  # 10 + 45 + 2 = 57

# Column blocks inside the 57-vector, used for the decomposition arms.
ANGLE_BLOCK = list(range(N_BACKBONE))
DISTANCE_BLOCK = list(range(N_BACKBONE, N_BACKBONE + len(ROLE_PAIRS)))
TAIL_BLOCK = [N_PARAMETERS - 2, N_PARAMETERS - 1]


def pse_parameters(smiles: str, angle_mode: str = "pauling") -> np.ndarray:
    """The 57 gate parameters PSE would load, as a plain feature vector.

    This is *exactly* the circuit's input, in the same order and with the same
    convention for an absent role: angle 0.0, which is the identity rotation
    the circuit itself applies. No information is added or removed, so a score
    difference against the circuit arm is attributable to the circuit alone.
    """
    mol = parse(smiles)
    if mol is None:
        raise ValueError(f"could not parse {smiles!r}")

    assignment = assign_slots(mol)
    distances = Chem.GetDistanceMatrix(mol)

    # The same helper the circuit calls, so the control cannot drift from the
    # gate parameters it is supposed to mirror.
    angles = np.asarray(
        role_angles(mol, assignment, angle_mode), dtype=float
    )

    couplings = np.zeros(len(ROLE_PAIRS), dtype=float)
    for position, (left, right) in enumerate(ROLE_PAIRS):
        a, b = assignment[left], assignment[right]
        if a is None or b is None:
            continue
        couplings[position] = 1.0 / (1.0 + float(distances[a][b]))

    # The tail angles come from the same helper the circuit calls, with the
    # same backbone, so the two cannot drift apart.
    backbone = [idx for idx in assignment if idx is not None]
    tail = np.asarray(global_tail_angles(mol, backbone), dtype=float)

    return np.concatenate([angles, couplings, tail])


def occupancy_vector(smiles: str) -> np.ndarray:
    """Ten yes/no answers: is this chemical role present at all?"""
    mol = parse(smiles)
    if mol is None:
        raise ValueError(f"could not parse {smiles!r}")
    return np.asarray(
        [0.0 if idx is None else 1.0 for idx in assign_slots(mol)], dtype=float
    )


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def _stack(fn, smiles: list[str]) -> np.ndarray:
    return np.asarray([fn(s) for s in smiles], dtype=float)


def build_arms(smiles: list[str]) -> dict[str, tuple[np.ndarray, str]]:
    """Every arm as (feature block, estimator). Circuit arms first."""
    moments = _stack(lambda s: pharmacophore_embed(s).features, smiles)
    parameters = _stack(pse_parameters, smiles)
    occupancy = _stack(occupancy_vector, smiles)

    return {
        # With the circuit: 57 parameters in, 78 Pauli moments out.
        "PSE circuit, 78 moments + SVM": (moments, "svm"),
        "PSE circuit, 78 moments + RF": (moments, "rf"),
        # Without the circuit: the same 57 parameters, handed over directly.
        "PSE parameters, 57 raw + SVM": (parameters, "svm"),
        "PSE parameters, 57 raw + RF": (parameters, "rf"),
        # What inside the 57 carries it.
        "role angles + tails, 12 + RF": (
            parameters[:, ANGLE_BLOCK + TAIL_BLOCK], "rf"),
        "role angles only, 10 + RF": (parameters[:, ANGLE_BLOCK], "rf"),
        "role distances only, 45 + RF": (
            parameters[:, DISTANCE_BLOCK], "rf"),
        "role occupancy only, 10 bits + RF": (occupancy, "rf"),
        "aggregate tails only, 2 + RF": (parameters[:, TAIL_BLOCK], "rf"),
    }


REFERENCE_ARM = "PSE circuit, 78 moments + SVM"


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

    arms = build_arms(smiles)
    print(f"PSE parameter vector: {arms[REFERENCE_ARM][0].shape[1]} moments "
          f"out of {N_PARAMETERS} gate parameters in\n", flush=True)

    rows = []
    for name, (X, model) in arms.items():
        mean, sd, _ = _auc_over_seeds(X, y, groups, model)
        rows.append({"arm": name, "model": model, "n_features": X.shape[1],
                     "auc_mean": mean, "auc_sd": sd})
        print(f"  {name:36s} {X.shape[1]:5d} feat  AUC={mean:.4f} ± {sd:.4f}",
              flush=True)

    # Paired bootstrap against the published quantum arm, on one shared fold
    # seed so the two score vectors cover the same held-out molecules.
    print("\npaired bootstrap vs the circuit arm "
          f"(fold seed {FOLD_SEEDS[0]})", flush=True)
    rng = np.random.default_rng(0)
    reference_X, reference_model = arms[REFERENCE_ARM]
    reference = _out_of_fold(reference_X, y, groups, FOLD_SEEDS[0],
                             reference_model)
    for row in rows:
        name = row["arm"]
        if name == REFERENCE_ARM:
            row.update(delta_vs_circuit=0.0, ci_low=0.0, ci_high=0.0,
                       p_value=1.0)
            continue
        X, model = arms[name]
        candidate = _out_of_fold(X, y, groups, FOLD_SEEDS[0], model)
        delta, low, high, p = _paired_delta(y, reference, candidate, rng)
        row.update(delta_vs_circuit=delta, ci_low=low, ci_high=high,
                   p_value=p)
        verdict = "indistinguishable" if p >= 0.05 else (
            "circuit wins" if delta < 0 else "circuit loses")
        print(f"  {name:36s} Δ={delta:+.4f} "
              f"[{low:+.4f}, {high:+.4f}]  p={p:.3f}  {verdict}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "pse_control.csv", index=False)
    print(f"\nwrote {outdir / 'pse_control.csv'}", flush=True)
    return table
