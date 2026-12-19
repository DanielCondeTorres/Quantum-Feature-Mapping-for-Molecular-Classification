"""Does carrying the role's own chemistry into the angle change anything?

    python -m analysis_features role-angles

The limitation
--------------
PSE aligns the qubits but not the numbers. The rotation stays
theta = 0.1 * chi^2 with chi the Pauling electronegativity, which takes ten
distinct values across the dataset and three on 93 % of occupied slots. The
chemistry used to *select* each role is thrown away once the slot is filled.
:mod:`analysis_features.role_angles` carries it through instead.

What this experiment can and cannot settle
------------------------------------------
It can settle whether the encoding gets better. It cannot, on its own, produce
a quantum advantage, and we should say so before looking: the 57 gate
parameters are the circuit's whole input, so a richer angle enriches the
**classical control by exactly the same amount**. The honest question is
therefore not "does the circuit improve" but:

    does the gap between the circuit and its own input close?

Both halves are measured here. Only the ten backbone rotations change between
the two modes - the slot assignment, the 45 couplings, the two tails, the
readout, the folds, the seeds and the estimators are identical - so any
difference is attributable to the angle rule and to nothing else.

The backbone block is reported separately because that is where the angle
lives. If a richer angle helps anywhere, it should help there first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from .connected_benchmark import FOLD_SEEDS, _paired_delta
from .paper_experiments import PAPER_DIR
from .pharmacophore_embedding import SLOT_NAMES, assign_slots, pharmacophore_embed
from .pse_control import pse_parameters
from .reviewer_response import _auc_over_seeds, _out_of_fold, feature_masks
from .role_angles import role_angles
from .standardize import parse

RDLogger.DisableLog("rdApp.*")

PUBLISHED_ARM = "circuit, Pauling angles + SVM"
ROLE_CIRCUIT_ARM = "circuit, role angles + SVM"
PAULING_CONTROL = "57 parameters, Pauling angles + RF (no circuit)"
ROLE_CONTROL = "57 parameters, role angles + RF (no circuit)"


def _stack(fn, smiles: list[str]) -> np.ndarray:
    return np.asarray([fn(s) for s in smiles], dtype=float)


def angle_resolution(smiles: list[str]) -> pd.DataFrame:
    """How many distinct rotations each rule actually produces, role by role.

    This is the limitation stated as a number. Under the published rule a role
    is described by its element and nothing else, so most slots take one of
    three values.
    """
    rows = []
    collected: dict[str, list[set[float]]] = {
        mode: [set() for _ in SLOT_NAMES] for mode in ("pauling", "role")
    }
    for item in smiles:
        mol = parse(item)
        assignment = assign_slots(mol)
        for mode in ("pauling", "role"):
            for qubit, angle in enumerate(role_angles(mol, assignment, mode)):
                if angle:
                    collected[mode][qubit].add(round(float(angle), 9))

    for qubit, role in enumerate(SLOT_NAMES):
        rows.append({
            "qubit": qubit,
            "role": role,
            "distinct_pauling": len(collected["pauling"][qubit]),
            "distinct_role": len(collected["role"][qubit]),
        })
    rows.append({
        "qubit": -1,
        "role": "ALL SLOTS POOLED",
        "distinct_pauling": len(set().union(*collected["pauling"])),
        "distinct_role": len(set().union(*collected["role"])),
    })
    return pd.DataFrame(rows)


def build_arms(smiles: list[str]) -> dict[str, tuple[np.ndarray, str]]:
    masks = feature_masks()
    backbone = masks["backbone only (10 qubits)"]

    pauling_moments = _stack(
        lambda s: pharmacophore_embed(s, angle_mode="pauling").features, smiles)
    role_moments = _stack(
        lambda s: pharmacophore_embed(s, angle_mode="role").features, smiles)
    pauling_parameters = _stack(lambda s: pse_parameters(s, "pauling"), smiles)
    role_parameters = _stack(lambda s: pse_parameters(s, "role"), smiles)

    return {
        PUBLISHED_ARM: (pauling_moments, "svm"),
        ROLE_CIRCUIT_ARM: (role_moments, "svm"),
        "circuit, Pauling angles + RF": (pauling_moments, "rf"),
        "circuit, role angles + RF": (role_moments, "rf"),
        "backbone block only, Pauling angles + SVM":
            (pauling_moments[:, backbone], "svm"),
        "backbone block only, role angles + SVM":
            (role_moments[:, backbone], "svm"),
        PAULING_CONTROL: (pauling_parameters, "rf"),
        ROLE_CONTROL: (role_parameters, "rf"),
    }


def run(outdir: Path | None = None) -> pd.DataFrame:
    from .benchmark import load_frame, scaffold_groups

    outdir = PAPER_DIR if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)

    frame = load_frame()
    y = frame["label"].to_numpy()
    groups = scaffold_groups(frame["canonical_smiles"])
    smiles = list(frame["canonical_smiles"])
    print(f"{len(smiles)} molecules, {len(set(groups))} scaffolds\n", flush=True)

    resolution = angle_resolution(smiles)
    resolution.to_csv(outdir / "angle_resolution.csv", index=False)
    print("distinct rotation angles produced, by role", flush=True)
    print(resolution.to_string(index=False), flush=True)
    print(flush=True)

    arms = build_arms(smiles)
    rows = []
    for name, (X, model) in arms.items():
        mean, sd, _ = _auc_over_seeds(X, y, groups, model)
        rows.append({"arm": name, "model": model, "n_features": X.shape[1],
                     "auc_mean": mean, "auc_sd": sd})
        print(f"  {name:48s} AUC={mean:.4f} ± {sd:.4f}", flush=True)

    # Paired comparisons on one shared fold seed, so both score vectors cover
    # the same held-out molecules.
    rng = np.random.default_rng(0)
    scores = {
        name: _out_of_fold(X, y, groups, FOLD_SEEDS[0], model)
        for name, (X, model) in arms.items()
    }

    print(f"\npaired bootstrap vs the published arm "
          f"(fold seed {FOLD_SEEDS[0]})", flush=True)
    for row in rows:
        name = row["arm"]
        if name == PUBLISHED_ARM:
            row.update(delta_vs_published=0.0, ci_low=0.0, ci_high=0.0,
                       p_value=1.0)
            continue
        delta, low, high, p = _paired_delta(
            y, scores[PUBLISHED_ARM], scores[name], rng)
        row.update(delta_vs_published=delta, ci_low=low, ci_high=high,
                   p_value=p)
        print(f"  {name:48s} Δ={delta:+.4f} [{low:+.4f}, {high:+.4f}]  "
              f"p={p:.3f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "role_angles.csv", index=False)
    print(f"\nwrote {outdir / 'role_angles.csv'}", flush=True)

    # The question the experiment exists to answer. A richer angle feeds the
    # circuit and its classical control by exactly the same amount, so an
    # improvement to the encoding shows up on both sides; only a change in
    # THIS quantity would mean the circuit had started to earn its place.
    print("\ndoes the circuit close the gap to its own input?", flush=True)
    gaps = []
    for label, circuit, control in (
        ("Pauling", PUBLISHED_ARM, PAULING_CONTROL),
        ("role", ROLE_CIRCUIT_ARM, ROLE_CONTROL),
    ):
        delta, low, high, p = _paired_delta(
            y, scores[circuit], scores[control], rng)
        verdict = "gap intact" if p < 0.05 else "indistinguishable"
        gaps.append({"rule": label, "circuit_arm": circuit,
                     "control_arm": control, "delta": delta,
                     "ci_low": low, "ci_high": high, "p_value": p,
                     "verdict": verdict})
        print(f"  {label:8s} angles: control − circuit = {delta:+.4f} "
              f"[{low:+.4f}, {high:+.4f}]  p={p:.3f}  {verdict}", flush=True)

    gap_table = pd.DataFrame(gaps)
    gap_table.to_csv(outdir / "role_angle_gaps.csv", index=False)
    print(f"wrote {outdir / 'role_angle_gaps.csv'}", flush=True)

    return table
