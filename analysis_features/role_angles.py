"""Per-role rotation angles: carry the chemistry that chose the atom.

The limitation this closes
--------------------------
PSE changes *which* atom occupies a qubit, but not the number written there.
The rotation stays theta = ALPHA * chi^2 with chi the Pauling
electronegativity, exactly as published. Across the 1955 curated molecules that
angle takes **ten distinct values**, and 93 % of occupied slots carry C, N or O
- three values. The richer per-atom chemistry used to *select* the role
(Crippen logP, per-atom TPSA, donor and acceptor patterns, aromatic system
size, graph centrality) is discarded the moment the slot is assigned.

This module carries it through instead. Each role's angle encodes **the
property that defines that role**, so the rotation on q1 is about donor
strength, the rotation on q3 is about lipophilicity, and so on:

    q0  basic amine         Gasteiger partial charge      basicity proxy
    q1  H-bond donor        per-atom TPSA                 donor strength
    q2  H-bond acceptor     per-atom TPSA                 acceptor strength
    q3  most lipophilic     Crippen logP contribution     lipophilicity
    q4  most polar          per-atom TPSA                 polarity
    q5  aromatic system 1   size of the fused system      ring-system extent
    q6  aromatic system 2   size of the fused system      ring-system extent
    q7  halogen             Pauling electronegativity     unchanged: it is the
                                                          defining property of
                                                          a halogen
    q8  acyl centre         Gasteiger partial charge      electrophilicity
    q9  topological centre  eccentricity / graph diameter elongation

Why TPSA is wrong for the acyl centre and Gasteiger is right: Ertl's per-atom
TPSA puts the contribution on the *oxygen*, so a carbonyl **carbon** scores
0.0 and the channel would be constant. The partial charge on that carbon is
what varies between a ketone, an ester, an amide and a sulfonyl.

Why q9 is relative, not absolute: the chosen atom's raw eccentricity grows with
the molecule, which would hand the map an explicit size channel - the very
thing the surrounding study criticises it for proxying. Dividing by the graph
diameter leaves a scale-free shape descriptor (how elongated the molecule is)
and keeps size out of it.

Nothing here is fitted
----------------------
Every range below is a fixed constant covering the chemically attainable span
of its property, taken from the parameter tables (Ertl 2000 for TPSA, Wildman &
Crippen 1999 for logP) and from standard chemistry, never from BBBP labels and
never from BBBP's own distribution. Clamping only saturates rare outliers. This
matters: the claim in the learning-curve experiment is that the encoding has no
parameters estimated from data, and a min-max normalisation over the dataset
would have quietly broken it.

Angles land in [ANGLE_LO, ANGLE_HI], which mirrors the span the Pauling rule
actually occupies (0.416 for boron to 1.584 for fluorine). The lower bound is
deliberately well above zero: an absent role leaves its qubit at 0.0, and a
present role must never be mistaken for an absent one.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, rdPartialCharges

from .atom_order import per_atom_tpsa
from .config import ALPHA, N_BACKBONE
from .elements import electronegativity

# The occupied band. An absent role is 0.0 and therefore distinguishable.
ANGLE_LO = 0.35
ANGLE_HI = 1.55

# property -> (low, high), fixed constants; see the module docstring.
PROPERTY_RANGE: dict[str, tuple[float, float]] = {
    "gasteiger": (-0.60, 0.45),      # organic partial charges
    "tpsa": (0.0, 30.0),             # Ertl per-atom contributions
    "crippen_logp": (-1.5, 1.0),     # Wildman-Crippen atomic contributions
    "aromatic_size": (5.0, 16.0),    # benzene to a four-ring fused system
    "electronegativity": (2.0, 4.0),  # Pauling, halogen span 2.66-3.98
    "relative_eccentricity": (0.4, 1.0),  # radius / diameter
}

# role -> the property that defines it.
ROLE_PROPERTY: dict[str, str] = {
    "basic_amine": "gasteiger",
    "hbond_donor": "tpsa",
    "hbond_acceptor": "tpsa",
    "lipophilic": "crippen_logp",
    "polar": "tpsa",
    "aromatic_1": "aromatic_size",
    "aromatic_2": "aromatic_size",
    "halogen": "electronegativity",
    "acyl_centre": "gasteiger",
    "topological_centre": "relative_eccentricity",
}

ANGLE_MODES = ("pauling", "role")


# ---------------------------------------------------------------------------
# Per-atom property tables
# ---------------------------------------------------------------------------

def _gasteiger(mol: Chem.Mol) -> dict[int, float]:
    """Partial charges. Computed on a copy so the caller's molecule is clean."""
    try:
        copy = Chem.Mol(mol)
        rdPartialCharges.ComputeGasteigerCharges(copy)
    except (RuntimeError, ValueError):
        return {}
    out = {}
    for atom in copy.GetAtoms():
        try:
            value = float(atom.GetDoubleProp("_GasteigerCharge"))
        except KeyError:
            continue
        # The iteration can diverge on exotic valences; drop those atoms rather
        # than letting a NaN propagate into a rotation angle.
        if np.isfinite(value):
            out[atom.GetIdx()] = value
    return out


def _crippen_logp(mol: Chem.Mol) -> dict[int, float]:
    try:
        contributions = rdMolDescriptors._CalcCrippenContribs(mol)
    except (AttributeError, RuntimeError, ValueError):
        return {}
    return {idx: float(value[0]) for idx, value in enumerate(contributions)}


def _aromatic_system_size(mol: Chem.Mol) -> dict[int, float]:
    """For each aromatic atom, the size of the fused system it belongs to."""
    rings = [
        set(ring) for ring in mol.GetRingInfo().AtomRings()
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
    ]
    systems: list[set[int]] = []
    for ring in rings:
        touching = [s for s in systems if s & ring]
        combined = set(ring)
        for piece in touching:
            combined |= piece
            systems.remove(piece)
        systems.append(combined)
    return {idx: float(len(system)) for system in systems for idx in system}


def _relative_eccentricity(mol: Chem.Mol) -> dict[int, float]:
    """Eccentricity divided by the graph diameter: elongation, not size."""
    from .embedding import heavy_atom_indices

    heavy = heavy_atom_indices(mol)
    if len(heavy) < 2:
        return {idx: 1.0 for idx in heavy}
    distances = Chem.GetDistanceMatrix(mol)
    eccentricity = {
        i: max(float(distances[i][j]) for j in heavy) for i in heavy
    }
    diameter = max(eccentricity.values())
    if diameter <= 0:
        return {idx: 1.0 for idx in heavy}
    return {i: value / diameter for i, value in eccentricity.items()}


def property_tables(mol: Chem.Mol) -> dict[str, dict[int, float]]:
    """Every per-atom table the role angles need, computed once per molecule."""
    return {
        "gasteiger": _gasteiger(mol),
        "tpsa": per_atom_tpsa(mol),
        "crippen_logp": _crippen_logp(mol),
        "aromatic_size": _aromatic_system_size(mol),
        "relative_eccentricity": _relative_eccentricity(mol),
        "electronegativity": {
            atom.GetIdx(): electronegativity(atom.GetSymbol())
            for atom in mol.GetAtoms()
        },
    }


# ---------------------------------------------------------------------------
# The angle
# ---------------------------------------------------------------------------

def scale(value: float, property_name: str) -> float:
    """Map a property value onto the occupied angle band, clamping outliers."""
    low, high = PROPERTY_RANGE[property_name]
    position = (float(value) - low) / (high - low)
    position = min(1.0, max(0.0, position))
    return ANGLE_LO + (ANGLE_HI - ANGLE_LO) * position


def role_angle(role: str, atom_index: int | None,
               tables: dict[str, dict[int, float]]) -> float:
    """The rotation for one role. An absent role leaves its qubit at |0>."""
    if atom_index is None:
        return 0.0
    property_name = ROLE_PROPERTY[role]
    table = tables[property_name]
    if atom_index not in table:
        # The property does not apply to this atom (a non-aromatic atom in an
        # aromatic slot cannot happen, but a diverged charge can). Fall back to
        # the middle of the band rather than to "absent", which would be a lie.
        return 0.5 * (ANGLE_LO + ANGLE_HI)
    return scale(table[atom_index], property_name)


def role_angles(mol: Chem.Mol, assignment: list[int | None],
                mode: str = "role") -> list[float]:
    """All ten backbone angles for an assignment, under the chosen rule.

    ``mode="pauling"`` reproduces the published rotation exactly, so the two
    encodings can be compared with nothing else changed.
    """
    from .pharmacophore_embedding import SLOT_NAMES

    if mode not in ANGLE_MODES:
        raise ValueError(f"unknown angle mode {mode!r}; use one of {ANGLE_MODES}")
    if len(assignment) != N_BACKBONE:
        raise ValueError(f"expected {N_BACKBONE} slots, got {len(assignment)}")

    if mode == "pauling":
        return [
            0.0 if idx is None
            else ALPHA * electronegativity(
                mol.GetAtomWithIdx(idx).GetSymbol()) ** 2
            for idx in assignment
        ]

    tables = property_tables(mol)
    return [
        role_angle(SLOT_NAMES[qubit], idx, tables)
        for qubit, idx in enumerate(assignment)
    ]
