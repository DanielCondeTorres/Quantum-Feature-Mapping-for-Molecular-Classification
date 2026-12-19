"""Group permutation importance: the groups must tile the readout correctly."""

from __future__ import annotations

import numpy as np

from analysis_features.config import N_BACKBONE, N_QUBITS
from analysis_features.pharmacophore_embedding import SLOT_NAMES
from analysis_features.role_importance import ROLE_LABEL, qubit_groups

READOUT_WIDTH = N_QUBITS + N_QUBITS * (N_QUBITS - 1) // 2   # 12 + 66


def test_one_group_per_qubit_named_after_its_role():
    groups = qubit_groups()
    assert len(groups) == N_QUBITS
    for role in SLOT_NAMES:
        assert role in groups
    assert "summary q10" in groups and "summary q11" in groups


def test_each_group_holds_its_own_moment_and_every_pair_it_appears_in():
    groups = qubit_groups()
    for qubit, name in enumerate(list(SLOT_NAMES) + ["summary q10", "summary q11"]):
        columns = groups[name]
        # One single-qubit moment plus one pair with each of the other qubits.
        assert len(columns) == 1 + (N_QUBITS - 1)
        assert columns[0] == qubit
        assert len(set(columns)) == len(columns)


def test_the_groups_together_cover_the_whole_readout():
    covered = set()
    for columns in qubit_groups().values():
        covered.update(columns)
    assert covered == set(range(READOUT_WIDTH))


def test_groups_overlap_because_a_pair_moment_has_two_owners():
    groups = qubit_groups()
    total = sum(len(columns) for columns in groups.values())
    # Every single moment counted once, every pair counted twice.
    assert total == N_QUBITS + 2 * (N_QUBITS * (N_QUBITS - 1) // 2)


def test_every_group_has_a_human_readable_label():
    for name in qubit_groups():
        assert name in ROLE_LABEL
        assert ROLE_LABEL[name].startswith("q")


def test_backbone_roles_come_first_so_the_figure_can_colour_them():
    names = list(qubit_groups())
    assert names[:N_BACKBONE] == list(SLOT_NAMES)
    assert all(name.startswith("summary") for name in names[N_BACKBONE:])
