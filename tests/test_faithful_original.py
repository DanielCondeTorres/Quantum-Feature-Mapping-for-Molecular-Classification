"""The authors' circuit, rebuilt here, against an independent Qiskit build.

The reference below is the gate sequence of ``qmse_hero_normal`` in the authors'
``Ablation_Study_ibm_kingston[8192_shots].ipynb``, written as Qiskit gates and
simulated by ``Statevector``. It shares no code with ``notebook_state``, which
uses this repository's own numpy gates.
"""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from rdkit import Chem

from analysis_features.embedding import embed, probabilities
from analysis_features.faithful_original import (
    NOTEBOOK_EN,
    notebook_features,
    notebook_state,
)

# Long enough for a tail, with bonds from backbone to tail, a Br (outside the
# authors' ten-element table) and a short molecule with no tail at all.
MOLECULES = [
    "CC(C)NCC(O)COc1cccc2ccccc12",          # propranolol: 19 heavy atoms
    "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1",    # diazepam
    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",           # caffeine
    "Brc1ccc(cc1)C(=O)NCCCCN",              # bromine, past the table
    "CCO",                                  # ethanol: no tail
]


def _qiskit_reference(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    qc = QuantumCircuit(12)
    atoms = list(mol.GetAtoms())
    backbone, tail = atoms[:10], atoms[10:]
    qubit_of = {a.GetIdx(): i for i, a in enumerate(backbone)}
    for a in backbone:
        qc.ry(0.1 * NOTEBOOK_EN.get(a.GetSymbol(), 1.0) ** 2, qubit_of[a.GetIdx()])
    if tail:
        even, odd = tail[0::2], tail[1::2]
        if even:
            qc.ry(0.05 * sum(NOTEBOOK_EN.get(a.GetSymbol(), 1.0) for a in even), 10)
        if odd:
            qc.ry(0.05 * sum(NOTEBOOK_EN.get(a.GetSymbol(), 1.0) for a in odd), 11)
    for b in mol.GetBonds():
        q1, q2 = qubit_of.get(b.GetBeginAtomIdx()), qubit_of.get(b.GetEndAtomIdx())
        phi = b.GetBondTypeAsDouble() / 2
        if q1 is not None and q2 is not None:
            qc.rxx(phi, q1, q2)
        elif q1 is not None:
            qc.rxx(phi, q1, 10)
            qc.rxx(phi, q1, 11)
        elif q2 is not None:
            qc.rxx(phi, q2, 10)
            qc.rxx(phi, q2, 11)
    return Statevector(qc).probabilities()


@pytest.mark.parametrize("smiles", MOLECULES)
def test_notebook_state_matches_an_independent_qiskit_build(smiles):
    ours = np.abs(notebook_state(smiles)) ** 2
    assert np.allclose(ours, _qiskit_reference(smiles), atol=1e-12)


def test_the_test_can_fail():
    # Break one gate in the reference and the comparison must notice.
    smiles = MOLECULES[0]
    wrong = _qiskit_reference(smiles)[::-1]
    assert not np.allclose(np.abs(notebook_state(smiles)) ** 2, wrong, atol=1e-6)


def test_coupling_only_one_summary_qubit_would_be_a_different_circuit():
    # The authors couple a backbone-tail bond to BOTH q10 and q11. Build the
    # one-qubit variant (q11 only, as the repo's `global` tail does) and check
    # the state really differs, so the test above is not blind to this choice.
    smiles = MOLECULES[0]
    mol = Chem.MolFromSmiles(smiles)
    qubit_of = {a.GetIdx(): i for i, a in enumerate(list(mol.GetAtoms())[:10])}
    assert any((b.GetBeginAtomIdx() in qubit_of) != (b.GetEndAtomIdx() in qubit_of)
               for b in mol.GetBonds()), "needs a backbone-tail bond"
    ours = embed(smiles, order="source", strip_salts=False, tail_mode="paper")
    q11_only = embed(smiles, order="source", strip_salts=False, tail_mode="global")
    assert not np.allclose(ours.features, q11_only.features)


def test_unlisted_elements_get_chi_one_not_their_pauling_value():
    # The authors' table has ten elements and defaults the rest to 1.0.
    assert "Br" not in NOTEBOOK_EN and "I" not in NOTEBOOK_EN and "P" not in NOTEBOOK_EN
    with_br = notebook_features("Brc1ccccc1")
    repo = embed("Brc1ccccc1", order="source", strip_salts=False,
                 tail_mode="paper").features
    assert not np.allclose(with_br, repo)      # the repo uses chi(Br) = 2.96


@pytest.mark.parametrize("smiles", MOLECULES[:3] + MOLECULES[4:])
def test_repo_paper_tail_equals_the_notebook_when_every_element_is_listed(smiles):
    repo = embed(smiles, order="source", strip_salts=False, tail_mode="paper").features
    assert np.allclose(repo, notebook_features(smiles), atol=1e-12)


def test_global_tail_is_a_different_circuit_from_the_authors():
    smiles = MOLECULES[0]
    theirs = embed(smiles, order="source", strip_salts=False, tail_mode="paper")
    ours = embed(smiles, order="source", strip_salts=False, tail_mode="global")
    assert not np.allclose(theirs.features, ours.features)


def test_cli_command_is_registered():
    from analysis_features.cli import build_parser

    args = build_parser().parse_args(["faithful-original"])
    assert callable(args.func)
