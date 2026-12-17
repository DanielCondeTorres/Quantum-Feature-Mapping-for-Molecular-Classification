"""The optional valence repair must be explicit, correct and evidence-backed."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_features.cleaning import clean_dataset
from analysis_features.config import DEFAULT_OUTDIR
from analysis_features.repair import repair_smiles
from analysis_features.standardize import canonical_smiles, parse

# The eleven structures BBBP writes with a four-valent nitrogen.
INVALID = [
    "O=N([O-])C1=C(CN=C1NCCSCc2ncccc2)Cc3ccccc3",
    "c1(nc(NC(N)=[NH2])sc1)CSCCNC(=[NH]C#N)NC",
    "Cc1nc(sc1)\\[NH]=C(\\N)N",
    "s1cc(CSCCN\\C(NC)=[NH]\\C#N)nc1\\[NH]=C(\\N)N",
    "c1c(c(ncc1)CSCCN\\C(=[NH]\\C#N)NCC)Br",
    "n1c(csc1\\[NH]=C(\\N)N)c1ccccc1",
    "n1c(csc1\\[NH]=C(\\N)N)c1cccc(c1)N",
    "n1c(csc1\\[NH]=C(\\N)N)c1cccc(c1)NC(C)=O",
    "n1c(csc1\\[NH]=C(\\N)N)c1cccc(c1)N\\C(NC)=[NH]\\C#N",
    "s1cc(nc1\\[NH]=C(\\N)N)C",
    "c1(cc(N\\C(=[NH]\\c2cccc(c2)CC)C)ccc1)CC",
]


@pytest.mark.parametrize("smiles", INVALID)
def test_every_invalid_structure_is_recovered(smiles: str) -> None:
    assert parse(smiles) is None, "fixture should be rejected before repair"
    result = repair_smiles(smiles)
    assert result.parsed is True
    assert result.changed is True
    assert result.reasons, "every repair must state its chemical reason"


def test_valid_smiles_is_left_untouched() -> None:
    result = repair_smiles("CC(C)NCC(O)COc1cccc2ccccc12")
    assert result.changed is False
    assert result.reasons == ()


def test_nitro_repair_restores_charge_separation() -> None:
    result = repair_smiles("O=N([O-])C1=C(CN=C1NCCSCc2ncccc2)Cc3ccccc3")
    assert "[N+](=O)([O-])" in result.repaired
    mol = parse(result.repaired)
    assert mol is not None
    charges = {atom.GetFormalCharge() for atom in mol.GetAtoms()}
    assert charges == {0, 1, -1}


def test_repairs_agree_with_structures_bbbp_already_lists() -> None:
    """Four repairs land on molecules the source also writes in a valid form.

    This is the evidence that the rules reconstruct the intended chemistry
    rather than merely producing something that parses.
    """
    clean = pd.read_csv(DEFAULT_OUTDIR / "BBBP_clean_full.csv")
    known = set(clean["canonical_smiles"])
    repaired = {
        canonical_smiles(parse(repair_smiles(s).repaired)) for s in INVALID
    }
    assert len(repaired & known) == 4


def test_repair_is_off_by_default_and_opt_in() -> None:
    frame = pd.DataFrame({"smiles": [INVALID[2], "CCO"], "p_np": [1, 0]})
    default = clean_dataset(frame)
    assert len(default.report.invalid_rows) == 1
    assert default.report.repaired_rows == []

    repaired = clean_dataset(frame, repair_valence=True)
    assert repaired.report.invalid_rows == []
    assert len(repaired.report.repaired_rows) == 1
    assert repaired.report.repaired_rows[0]["reasons"]
