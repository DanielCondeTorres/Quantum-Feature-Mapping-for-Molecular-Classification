"""Label conflicts and duplicates resolved at the chosen chemical-identity level.

BBBP lists theophylline twice, as its two N-H tautomers, with opposite labels.
Canonical SMILES treat the two strings as different structures, so both rows
survive the default pipeline and the contradiction stays in the training set.
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_features.cleaning import clean_dataset

THEOPHYLLINE_A = "Cn1c(=O)c2[nH]cnc2n(C)c1=O"
THEOPHYLLINE_B = "Cn1c(=O)c2nc[nH]c2n(C)c1=O"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"smiles": [THEOPHYLLINE_A, THEOPHYLLINE_B, "CCO"], "p_np": [0, 1, 1]}
    )


def test_canonical_level_keeps_both_tautomers() -> None:
    """The published setting: the contradiction survives, flagged only."""
    result = clean_dataset(_frame())
    assert result.report.conflicting_rows == 0
    assert result.report.final_rows == 3
    assert int(result.clean["tautomer_label_conflict"].sum()) == 2


def test_tautomer_level_excludes_the_contradiction() -> None:
    result = clean_dataset(_frame(), conflict_level="tautomer")
    assert result.report.conflicting_rows == 2
    assert result.report.final_rows == 1
    assert list(result.clean["canonical_smiles"]) == ["CCO"]


def test_identity_level_is_recorded_for_the_methods_section() -> None:
    for level in ("canonical", "stereo", "tautomer"):
        report = clean_dataset(_frame(), conflict_level=level).report
        assert report.conflict_level == level
        assert report.settings()["conflict_level"] == level
        assert f"identity level: {level}" in "\n".join(report.log_lines())


def test_unknown_identity_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="conflict_level"):
        clean_dataset(_frame(), conflict_level="exact")


def test_same_label_tautomers_are_deduplicated_not_excluded() -> None:
    frame = pd.DataFrame(
        {"smiles": [THEOPHYLLINE_A, THEOPHYLLINE_B], "p_np": [1, 1]}
    )
    result = clean_dataset(frame, conflict_level="tautomer")
    assert result.report.conflicting_rows == 0
    assert result.report.duplicates_removed == 1
    assert result.report.final_rows == 1
