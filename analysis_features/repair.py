"""Optional, explicit repair of systematically malformed source SMILES.

BBBP rejects eleven structures, and every one fails for the same reason: a
nitrogen written with explicit valence four. They are not random corruption.
Ten are H2-receptor antagonists and related guanidines (the cimetidine family
and 2-guanidinothiazoles) in which the imine nitrogen carries a spurious
explicit hydrogen, ``[NH]=C``; one is a nitro group written as ``O=N([O-])``
instead of ``[N+](=O)[O-]``.

Dropping them is therefore not random attrition: it removes one pharmacological
class, which is exactly the kind of systematic gap a reviewer will ask about.

Repairing a valence error is still a chemical edit, not a parsing step, so this
module is **off by default**. When it is enabled every substitution is recorded
per molecule, so the edit is auditable rather than silent.

Evidence that the rules are right rather than convenient: four of the eleven
repaired structures canonicalise onto molecules that BBBP *also* lists in a
valid form, with the same label each time. The repair reconstructs a structure
the source already agrees on, independently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdkit import Chem

from .standardize import parse

# Each rule: pattern, replacement, and the chemical reason it is justified.
# Order matters: the nitro rule runs before the hydrogen rules.
REPAIR_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"O=N\(\[O-\]\)"),
        "[N+](=O)([O-])",
        "nitro group written without the formal charge separation",
    ),
    (
        re.compile(r"\[NH2?\](?==)"),
        "N",
        "imine nitrogen carrying a spurious explicit hydrogen",
    ),
    (
        re.compile(r"(?<==)\[NH2?\]"),
        "N",
        "imine nitrogen carrying a spurious explicit hydrogen",
    ),
)


@dataclass(frozen=True)
class RepairResult:
    """One repair attempt, successful or not."""

    original: str
    repaired: str
    reasons: tuple[str, ...]
    parsed: bool

    @property
    def changed(self) -> bool:
        return self.repaired != self.original


def repair_smiles(smiles: str) -> RepairResult:
    """Apply every rule, then report whether RDKit now accepts the string."""
    text = str(smiles)
    reasons: list[str] = []
    for pattern, replacement, reason in REPAIR_RULES:
        text, count = pattern.subn(replacement, text)
        if count:
            reasons.append(f"{reason} (x{count})")
    mol = parse(text) if text != str(smiles) else None
    return RepairResult(
        original=str(smiles),
        repaired=text,
        reasons=tuple(reasons),
        parsed=mol is not None,
    )


def repair_mol(smiles: str) -> Chem.Mol | None:
    """Return the repaired molecule, or ``None`` if it still does not parse."""
    result = repair_smiles(smiles)
    return parse(result.repaired) if result.parsed else None
