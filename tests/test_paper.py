"""The paper pipeline: parameter extraction, arm bookkeeping and rendering."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from analysis_features.config import N_QUBITS
from analysis_features.connected_benchmark import QUBIT_PAIRS, circuit_parameters
from analysis_features.embedding import embed
from analysis_features.paper_experiments import ARMS, DIAGNOSTIC_ORDERS
from analysis_features.paper_figures import MAX_INCHES, _save, figure_method
from analysis_features.paper_style import FAMILY_COLOR, apply

SMILES = "CC(C)NCC(O)COc1cccc2ccccc12"


def test_circuit_parameters_match_the_readout_width() -> None:
    """78 numbers: twelve Ry angles and one summed Rxx angle per qubit pair."""
    vector = circuit_parameters(SMILES, "canonical")
    assert vector.shape == (N_QUBITS + len(QUBIT_PAIRS),) == (78,)
    assert np.isfinite(vector).all()


def test_circuit_parameters_reproduce_the_gate_angles() -> None:
    """The control must carry the circuit's own inputs, not a re-derivation."""
    result = embed(SMILES, order="canonical", strip_salts=True, tail_mode="global")
    vector = circuit_parameters(SMILES, "canonical")
    for info in result.qubits:
        assert vector[info.qubit] == pytest.approx(info.angle)
    assert vector[10] == pytest.approx(result.tail_angles[0])
    assert vector[11] == pytest.approx(result.tail_angles[1])

    expected: dict[tuple[int, int], float] = {}
    for left, right, theta in result.bond_gates:
        expected[(min(left, right), max(left, right))] = (
            expected.get((min(left, right), max(left, right)), 0.0) + theta
        )
    for position, pair in enumerate(QUBIT_PAIRS):
        assert vector[N_QUBITS + position] == pytest.approx(
            expected.get(pair, 0.0)
        )


def test_unbonded_pairs_contribute_zero() -> None:
    vector = circuit_parameters("CCO", "canonical")
    assert (vector[N_QUBITS:] == 0.0).sum() > 0


def test_arm_keys_are_unique_and_families_have_a_colour() -> None:
    keys = [arm.key for arm in ARMS]
    assert len(keys) == len(set(keys))
    for arm in ARMS:
        assert arm.family in FAMILY_COLOR
        assert arm.kind in {"quantum", "quantum-quotient", "classical"}
        assert arm.model in {"svm", "rf"}


def test_both_orders_of_the_control_are_present() -> None:
    """Figure 4 needs quantum, SVM-on-angles and RF-on-angles for each order."""
    keys = {arm.key for arm in ARMS}
    for order in ("canonical", "connected"):
        assert f"{order}_angles_svm" in keys
        assert f"{order}_angles_rf" in keys


def test_every_diagnostic_order_is_embeddable() -> None:
    for order in DIAGNOSTIC_ORDERS:
        result = embed(SMILES, order=order,
                       strip_salts=order != "source", tail_mode="global")
        assert result.features.shape == (78,)


def test_save_rejects_a_runaway_canvas(tmp_path) -> None:
    """A figure that balloons means an artist landed outside the axes."""
    apply()
    fig, axes = plt.subplots(figsize=(4, 3))
    # Data coordinates passed to transAxes is the classic cause.
    axes.text(0.5, 400, "far away", transform=axes.transAxes)
    with pytest.raises(ValueError, match="canvas grew"):
        _save(fig, tmp_path, "runaway")
    plt.close("all")


def test_method_figure_renders(tmp_path) -> None:
    apply()
    figure_method(tmp_path)
    assert (tmp_path / "fig1_method.png").exists()
    assert (tmp_path / "fig1_method.pdf").exists()


def test_save_accepts_a_normal_canvas(tmp_path) -> None:
    apply()
    fig, axes = plt.subplots(figsize=(4, 3))
    axes.plot([0, 1], [0, 1])
    _save(fig, tmp_path, "fine")
    assert (tmp_path / "fine.png").exists()
    assert max(fig.get_size_inches()) <= MAX_INCHES
