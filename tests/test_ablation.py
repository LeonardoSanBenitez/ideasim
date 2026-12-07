"""Tests for ideasim.evaluation.ablation: a ladder of reduced models and two baselines."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from ideasim.defaults import make_default_config
from ideasim.evaluation import ablation
from ideasim.evaluation.dataset import ObservedDataPoint, ObservedDataset
from ideasim.evaluation.fitting import build_parameter_spec
from ideasim.evaluation.recovery import deterministic_copy
from ideasim.types import SimulationConfig

NAMES = ["liberalism", "marxism", "traditionalism", "nationalism"]
LATENT_PARAMS = (
    "latent_conversion",
    "latent_generation",
    "latent_decay",
    "martyrdom_coeff",
    "governance_threshold",
)
INSTITUTIONAL_PARAMS = ("institutional_amp", "capture_threshold")


def base() -> SimulationConfig:
    config = deterministic_copy(make_default_config())
    config.t_end = 1900.0
    return config


def spec_names(config: SimulationConfig) -> list[str]:
    return [
        p.name
        for p in build_parameter_spec(
            config, include_initial_shares=True, include_initial_latent=True
        )
    ]


def shares(config: SimulationConfig) -> np.ndarray:
    from ideasim.engine import simulate

    return np.array([s.shares for s in simulate(config).history], dtype=np.float64)


# --- the rungs as data ------------------------------------------------------------


def test_rung_names_in_ladder_order() -> None:
    assert list(ablation.RUNGS) == [
        "full",
        "no-latent",
        "no-feedback",
        "no-institutional",
        "replicator",
    ]


def test_unknown_rung_raises() -> None:
    with pytest.raises(ValueError):
        ablation.ablate(base(), "no-such-rung")


def test_full_changes_nothing_and_copies() -> None:
    config = base()
    out = ablation.ablate(config, "full")
    assert out is not config
    assert repr(out) == repr(config)


def test_ablate_never_mutates_its_input() -> None:
    config = base()
    before = repr(config)
    for rung in ablation.RUNGS:
        ablation.ablate(config, rung)
    assert repr(config) == before


def test_no_latent_sets_exactly_gamma_and_rho() -> None:
    config = base()
    out = ablation.ablate(config, "no-latent")
    assert out.rho == 0.0
    for a, b in zip(config.ideologies, out.ideologies, strict=True):
        assert b.latent_conversion == 0.0
        b2 = copy.deepcopy(b)
        b2.latent_conversion = a.latent_conversion
        assert repr(b2) == repr(a)
    out.rho = config.rho
    for a, b in zip(config.ideologies, out.ideologies, strict=True):
        b.latent_conversion = a.latent_conversion
    assert repr(out) == repr(config)


def test_no_feedback_removes_policy_influence_only() -> None:
    config = base()
    assert config.environment.policy_influence is not None
    out = ablation.ablate(config, "no-feedback")
    assert out.environment.policy_influence is None
    out.environment.policy_influence = config.environment.policy_influence
    assert repr(out) == repr(config)


def test_no_institutional_sets_mu_only() -> None:
    config = base()
    out = ablation.ablate(config, "no-institutional")
    for a, b in zip(config.ideologies, out.ideologies, strict=True):
        assert b.institutional_amp == 0.0
        b.institutional_amp = a.institutional_amp
    assert repr(out) == repr(config)


def test_replicator_is_the_union() -> None:
    config = base()
    out = ablation.ablate(config, "replicator")
    assert out.rho == 0.0
    assert out.environment.policy_influence is None
    assert all(
        i.latent_conversion == 0.0 and i.institutional_amp == 0.0
        for i in out.ideologies
    )


# --- which parameters a rung removes -----------------------------------------------


def test_removed_parameters_per_rung() -> None:
    config = base()
    removed = {r: set(ablation.removed_parameters(config, r)) for r in ablation.RUNGS}
    latent = (
        {f"{n}.{p}" for n in NAMES for p in LATENT_PARAMS}
        | {"rho"}
        | {f"initial_latent.{n}" for n in NAMES}
    )
    inst = {f"{n}.{p}" for n in NAMES for p in INSTITUTIONAL_PARAMS}
    assert removed["full"] == set()
    assert removed["no-feedback"] == set()
    assert removed["no-latent"] == latent
    assert removed["no-institutional"] == inst
    assert removed["replicator"] == latent | inst


def test_removed_parameters_are_spec_names() -> None:
    config = base()
    names = set(spec_names(config))
    for rung in ablation.RUNGS:
        assert set(ablation.removed_parameters(config, rung)) <= names


def test_free_parameters_is_spec_minus_removed_in_spec_order() -> None:
    config = base()
    free = ablation.free_parameters(config, "no-institutional")
    expected = [
        n
        for n in spec_names(config)
        if n not in ablation.removed_parameters(config, "no-institutional")
    ]
    assert free == expected


def test_free_parameters_intersects_a_requested_set() -> None:
    config = base()
    shares_only = [f"initial_share.{n}" for n in NAMES]
    assert (
        ablation.free_parameters(config, "replicator", within=shares_only)
        == shares_only
    )
    assert ablation.free_parameters(
        config, "no-latent", within=["rho", "initial_share.marxism"]
    ) == ["initial_share.marxism"]


def test_free_parameters_within_unknown_name_raises() -> None:
    with pytest.raises(ValueError):
        ablation.free_parameters(base(), "full", within=["not.a.parameter"])


# --- a removed mechanism does not move the simulation -------------------------------


@pytest.mark.parametrize("rung", ["no-latent", "no-institutional"])
def test_removed_parameters_cannot_move_the_shares(rung: str) -> None:
    config = ablation.ablate(base(), rung)
    spec = {
        p.name: p
        for p in build_parameter_spec(
            config, include_initial_shares=True, include_initial_latent=True
        )
    }
    low, high = copy.deepcopy(config), copy.deepcopy(config)
    # the switches that ARE the ablation stay at 0; every other removed parameter moves
    switches = {
        "rho",
        *(f"{n}.latent_conversion" for n in NAMES),
        *(f"{n}.institutional_amp" for n in NAMES),
    }
    moved = [n for n in ablation.removed_parameters(config, rung) if n not in switches]
    assert len(moved) >= 4
    for name in moved:
        for target, value in ((low, spec[name].low), (high, spec[name].high)):
            if name == "rho":
                target.rho = value
            elif name.startswith("initial_latent."):
                target.initial_latent[NAMES.index(name.split(".")[1])] = value
            else:
                ideo, param = name.split(".")
                setattr(target.ideologies[NAMES.index(ideo)], param, value)
    assert np.allclose(shares(low), shares(high), atol=1e-12)
    # control: the same perturbation on the FULL model does move the shares
    full_low, full_high = copy.deepcopy(base()), copy.deepcopy(base())
    for ideo_low, ideo_high in zip(
        full_low.ideologies, full_high.ideologies, strict=True
    ):
        ideo_low.institutional_amp, ideo_high.institutional_amp = 0.01, 1.0
        ideo_low.latent_conversion, ideo_high.latent_conversion = 0.001, 0.5
    assert not np.allclose(shares(full_low), shares(full_high), atol=1e-6)


# --- baselines --------------------------------------------------------------------


def dataset(rows: dict[int, list[float | None]]) -> ObservedDataset:
    obs = [
        ObservedDataPoint(year=float(y), ideology=n, share=v)
        for y, vals in rows.items()
        for n, v in zip(NAMES, vals, strict=True)
        if v is not None
    ]
    return ObservedDataset(
        name="t", description="", ideology_names=NAMES, observations=obs
    )


def test_persistence_uses_last_training_value_per_ideology() -> None:
    train = dataset({1900: [0.1, 0.2, 0.3, 0.4], 1910: [0.2, None, 0.5, 0.3]})
    val = dataset({1920: [0.3, 0.2, 0.5, 0.0], 1930: [0.1, 0.4, 0.5, 0.0]})
    m = ablation.persistence_metrics(train, val, NAMES)
    # forecasts: lib 0.2, marx 0.2 (last non-missing), trad 0.5, nat 0.3
    errs = np.array([0.1, 0.0, 0.0, -0.3, -0.1, 0.2, 0.0, -0.3])
    assert m.mse == pytest.approx(float(np.mean(errs**2)))
    assert m.n_observations == 8


def test_linear_trend_extrapolates_and_clips() -> None:
    train = dataset({1900: [0.1, 0.5, 0.5, 0.2], 1910: [0.2, 0.3, 0.5, 0.2]})
    val = dataset({1920: [0.3, 0.1, 0.5, 0.2], 1930: [0.4, 0.0, 0.5, 0.2]})
    m = ablation.linear_trend_metrics(train, val, NAMES)
    # lib exact line (0.3, 0.4); marx line gives 0.1, then -0.1 clipped to 0.0: exact too
    assert m.mse == pytest.approx(0.0, abs=1e-12)


def test_linear_trend_with_one_training_point_is_persistence() -> None:
    train = dataset({1900: [0.1, 0.2, 0.3, 0.4]})
    val = dataset({1920: [0.2, 0.2, 0.3, 0.3]})
    trend = ablation.linear_trend_metrics(train, val, NAMES)
    persist = ablation.persistence_metrics(train, val, NAMES)
    assert trend.mse == pytest.approx(persist.mse)


def test_baselines_ignore_an_ideology_never_observed_in_training() -> None:
    train = dataset({1900: [0.5, 0.5, None, None], 1910: [0.5, 0.5, None, None]})
    val = dataset({1920: [0.5, 0.5, 0.2, 0.1]})
    m = ablation.persistence_metrics(train, val, NAMES)
    assert m.n_observations == 2
    assert m.mse == pytest.approx(0.0)


# --- run_evaluation passes the free set through --------------------------------------


class _StopFit(Exception):
    def __init__(self, kwargs: dict[str, object]) -> None:
        super().__init__("stub")
        self.kwargs = kwargs


@pytest.mark.parametrize("free", [None, ["initial_share.liberalism", "rho"]])
def test_run_evaluation_passes_free_to_the_fitter(
    monkeypatch: pytest.MonkeyPatch, free: list[str] | None
) -> None:
    from ideasim.evaluation import runner

    def stub(**kwargs: object) -> object:
        raise _StopFit(kwargs)

    monkeypatch.setattr(runner, "fit_parameters", stub)
    data = dataset({y: [0.25, 0.25, 0.25, 0.25] for y in range(1900, 2001, 10)})
    with pytest.raises(_StopFit) as caught:
        runner.run_evaluation(base(), data, n_folds=1, free=free)
    assert caught.value.kwargs["free"] == free
