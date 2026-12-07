"""Reduced models for evaluation: a ladder of rungs, each removing a mechanism.

A rung is a change to a configuration plus the fittable parameters it removes. A
removed mechanism's parameters cannot move the simulation, so they are taken out of
the free set rather than left for the optimiser to wander in. Two baselines that
simulate nothing, persistence and a linear trend, give the comparison every rung
has to beat.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ideasim.evaluation.dataset import ObservedDataset
from ideasim.evaluation.fitting import build_parameter_spec
from ideasim.evaluation.metrics import EvaluationMetrics, compute_metrics
from ideasim.types import SimulationConfig

_LATENT_PER_IDEOLOGY = (
    "latent_conversion",
    "latent_generation",
    "latent_decay",
    "martyrdom_coeff",
    # acts only through suppression, which feeds the latent equation
    "governance_threshold",
)
_INSTITUTIONAL_PER_IDEOLOGY = ("institutional_amp", "capture_threshold")


def _no_latent(config: SimulationConfig) -> None:
    for ideology in config.ideologies:
        ideology.latent_conversion = 0.0
    config.rho = 0.0


def _no_feedback(config: SimulationConfig) -> None:
    config.environment.policy_influence = None


def _no_institutional(config: SimulationConfig) -> None:
    for ideology in config.ideologies:
        ideology.institutional_amp = 0.0


@dataclass(frozen=True)
class Rung:
    """One reduced model: what it changes, and which parameters that removes."""

    name: str
    description: str
    changes: tuple[Callable[[SimulationConfig], None], ...]
    removes_latent: bool = False
    removes_institutional: bool = False


RUNGS: dict[str, Rung] = {
    r.name: r
    for r in (
        Rung("full", "every mechanism", ()),
        Rung(
            "no-latent",
            "latent_conversion = 0 and rho = 0: the reservoir no longer reaches the shares",
            (_no_latent,),
            removes_latent=True,
        ),
        Rung(
            "no-feedback",
            "policy_influence = None: the environment moves by decay and shocks only",
            (_no_feedback,),
        ),
        Rung(
            "no-institutional",
            "institutional_amp = 0",
            (_no_institutional,),
            removes_institutional=True,
        ),
        Rung(
            "replicator",
            "all three removed: fitness is W e + B x",
            (_no_latent, _no_feedback, _no_institutional),
            removes_latent=True,
            removes_institutional=True,
        ),
    )
}


def _rung(name: str) -> Rung:
    if name not in RUNGS:
        raise ValueError(f"unknown rung {name!r}; known: {list(RUNGS)}")
    return RUNGS[name]


def ablate(config: SimulationConfig, rung: str) -> SimulationConfig:
    """A deep copy of ``config`` with the rung's mechanism(s) removed."""
    spec = _rung(rung)
    out = copy.deepcopy(config)
    for change in spec.changes:
        change(out)
    return out


def _spec_names(config: SimulationConfig) -> list[str]:
    return [
        p.name
        for p in build_parameter_spec(
            config, include_initial_shares=True, include_initial_latent=True
        )
    ]


def removed_parameters(config: SimulationConfig, rung: str) -> list[str]:
    """Fittable parameter names (as in ``build_parameter_spec``) the rung removes."""
    spec = _rung(rung)
    names = [ideology.name for ideology in config.ideologies]
    removed: list[str] = []
    if spec.removes_latent:
        removed += [f"{n}.{p}" for n in names for p in _LATENT_PER_IDEOLOGY]
        removed += ["rho"] + [f"initial_latent.{n}" for n in names]
    if spec.removes_institutional:
        removed += [f"{n}.{p}" for n in names for p in _INSTITUTIONAL_PER_IDEOLOGY]
    order = _spec_names(config)
    return sorted(removed, key=order.index)


def free_parameters(
    config: SimulationConfig, rung: str, within: Sequence[str] | None = None
) -> list[str]:
    """The parameters left to fit on a rung, in spec order.

    Every spec parameter (initial shares and latent values included) minus those the
    rung removes; with ``within``, only those also named there. An unknown name in
    ``within`` raises ``ValueError``.
    """
    order = _spec_names(config)
    if within is not None:
        unknown = [n for n in within if n not in order]
        if unknown:
            raise ValueError(f"unknown parameter names: {unknown}")
    removed = set(removed_parameters(config, rung))
    keep = set(order) if within is None else set(within)
    return [n for n in order if n in keep and n not in removed]


def _forecast_metrics(
    val: ObservedDataset,
    ideology_names: list[str],
    forecast: Callable[[int, NDArray[np.float64]], NDArray[np.float64]],
    metadata: dict[str, str],
) -> EvaluationMetrics:
    val_years, val_shares = val.as_matrix(ideology_names)
    predicted = np.full_like(val_shares, np.nan)
    for i in range(len(ideology_names)):
        predicted[:, i] = forecast(i, val_years)
    return compute_metrics(
        observed_years=val_years,
        observed_shares=val_shares,
        simulated_years=val_years,
        simulated_shares=predicted,
        ideology_names=ideology_names,
        metadata=metadata,
    )


def persistence_metrics(
    train: ObservedDataset, val: ObservedDataset, ideology_names: list[str]
) -> EvaluationMetrics:
    """Validation metrics of forecasting each ideology's last observed training share.

    An ideology never observed in training gets no forecast and is left out.
    """
    _, shares = train.as_matrix(ideology_names)

    def forecast(i: int, val_years: NDArray[np.float64]) -> NDArray[np.float64]:
        seen = ~np.isnan(shares[:, i])
        value = shares[seen, i][-1] if seen.any() else np.nan
        return np.full(len(val_years), value, dtype=np.float64)

    return _forecast_metrics(val, ideology_names, forecast, {"baseline": "persistence"})


def linear_trend_metrics(
    train: ObservedDataset, val: ObservedDataset, ideology_names: list[str]
) -> EvaluationMetrics:
    """Validation metrics of a per-ideology least-squares line on the training years.

    The forecast is clipped to [0, 1]. With one training observation the line is
    flat (persistence); with none the ideology is left out.
    """
    years, shares = train.as_matrix(ideology_names)

    def forecast(i: int, val_years: NDArray[np.float64]) -> NDArray[np.float64]:
        seen = ~np.isnan(shares[:, i])
        if not seen.any():
            return np.full(len(val_years), np.nan, dtype=np.float64)
        if seen.sum() == 1:
            return np.full(len(val_years), shares[seen, i][0], dtype=np.float64)
        slope, intercept = np.polyfit(years[seen], shares[seen, i], 1)
        line = slope * val_years + intercept
        return np.asarray(np.clip(line, 0.0, 1.0), dtype=np.float64)

    return _forecast_metrics(
        val, ideology_names, forecast, {"baseline": "linear-trend"}
    )
