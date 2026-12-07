"""Tests for saving and loading configurations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ideasim.defaults import make_default_config
from ideasim.engine import simulate
from ideasim.io import load_config, save_config


@pytest.mark.parametrize("field", ["policy_influence", "autonomous_decay"])
def test_optional_environment_array_set_to_none_survives_a_roundtrip(
    tmp_path: Path, field: str
) -> None:
    config = make_default_config()
    config.t_end = 1810.0
    setattr(config.environment, field, None)
    save_config(config, tmp_path / "config.json")
    loaded = load_config(tmp_path / "config.json")
    assert getattr(loaded.environment, field) is None
    simulate(loaded)  # a 0-d array here used to crash the engine


def test_roundtrip_keeps_the_trajectory(tmp_path: Path) -> None:
    config = make_default_config()
    config.t_end = 1850.0
    save_config(config, tmp_path / "config.json")
    loaded = load_config(tmp_path / "config.json")
    a = np.array([s.shares for s in simulate(config).history])
    b = np.array([s.shares for s in simulate(loaded).history])
    assert np.allclose(a, b)
