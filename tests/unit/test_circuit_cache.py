# SPDX-License-Identifier: AGPL-3.0-or-later

"""Circuit cache files are only used by the version that can read them."""

import json
from unittest.mock import MagicMock

import pytest

from bruno.model import CIRCUIT_CACHE_VERSION, Model, RefusalCircuit

CIRCUITS = [RefusalCircuit(layer_idx=1, head_idx=2, importance=0.5)]


@pytest.fixture
def model() -> Model:
    model = Model.__new__(Model)
    model.settings = MagicMock(model="org/tiny")
    return model


def test_saved_circuits_load_again(model, tmp_path):
    path = str(tmp_path / "circuits.json")
    model.save_circuits_to_cache(CIRCUITS, path)
    assert model.load_circuits_from_cache(path) == CIRCUITS


@pytest.mark.parametrize("version", [None, CIRCUIT_CACHE_VERSION - 1])
def test_circuits_of_older_versions_are_ignored(model, tmp_path, version):
    path = tmp_path / "circuits.json"
    model.save_circuits_to_cache(CIRCUITS, str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = version
    path.write_text(json.dumps(data), encoding="utf-8")
    assert model.load_circuits_from_cache(str(path)) is None
