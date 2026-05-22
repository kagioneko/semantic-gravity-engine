import math

import pytest

from semantic_gravity_engine import SemanticGravityEngine


def test_gravity_prefers_recent_relevant_memory() -> None:
    engine = SemanticGravityEngine(threshold=0.0, decay_rate=0.5)
    engine.add_memory("old exact", [1.0, 0.0], base_mass=1.0, turn=0)
    engine.add_memory("fresh close", [0.9, 0.1], base_mass=1.0, turn=9)

    results = engine.calculate_gravity([1.0, 0.0], now=10)

    assert results[0].text == "old exact"
    assert {result.text for result in results} == {"old exact", "fresh close"}


def test_threshold_filters_weak_gravity() -> None:
    engine = SemanticGravityEngine(threshold=10_000.0)
    engine.add_memory("related", [1.0, 0.0], base_mass=1.0, turn=1)
    engine.add_memory("unrelated", [0.0, 1.0], base_mass=1.0, turn=1)

    results = engine.calculate_gravity([1.0, 0.0], now=1)

    assert [result.text for result in results] == ["related"]


def test_decay_changes_current_mass() -> None:
    engine = SemanticGravityEngine(threshold=0.0, decay_rate=0.25)
    engine.add_memory("memory", [1.0, 0.0], base_mass=4.0, turn=2)

    result = engine.calculate_gravity([1.0, 0.0], now=6)[0]

    assert result.age == 4
    assert result.current_mass == pytest.approx(4.0 * math.exp(-1.0))


def test_top_k_limits_results() -> None:
    engine = SemanticGravityEngine(threshold=0.0)
    engine.add_memory("a", [1.0, 0.0], turn=0)
    engine.add_memory("b", [0.8, 0.2], turn=0)
    engine.add_memory("c", [0.5, 0.5], turn=0)

    results = engine.calculate_gravity([1.0, 0.0], now=0, top_k=2)

    assert len(results) == 2
    assert [result.text for result in results] == ["a", "b"]


def test_save_and_load_round_trip(tmp_path) -> None:
    path = tmp_path / "sge.json"
    engine = SemanticGravityEngine(threshold=3.0, G=2.0, decay_rate=0.2)
    engine.add_memory("hello", [1.0, 2.0], base_mass=1.5, turn=7)

    engine.save(path)
    loaded = SemanticGravityEngine.load(path)

    assert loaded.threshold == 3.0
    assert loaded.G == 2.0
    assert loaded.decay_rate == 0.2
    assert loaded.memory_pool == engine.memory_pool


def test_rejects_mismatched_dimensions() -> None:
    engine = SemanticGravityEngine()
    engine.add_memory("bad shape", [1.0, 0.0])

    with pytest.raises(ValueError, match="shape"):
        engine.calculate_gravity([1.0, 0.0, 0.0], now=0)

