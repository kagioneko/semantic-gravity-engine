from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class Memory:
    text: str
    vector: list[float]
    base_mass: float = 1.0
    turn: float = 0.0
    metadata: Optional[dict] = None


@dataclass(frozen=True)
class GravityResult:
    text: str
    gravity: float
    distance: float
    cosine_similarity: float
    current_mass: float
    age: float
    memory: Memory


class SemanticGravityEngine:
    def __init__(
        self,
        threshold: float = 0.5,
        G: float = 1.0,
        decay_rate: float = 0.1,
        epsilon: float = 1e-5,
        distance_power: float = 2.0,
    ) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if distance_power <= 0:
            raise ValueError("distance_power must be positive")

        self.threshold = threshold
        self.G = G
        self.decay_rate = decay_rate
        self.epsilon = epsilon
        self.distance_power = distance_power
        self.memory_pool: list[Memory] = []

    def add_memory(
        self,
        text: str,
        vector: Iterable[float],
        base_mass: float = 1.0,
        turn: float = 0.0,
        metadata: Optional[dict] = None,
    ) -> Memory:
        if base_mass < 0:
            raise ValueError("base_mass must be non-negative")

        normalized_vector = self._coerce_vector(vector).tolist()
        memory = Memory(
            text=text,
            vector=normalized_vector,
            base_mass=base_mass,
            turn=turn,
            metadata=metadata,
        )
        self.memory_pool.append(memory)
        return memory

    def calculate_gravity(
        self,
        query_vector: Iterable[float],
        *,
        now: float,
        query_mass: float = 100.0,
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> list[GravityResult]:
        if query_mass < 0:
            raise ValueError("query_mass must be non-negative")

        query = self._coerce_vector(query_vector)
        event_horizon = self.threshold if threshold is None else threshold
        results: list[GravityResult] = []

        for memory in self.memory_pool:
            memory_vector = self._coerce_vector(memory.vector)
            self._ensure_same_shape(query, memory_vector)

            cosine_similarity = self._cosine_similarity(query, memory_vector)
            distance = max(1.0 - cosine_similarity, self.epsilon)
            age = max(now - memory.turn, 0.0)
            current_mass = memory.base_mass * math.exp(-self.decay_rate * age)
            gravity = self.G * (query_mass * current_mass) / (
                distance**self.distance_power
            )

            if gravity >= event_horizon:
                results.append(
                    GravityResult(
                        text=memory.text,
                        gravity=gravity,
                        distance=distance,
                        cosine_similarity=cosine_similarity,
                        current_mass=current_mass,
                        age=age,
                        memory=memory,
                    )
                )

        results.sort(key=lambda result: result.gravity, reverse=True)
        if top_k is not None:
            return results[:top_k]
        return results

    def build_prompt(
        self,
        user_input: str,
        query_vector: Iterable[float],
        *,
        now: float,
        system_prompt: Optional[str] = None,
        query_mass: float = 100.0,
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> str:
        contexts = self.calculate_gravity(
            query_vector,
            now=now,
            query_mass=query_mass,
            threshold=threshold,
            top_k=top_k,
        )

        sections: list[str] = []
        if system_prompt:
            sections.append(system_prompt.strip())

        if contexts:
            memory_lines = [
                f"[{index}] Fg={item.gravity:.4f} r={item.distance:.4f}: {item.text}"
                for index, item in enumerate(contexts, start=1)
            ]
            sections.append("Relevant memory:\n" + "\n".join(memory_lines))

        sections.append("User input:\n" + user_input.strip())
        return "\n\n".join(sections)

    def save(self, path: str | Path) -> None:
        payload = {
            "config": {
                "threshold": self.threshold,
                "G": self.G,
                "decay_rate": self.decay_rate,
                "epsilon": self.epsilon,
                "distance_power": self.distance_power,
            },
            "memory_pool": [asdict(memory) for memory in self.memory_pool],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SemanticGravityEngine":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        engine = cls(**payload["config"])
        engine.memory_pool = [Memory(**item) for item in payload["memory_pool"]]
        return engine

    @staticmethod
    def _coerce_vector(vector: Iterable[float]) -> np.ndarray:
        array = np.asarray(list(vector), dtype=float)
        if array.ndim != 1:
            raise ValueError("vectors must be one-dimensional")
        if array.size == 0:
            raise ValueError("vectors must not be empty")
        if not np.all(np.isfinite(array)):
            raise ValueError("vectors must contain only finite numbers")
        return array

    @staticmethod
    def _ensure_same_shape(left: np.ndarray, right: np.ndarray) -> None:
        if left.shape != right.shape:
            raise ValueError(
                f"query vector shape {left.shape} does not match memory vector shape {right.shape}"
            )

    @staticmethod
    def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        left_norm = np.linalg.norm(left)
        right_norm = np.linalg.norm(right)
        if left_norm == 0 or right_norm == 0:
            return 0.0
        similarity = float(np.dot(left, right) / (left_norm * right_norm))
        return max(min(similarity, 1.0), -1.0)

