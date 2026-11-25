"""Deterministic, namespace-stable NumPy seed utilities."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import numbers
from typing import Iterable

import numpy as np

SeedInput = int | np.integer | np.random.SeedSequence


def _normalize_entropy(seed: SeedInput) -> tuple[int, ...]:
    if isinstance(seed, np.random.SeedSequence):
        entropy = seed.entropy
        if isinstance(entropy, numbers.Integral):
            return (int(entropy),)
        return tuple(int(value) for value in entropy)
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError("seed must be an integer or numpy.random.SeedSequence")
    value = int(seed)
    if value < 0:
        raise ValueError("seed must be nonnegative")
    return (value,)


def _base_spawn_key(seed: SeedInput) -> tuple[int, ...]:
    if isinstance(seed, np.random.SeedSequence):
        return tuple(int(value) for value in seed.spawn_key)
    return ()


def _pool_size(seed: SeedInput) -> int:
    return int(seed.pool_size) if isinstance(seed, np.random.SeedSequence) else 4


def _namespace_words(namespace: Iterable[object]) -> tuple[int, ...]:
    payload = json.dumps(
        [str(token) for token in namespace],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return tuple(int(value) for value in np.frombuffer(digest[:16], dtype="<u4"))


def make_seed_sequence(seed: SeedInput, *namespace: object) -> np.random.SeedSequence:
    """Create a reproducible seed sequence independent of Python's hash seed.

    When ``seed`` is already a :class:`~numpy.random.SeedSequence`, its existing
    ``spawn_key`` and ``pool_size`` are retained.  The stable namespace words are
    appended, so distinct NumPy child streams do not collapse back to one root
    stream merely because they share the same entropy.
    """

    namespace_key = _namespace_words(namespace) if namespace else ()
    return np.random.SeedSequence(
        entropy=_normalize_entropy(seed),
        spawn_key=_base_spawn_key(seed) + namespace_key,
        pool_size=_pool_size(seed),
    )


def make_rng(seed: SeedInput, *namespace: object) -> np.random.Generator:
    """Create a NumPy generator for a stable named stream."""

    return np.random.default_rng(make_seed_sequence(seed, *namespace))


def derive_seed(seed: SeedInput, *namespace: object) -> int:
    """Derive a stable unsigned 64-bit integer seed for metadata or child tools."""

    sequence = make_seed_sequence(seed, *namespace)
    words = sequence.generate_state(2, dtype=np.uint32)
    return int(words[0]) | (int(words[1]) << 32)


def spawn_named_generators(
    seed: SeedInput,
    names: Iterable[str],
) -> dict[str, np.random.Generator]:
    """Create independent generators whose streams depend on names, not order."""

    names_tuple = tuple(names)
    if any(not isinstance(name, str) or not name for name in names_tuple):
        raise ValueError("generator names must be nonempty strings")
    if len(set(names_tuple)) != len(names_tuple):
        raise ValueError("generator names must be unique")
    return {name: make_rng(seed, "stream", name) for name in names_tuple}


@dataclass(frozen=True)
class SeedRecord:
    """Serializable record of a resolved deterministic stream."""

    root_entropy: tuple[int, ...]
    root_spawn_key: tuple[int, ...]
    pool_size: int
    namespace: tuple[str, ...]
    derived_seed: int

    def __post_init__(self) -> None:
        if any(value < 0 for value in self.root_entropy):
            raise ValueError("root_entropy entries must be nonnegative")
        if any(value < 0 for value in self.root_spawn_key):
            raise ValueError("root_spawn_key entries must be nonnegative")
        if self.pool_size <= 0:
            raise ValueError("pool_size must be positive")
        if self.derived_seed < 0 or self.derived_seed >= 2**64:
            raise ValueError("derived_seed must be an unsigned 64-bit integer")

    @classmethod
    def create(cls, seed: SeedInput, *namespace: object) -> "SeedRecord":
        return cls(
            root_entropy=_normalize_entropy(seed),
            root_spawn_key=_base_spawn_key(seed),
            pool_size=_pool_size(seed),
            namespace=tuple(str(token) for token in namespace),
            derived_seed=derive_seed(seed, *namespace),
        )

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "root_entropy": list(self.root_entropy),
            "root_spawn_key": list(self.root_spawn_key),
            "pool_size": self.pool_size,
            "namespace": list(self.namespace),
            "derived_seed": self.derived_seed,
        }
