"""
x_engine — Declarative curriculum pipeline engine.

A system for specifying, caching, and executing data processing
pipelines for ML training curricula.

Usage:
    from x_engine import Engine, default_registry

    engine = Engine()
    result = engine.run("curriculum.yaml")
"""

from x_engine.registry import Registry, default_registry
from x_engine.engine import Engine
from x_engine.manifest import Manifest
from x_engine.dag_builder import DAGBuilder, DAGNode
from x_engine.operations import BaseOp, StepResult
from x_engine.sources import BaseSource
from x_engine.cache import DiskCache, compute_cache_key, derive_seed

__all__ = [
    "Registry",
    "default_registry",
    "Engine",
    "Manifest",
    "DAGBuilder",
    "DAGNode",
    "BaseOp",
    "BaseSource",
    "StepResult",
    "DiskCache",
    "compute_cache_key",
    "derive_seed",
]
