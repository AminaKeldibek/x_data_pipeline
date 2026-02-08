"""
Central registry for data sources and operations.

Sources and ops register themselves via decorators. The engine looks them
up by name at execution time. This decouples the manifest (YAML) from
concrete implementations — researchers can add new ops without touching
the engine.
"""

from __future__ import annotations
from typing import Dict, Type


class Registry:
    """
    Maps string names (from YAML manifest) to source/op classes.

    Usage:
        registry = Registry()

        @registry.register_source("huggingface")
        class HuggingFaceSource(BaseSource): ...

        @registry.register_op("filter_keywords")
        class KeywordFilter(BaseOp): ...

        # At execution time:
        source_cls = registry.get_source("huggingface")
        op_cls = registry.get_op("filter_keywords")
    """

    def __init__(self):
        self._sources: Dict[str, Type] = {}
        self._ops: Dict[str, Type] = {}

    # ── Source registration ──────────────────────────────────────────

    def register_source(self, name: str):
        """Decorator to register a DataSource class under a given name."""
        def decorator(cls):
            if name in self._sources:
                raise ValueError(
                    f"Source '{name}' already registered "
                    f"({self._sources[name].__name__}). "
                    f"Cannot register {cls.__name__}."
                )
            self._sources[name] = cls
            return cls
        return decorator

    def get_source(self, name: str) -> Type:
        if name not in self._sources:
            available = ", ".join(self._sources.keys()) or "(none)"
            raise KeyError(f"Unknown source backend '{name}'. Available: {available}")
        return self._sources[name]

    def list_sources(self) -> Dict[str, Type]:
        return dict(self._sources)

    # ── Operation registration ───────────────────────────────────────

    def register_op(self, name: str):
        """Decorator to register an Operation class under a given name."""
        def decorator(cls):
            if name in self._ops:
                raise ValueError(
                    f"Op '{name}' already registered "
                    f"({self._ops[name].__name__}). "
                    f"Cannot register {cls.__name__}."
                )
            self._ops[name] = cls
            return cls
        return decorator

    def get_op(self, name: str) -> Type:
        if name not in self._ops:
            available = ", ".join(self._ops.keys()) or "(none)"
            raise KeyError(f"Unknown operation '{name}'. Available: {available}")
        return self._ops[name]

    def list_ops(self) -> Dict[str, Type]:
        return dict(self._ops)


# Global default registry instance.
default_registry = Registry()
