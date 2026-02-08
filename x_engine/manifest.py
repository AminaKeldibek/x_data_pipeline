"""
Manifest parser — reads YAML curriculum config into typed dataclasses.

The manifest has four sections:
  1. execution  — global settings (parallelism, sharding, streaming)
  2. sources    — where data comes from (HuggingFace, S3, local)
  3. pipeline   — DAG of processing steps (filter, annotate, sort, merge)
  4. curriculum  — how processed data is scheduled during training
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class ExecutionConfig:
    """Global execution settings."""
    mode: str = "parallel"          # parallel | sequential | streaming
    num_workers: int = 4
    shard_size: int = 50_000
    streaming: bool = False
    rate_limit_default: Optional[str] = None


@dataclass
class SourceConfig:
    """One data source declaration."""
    name: str
    backend: str                    # registered backend name ("huggingface", "s3", etc.)
    params: Dict[str, Any]         # backend-specific config (path, split, revision, ...)


@dataclass
class StepConfig:
    """One pipeline step declaration."""
    name: str
    op: str                         # registered operation name
    input: Any                      # str (single input) or list[str] (merge)
    params: Dict[str, Any] = field(default_factory=dict)
    cache: bool = True
    execution: Optional[Dict[str, Any]] = None  # per-step execution overrides


@dataclass
class CurriculumConfig:
    """Training curriculum schedule."""
    type: str                       # "multi_stage" or "continuous_mix"
    raw: Dict[str, Any]            # full curriculum section for downstream use


@dataclass
class Manifest:
    """
    Top-level parsed manifest.

    Constructed from YAML via Manifest.from_yaml(path).
    Provides typed access to all four sections.
    """
    seed: int
    cache_dir: str
    execution: ExecutionConfig
    sources: Dict[str, SourceConfig]
    steps: List[StepConfig]
    curriculum: Optional[CurriculumConfig]

    @classmethod
    def from_yaml(cls, path: str) -> Manifest:
        """Parse a YAML manifest file into a Manifest object."""
        with open(path) as f:
            raw = yaml.safe_load(f)

        return cls._from_dict(raw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Manifest:
        """Parse a manifest from a Python dict (useful for testing)."""
        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, raw: Dict[str, Any]) -> Manifest:
        # ── Execution config ─────────────────────────────────────
        exec_raw = raw.get("execution", {})
        execution = ExecutionConfig(
            mode=exec_raw.get("mode", "parallel"),
            num_workers=exec_raw.get("num_workers", 4),
            shard_size=exec_raw.get("shard_size", 50_000),
            streaming=exec_raw.get("streaming", False),
            rate_limit_default=exec_raw.get("rate_limit_default"),
        )

        # ── Sources ──────────────────────────────────────────────
        sources = {}
        for name, cfg in raw.get("sources", {}).items():
            cfg = dict(cfg)  # copy to avoid mutating original
            backend = cfg.pop("backend")
            sources[name] = SourceConfig(name=name, backend=backend, params=cfg)

        # ── Pipeline steps ───────────────────────────────────────
        steps = []
        for step_raw in raw.get("pipeline", []):
            steps.append(StepConfig(
                name=step_raw["name"],
                op=step_raw["op"],
                input=step_raw["input"],
                params=step_raw.get("params", {}),
                cache=step_raw.get("cache", True),
                execution=step_raw.get("execution"),
            ))

        # ── Curriculum ───────────────────────────────────────────
        curriculum = None
        if "curriculum" in raw:
            curriculum = CurriculumConfig(
                type=raw["curriculum"]["type"],
                raw=raw["curriculum"],
            )

        return cls(
            seed=raw.get("seed", 42),
            cache_dir=raw.get("cache_dir", ".cache"),
            execution=execution,
            sources=sources,
            steps=steps,
            curriculum=curriculum,
        )

    def get_step(self, name: str) -> Optional[StepConfig]:
        """Look up a step by name."""
        for step in self.steps:
            if step.name == name:
                return step
        return None

    def all_node_names(self) -> List[str]:
        """All source and step names (for validation)."""
        return list(self.sources.keys()) + [s.name for s in self.steps]
