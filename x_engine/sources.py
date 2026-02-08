"""
Data source interfaces and built-in implementations.

A DataSource knows how to:
  1. Load data from an external backend (HuggingFace, S3, local file)
  2. Produce a fingerprint for cache key computation

Researchers add new backends by subclassing BaseSource and decorating
with @registry.register_source("name").
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict
import logging

from x_engine.registry import default_registry

logger = logging.getLogger(__name__)


@dataclass
class SourceMetadata:
    """Metadata produced when a source is loaded."""
    backend: str
    path: str
    num_rows: int
    fingerprint: str
    streaming: bool


class BaseSource(ABC):
    """
    Abstract base for all data sources.

    Contract:
      - load()        → returns a HuggingFace Dataset
      - fingerprint() → returns a string that changes iff the data changes
      - If the source can't guarantee a stable fingerprint, set
        is_deterministic = False
    """

    is_deterministic: bool = True

    @abstractmethod
    def load(self, config: Dict[str, Any]):
        """Load data from the backend. Returns HF Dataset."""
        ...

    @abstractmethod
    def fingerprint(self, config: Dict[str, Any]) -> str:
        """Unique string identifying this exact data version (for cache keys)."""
        ...


# ── Built-in implementations ────────────────────────────────────────


@default_registry.register_source("huggingface")
class HuggingFaceSource(BaseSource):
    """
    Config: path, split, revision, streaming, num_examples
    """

    is_deterministic = True

    def load(self, config: Dict[str, Any]):
        from datasets import load_dataset, Dataset

        streaming = config.get("streaming", False)
        num_examples = config.get("num_examples")
        logger.info(f"Loading HF dataset: {config['path']} (revision={config.get('revision', 'latest')})")

        if streaming and num_examples is not None:
            # Stream + take N + materialize to regular Dataset
            # Avoids downloading the full dataset while giving us a normal Dataset
            iterable = load_dataset(
                config["path"],
                split=config["split"],
                revision=config.get("revision"),
                streaming=True,
            )
            sample_list = list(iterable.take(num_examples))
            dataset = Dataset.from_list(sample_list)
        elif streaming:
            dataset = load_dataset(
                config["path"],
                split=config["split"],
                revision=config.get("revision"),
                streaming=True,
            )
        else:
            dataset = load_dataset(
                config["path"],
                split=config["split"],
                revision=config.get("revision"),
            )
            if num_examples is not None:
                dataset = dataset.select(range(min(num_examples, len(dataset))))

        return dataset

    def fingerprint(self, config: Dict[str, Any]) -> str:
        revision = config.get("revision", "latest")
        num_ex = config.get("num_examples", "all")
        return f"hf://{config['path']}@{revision}/{config['split']}[:{num_ex}]"


@default_registry.register_source("s3")
class S3Source(BaseSource):
    """
    Config: bucket, key, region
    """

    is_deterministic = True

    def load(self, config: Dict[str, Any]):
        logger.info(f"Loading from S3: s3://{config['bucket']}/{config['key']}")
        raise NotImplementedError("S3Source — implement with boto3")

    def fingerprint(self, config: Dict[str, Any]) -> str:
        return f"s3://{config['bucket']}/{config['key']}"


@default_registry.register_source("local")
class LocalFileSource(BaseSource):
    """
    Config: path, format
    """

    is_deterministic = True

    def load(self, config: Dict[str, Any]):
        from datasets import load_dataset
        logger.info(f"Loading local: {config['path']}")
        fmt = config.get("format")
        if fmt:
            return load_dataset(fmt, data_files=config["path"], split="train")
        return load_dataset(config["path"], split="train")

    def fingerprint(self, config: Dict[str, Any]) -> str:
        import os
        stat = os.stat(config["path"])
        return f"local://{config['path']}@mtime={stat.st_mtime}&size={stat.st_size}"
