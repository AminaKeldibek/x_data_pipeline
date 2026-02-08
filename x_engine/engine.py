"""
DAG Executor — walks the execution graph, manages cache, runs operations.

The Engine is the runtime. It:
  1. Takes a manifest path (or Manifest object)
  2. Uses DAGBuilder to plan execution order
  3. Walks the graph node by node (respecting parallel groups)
  4. For each node: check cache → hit: load / miss: execute + save
  5. Returns all datasets + a run report

The Engine does NOT define operations or sources — those live in the
Registry. This separation means you can swap execution strategies
(local, Temporal, distributed) without changing ops.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import logging
import time
import warnings

from x_engine.registry import Registry, default_registry
from x_engine.manifest import Manifest, StepConfig
from x_engine.dag_builder import DAGBuilder, DAGNode
from x_engine.cache import DiskCache, compute_cache_key, derive_seed
from x_engine.operations import StepResult

logger = logging.getLogger(__name__)


class Engine:
    """
    Executes a curriculum pipeline.

    Usage:
        engine = Engine()
        result = engine.run("curriculum.yaml")
        final_dataset = result["datasets"]["sort_difficulty"]
        run_report = result["report"]
    """

    def __init__(
        self,
        registry: Registry = default_registry,
        cache_dir: Optional[str] = None,
    ):
        self.registry = registry
        self._cache_dir = cache_dir
        self.cache: Optional[DiskCache] = None

    def run(self, manifest_path: str) -> Dict[str, Any]:
        """
        Execute the full pipeline.

        Returns:
            {
                "datasets":   {node_name: Dataset, ...},
                "report":     [StepResult, ...],
                "curriculum": CurriculumConfig or None,
            }
        """
        manifest = Manifest.from_yaml(manifest_path)
        return self.run_manifest(manifest)

    def run_manifest(self, manifest: Manifest) -> Dict[str, Any]:
        """Execute from an already-parsed Manifest (useful for testing)."""
        cache_dir = self._cache_dir or manifest.cache_dir
        self.cache = DiskCache(cache_dir)

        # ── Build execution plan ─────────────────────────────────
        dag = DAGBuilder(manifest)
        execution_order = dag.topological_sort()
        parallel_groups = dag.parallel_groups()

        logger.info(f"Pipeline: {len(execution_order)} nodes, {len(parallel_groups)} groups")
        for i, group in enumerate(parallel_groups):
            logger.info(f"  Group {i}: {group}")

        # ── Execute ──────────────────────────────────────────────
        datasets: Dict[str, Any] = {}
        cache_keys: Dict[str, str] = {}
        report: List[StepResult] = []

        for group in parallel_groups:
            # Within a group, nodes are independent → can run in parallel.
            # Production impl: concurrent.futures.ProcessPoolExecutor
            # Skeleton: sequential execution with parallel structure preserved.
            for node_name in group:
                node = dag.nodes[node_name]

                if node.node_type == "source":
                    ds, ck = self._execute_source(node)
                    datasets[node_name] = ds
                    cache_keys[node_name] = ck

                elif node.node_type == "step":
                    step_cfg: StepConfig = node.config
                    step_index = execution_order.index(node_name)
                    seed = derive_seed(manifest.seed, node_name, step_index)

                    # Resolve inputs
                    if isinstance(step_cfg.input, list):
                        input_data = [datasets[dep] for dep in step_cfg.input]
                        parent_key = "|".join(cache_keys[dep] for dep in step_cfg.input)
                    else:
                        input_data = datasets[step_cfg.input]
                        parent_key = cache_keys[step_cfg.input]

                    ds, ck, sr = self._execute_step(
                        node=node,
                        input_data=input_data,
                        parent_cache_key=parent_key,
                        seed=seed,
                        manifest=manifest,
                    )
                    datasets[node_name] = ds
                    cache_keys[node_name] = ck
                    report.append(sr)

        # ── Summary ──────────────────────────────────────────────
        total_time = sum(r.duration_seconds for r in report)
        cache_hits = sum(1 for r in report if r.cache_hit)
        logger.info(
            f"Pipeline complete: {len(report)} steps, "
            f"{cache_hits} cache hits, {total_time:.1f}s total"
        )

        return {
            "datasets": datasets,
            "report": report,
            "curriculum": manifest.curriculum,
        }

    # ── Source execution ─────────────────────────────────────────

    def _execute_source(self, node: DAGNode):
        """Load a data source, return (dataset, fingerprint)."""
        src_cfg = node.config
        source_cls = self.registry.get_source(src_cfg.backend)
        source = source_cls()

        t0 = time.time()
        dataset = source.load(src_cfg.params)
        fingerprint = source.fingerprint(src_cfg.params)
        duration = time.time() - t0

        logger.info(f"[SOURCE] {node.name}: loaded in {duration:.1f}s")

        return dataset, fingerprint

    # ── Step execution ───────────────────────────────────────────

    def _execute_step(
        self,
        node: DAGNode,
        input_data,
        parent_cache_key: str,
        seed: int,
        manifest: Manifest,
    ):
        """
        Execute one pipeline step with Merkle-chain caching.
        Returns (dataset, cache_key, StepResult).
        """
        step_cfg: StepConfig = node.config

        # Resolve op from registry
        op_cls = self.registry.get_op(step_cfg.op)
        op = op_cls()
        op.validate_params(step_cfg.params)

        # Compute Merkle cache key
        cache_key = compute_cache_key(
            parent_key=parent_cache_key,
            op_name=step_cfg.op,
            op_version=op.version,
            params=step_cfg.params,
            seed=seed,
        )

        # ── Cache hit ────────────────────────────────────────────
        if step_cfg.cache and self.cache.exists(cache_key):
            t0 = time.time()
            dataset = self.cache.load(cache_key)
            duration = time.time() - t0

            logger.info(f"[CACHE HIT] {node.name}: {len(dataset)} rows ({cache_key})")

            sr = StepResult(
                step_name=node.name, op_name=step_cfg.op,
                op_version=op.version, input_rows=-1,
                output_rows=len(dataset), params=step_cfg.params,
                cache_key=cache_key, cache_hit=True,
                duration_seconds=duration, is_deterministic=op.is_deterministic,
            )
            return dataset, cache_key, sr

        # ── Cache miss — execute ─────────────────────────────────
        if not op.is_deterministic:
            warnings.warn(
                f"Step '{node.name}' is non-deterministic (op='{step_cfg.op}'). "
                f"Results will be cached for reproducibility."
            )

        input_rows = (
            len(input_data) if not isinstance(input_data, list)
            else sum(len(d) for d in input_data)
        )

        # Resolve execution mode
        exec_override = step_cfg.execution or {}
        mode = exec_override.get("mode", manifest.execution.mode)
        num_workers = exec_override.get("num_workers", manifest.execution.num_workers)
        shard_size = manifest.execution.shard_size

        t0 = time.time()

        if mode == "parallel" and op.parallelizable and num_workers > 1:
            dataset = self._run_parallel(
                op, input_data, step_cfg.params, seed, num_workers, shard_size
            )
        else:
            dataset = op.run(input_data, step_cfg.params, seed=seed)

        duration = time.time() - t0
        output_rows = len(dataset)

        logger.info(
            f"[EXECUTED] {node.name}: {input_rows} → {output_rows} rows "
            f"in {duration:.1f}s"
        )

        # Save to cache
        if step_cfg.cache:
            self.cache.save(cache_key, dataset, metadata={
                "step_name": node.name,
                "op": step_cfg.op,
                "op_version": op.version,
                "params": step_cfg.params,
                "seed": seed,
                "input_rows": input_rows,
                "output_rows": output_rows,
                "duration_seconds": duration,
            })

        sr = StepResult(
            step_name=node.name, op_name=step_cfg.op,
            op_version=op.version, input_rows=input_rows,
            output_rows=output_rows, params=step_cfg.params,
            cache_key=cache_key, cache_hit=False,
            duration_seconds=duration, is_deterministic=op.is_deterministic,
        )
        return dataset, cache_key, sr

    # ── Parallel execution ───────────────────────────────────────

    def _run_parallel(self, op, dataset, params, seed, num_workers, shard_size):
        """
        Shard dataset → run op on each shard in parallel → concatenate.

        Production impl would use concurrent.futures.ProcessPoolExecutor.
        Per-shard caching could be added for fault tolerance on expensive ops.
        """
        from datasets import concatenate_datasets

        shards = self._shard_dataset(dataset, shard_size)
        logger.info(f"  Sharded into {len(shards)} chunks, {num_workers} workers")

        # TODO: Replace with ProcessPoolExecutor for true parallelism
        results = [op.run(shard, params, seed=seed) for shard in shards]

        return concatenate_datasets(results)

    @staticmethod
    def _shard_dataset(dataset, shard_size: int) -> list:
        """Split dataset into chunks of shard_size rows."""
        n = len(dataset)
        return [
            dataset.select(range(start, min(start + shard_size, n)))
            for start in range(0, n, shard_size)
        ]
