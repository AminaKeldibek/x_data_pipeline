"""
DAG Builder — constructs and validates the execution graph from a manifest.

Responsibilities:
  1. Create a DAGNode for each source and pipeline step
  2. Validate all input references (no dangling refs)
  3. Detect cycles
  4. Compute topological execution order
  5. Group independent nodes for parallel execution

The DAG Builder does NOT execute anything — it produces a plan
that the Engine executes.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Set

from x_engine.manifest import Manifest, SourceConfig, StepConfig


@dataclass
class DAGNode:
    """One node in the execution graph (either a source or a step)."""
    name: str
    node_type: str                  # "source" or "step"
    config: Any                     # SourceConfig or StepConfig
    dependencies: List[str]         # node names this depends on
    cache_key: str = ""             # populated during execution


class DAGBuilder:
    """
    Builds an execution DAG from a parsed Manifest.

    Example DAG:
        sources:  [stories, wiki]         → depth 0 (run in parallel)
        steps:    [filter_scary]          → depth 1
        steps:    [llm_annotate]          → depth 2
        steps:    [clean, add_perplexity] → depth 3 (parallel if independent)
        steps:    [merge_sources]         → depth 4 (waits for both branches)
    """

    def __init__(self, manifest: Manifest):
        self.manifest = manifest
        self.nodes: Dict[str, DAGNode] = {}
        self._build()
        self._validate()

    def _build(self):
        """Create DAGNodes for all sources and steps."""
        # Sources have no dependencies
        for name, src_cfg in self.manifest.sources.items():
            self.nodes[name] = DAGNode(
                name=name,
                node_type="source",
                config=src_cfg,
                dependencies=[],
            )

        # Steps depend on their input(s)
        for step in self.manifest.steps:
            if isinstance(step.input, str):
                deps = [step.input]
            else:
                deps = list(step.input)

            self.nodes[step.name] = DAGNode(
                name=step.name,
                node_type="step",
                config=step,
                dependencies=deps,
            )

    def _validate(self):
        """Check that all references are valid and no cycles exist."""
        valid_names = set(self.nodes.keys())

        # Check all dependencies reference existing nodes
        for name, node in self.nodes.items():
            for dep in node.dependencies:
                if dep not in valid_names:
                    raise ValueError(
                        f"Step '{name}' references unknown input '{dep}'. "
                        f"Available nodes: {sorted(valid_names)}"
                    )

        # Check for duplicate names
        all_names = list(self.manifest.sources.keys()) + [s.name for s in self.manifest.steps]
        duplicates = [n for n in all_names if all_names.count(n) > 1]
        if duplicates:
            raise ValueError(f"Duplicate node names: {set(duplicates)}")

        # Cycle detection happens in topological_sort
        self.topological_sort()

    def topological_sort(self) -> List[str]:
        """
        Return node names in valid execution order.
        Dependencies come before dependents. Raises ValueError on cycles.
        """
        visited: Set[str] = set()
        in_stack: Set[str] = set()
        order: List[str] = []

        def dfs(name: str):
            if name in in_stack:
                raise ValueError(f"Cycle detected in DAG involving '{name}'")
            if name in visited:
                return

            in_stack.add(name)
            for dep in self.nodes[name].dependencies:
                dfs(dep)
            in_stack.remove(name)

            visited.add(name)
            order.append(name)

        for name in self.nodes:
            dfs(name)

        return order

    def parallel_groups(self) -> List[List[str]]:
        """
        Group nodes by depth — nodes at the same depth are independent
        and can execute in parallel.

        Returns list of groups in execution order. Within each group,
        nodes have no mutual dependencies.

        Example:
            Group 0: [stories, wiki]        ← both sources, no deps
            Group 1: [filter_a, filter_b]   ← independent branches
            Group 2: [merge]                ← depends on group 1
        """
        topo_order = self.topological_sort()
        depth: Dict[str, int] = {}

        for name in topo_order:
            deps = self.nodes[name].dependencies
            if not deps:
                depth[name] = 0
            else:
                depth[name] = max(depth[d] for d in deps) + 1

        groups: Dict[int, List[str]] = defaultdict(list)
        for name, d in depth.items():
            groups[d].append(name)

        return [groups[d] for d in sorted(groups.keys())]

    def get_terminal_nodes(self) -> List[str]:
        """
        Return nodes that no other node depends on (pipeline outputs).
        Useful for identifying the final datasets.
        """
        depended_on = set()
        for node in self.nodes.values():
            depended_on.update(node.dependencies)

        return [name for name in self.nodes if name not in depended_on]
