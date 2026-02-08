"""
Operation interfaces and built-in implementations.

An Operation is a pure transform: Dataset → Dataset.
Operations do NOT manage caching — the engine handles that.

Each op declares:
  - version: str           — bump when implementation changes (invalidates cache)
  - is_deterministic: bool — False for LLM calls, etc.
  - parallelizable: bool   — can the engine shard data across workers?

Researchers add new ops via @registry.register_op("name").
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import logging

from x_engine.registry import default_registry

logger = logging.getLogger(__name__)


@dataclass
class StepResult:
    """Metadata produced by a single pipeline step execution."""
    step_name: str
    op_name: str
    op_version: str
    input_rows: int
    output_rows: int
    params: Dict[str, Any]
    cache_key: str
    cache_hit: bool
    duration_seconds: float
    is_deterministic: bool
    warnings: List[str] = field(default_factory=list)


class BaseOp(ABC):
    """
    Abstract base for all pipeline operations.

    Contract:
      - run() is a pure function: same (input + params + seed) → same output
      - run() must NOT have side effects
      - Use the provided seed for any randomness, never bare random calls
      - If determinism can't be guaranteed, set is_deterministic = False
    """

    version: str = "1.0"
    is_deterministic: bool = True
    parallelizable: bool = True

    @abstractmethod
    def run(self, dataset, params: Dict[str, Any], seed: Optional[int] = None):
        """Execute the operation. Returns transformed dataset."""
        ...

    def validate_params(self, params: Dict[str, Any]) -> None:
        """Validate params before execution. Override in subclasses."""
        pass


# ── Built-in operations ──────────────────────────────────────────────


@default_registry.register_op("filter_keywords")
class KeywordFilter(BaseOp):
    """
    Filter rows by keyword presence in a text column.
    Params: column, keywords, threshold (default 1), mode (exclude|include)
    """
    version = "1.0"
    is_deterministic = True
    parallelizable = True

    def run(self, dataset, params, seed=None):
        column = params["column"]
        keywords = [kw.lower() for kw in params["keywords"]]
        threshold = params.get("threshold", 1)
        mode = params.get("mode", "exclude")

        def matches(text):
            lowered = text.lower()
            return sum(1 for kw in keywords if kw in lowered) >= threshold

        if mode == "exclude":
            return dataset.filter(lambda row: not matches(row[column]))
        return dataset.filter(lambda row: matches(row[column]))

    def validate_params(self, params):
        if "column" not in params:
            raise ValueError("filter_keywords requires 'column'")
        if "keywords" not in params or not params["keywords"]:
            raise ValueError("filter_keywords requires non-empty 'keywords'")


@default_registry.register_op("filter_range")
class RangeFilter(BaseOp):
    """
    Keep rows where a numeric column is within [min, max].
    Params: column, min (optional), max (optional)
    """
    version = "1.0"
    is_deterministic = True
    parallelizable = True

    def run(self, dataset, params, seed=None):
        column = params["column"]
        min_val = params.get("min")
        max_val = params.get("max")

        def in_range(row):
            val = row[column]
            if min_val is not None and val < min_val:
                return False
            if max_val is not None and val > max_val:
                return False
            return True

        return dataset.filter(in_range)


@default_registry.register_op("filter_column")
class ColumnValueFilter(BaseOp):
    """
    Keep rows where column == value.
    Params: column, value
    """
    version = "1.0"
    is_deterministic = True
    parallelizable = True

    def run(self, dataset, params, seed=None):
        column = params["column"]
        value = params["value"]
        return dataset.filter(lambda row: row[column] == value)


@default_registry.register_op("sort")
class SortOp(BaseOp):
    """
    Sort dataset by a column.
    Params: column, ascending (default True)
    """
    version = "1.0"
    is_deterministic = True
    parallelizable = False      # requires global ordering

    def run(self, dataset, params, seed=None):
        import numpy as np
        column = params["column"]
        ascending = params.get("ascending", True)
        indices = np.argsort(dataset[column])
        if not ascending:
            indices = indices[::-1]
        return dataset.select(indices)


@default_registry.register_op("merge")
class MergeOp(BaseOp):
    """
    Merge multiple datasets. Input is a list of datasets.
    Params: strategy (concatenate|interleave), weights (for interleave)
    """
    version = "1.0"
    is_deterministic = True
    parallelizable = False

    def run(self, dataset, params, seed=None):
        from datasets import concatenate_datasets, interleave_datasets
        strategy = params.get("strategy", "concatenate")
        if strategy == "concatenate":
            return concatenate_datasets(dataset)
        elif strategy == "interleave":
            return interleave_datasets(dataset, probabilities=params.get("weights"), seed=seed)
        raise ValueError(f"Unknown merge strategy: {strategy}")


@default_registry.register_op("llm_annotate")
class LLMAnnotateOp(BaseOp):
    """
    Annotate rows via LLM API call. Non-deterministic.
    Params: model, prompt (with {column} placeholders), output_column, temperature
    """
    version = "1.0"
    is_deterministic = False
    parallelizable = True       # each row is an independent API call

    def run(self, dataset, params, seed=None):
        logger.warning("LLM annotation is non-deterministic. Results cached for reproducibility.")
        raise NotImplementedError("Implement with your preferred LLM SDK")

    def validate_params(self, params):
        for key in ("model", "prompt", "output_column"):
            if key not in params:
                raise ValueError(f"llm_annotate requires '{key}'")


@default_registry.register_op("llm_classify_scary")
class LLMClassifyScaryOp(BaseOp):
    """
    Two-stage scary story classifier inspired by DeepIgnorance (EleutherAI).

    Stage 1 (keyword blocklist) is handled by filter_keywords op upstream.
    This op is Stage 2: a model-based classifier for stories that passed
    the keyword filter but might still be scary (or for reducing false
    positives from the keyword filter).

    Uses a zero-shot classification pipeline from HuggingFace transformers
    as a local stand-in for an LLM API call. In production, swap for a
    real LLM call (GPT-4o-mini, Claude, etc.) or a fine-tuned classifier.

    Params:
        column: str              — text column to classify
        output_column: str       — column to store label ("scary" / "not_scary")
        score_column: str        — column to store confidence score (optional)
        model: str               — HF model for zero-shot classification
                                   (default: "facebook/bart-large-mnli")
        scary_label: str         — positive label (default: "scary, frightening, horror")
        safe_label: str          — negative label (default: "safe, cheerful, wholesome")
        threshold: float         — score above which a story is classified scary (default: 0.5)
        mode: str                — "dummy" uses heuristic scoring (no model download),
                                   "zero_shot" uses HF zero-shot pipeline
    """

    version = "1.1"
    is_deterministic = True      # deterministic for dummy mode; zero_shot is ~deterministic
    parallelizable = True

    # Expanded scary indicators: context patterns beyond simple keywords.
    # These capture scary *themes* and *narrative patterns* that single
    # keywords miss (e.g., "the room went dark and cold" is scary but
    # doesn't contain "monster").
    SCARY_PHRASES = [
        "ran away screaming", "couldn't stop shaking", "heard a noise",
        "something was watching", "all alone in the dark", "never seen again",
        "blood dripped", "eyes glowed", "sharp teeth", "a shadow moved",
        "heart was pounding", "too afraid to", "no one came to help",
        "woke up screaming", "it was coming closer", "locked the door",
        "strange noise", "couldn't breathe", "cold sweat",
        "disappeared without a trace", "no way out", "trapped inside",
    ]

    SCARY_THEMES = [
        "death", "dying", "dark forest", "abandoned", "grave", "cemetery",
        "dungeon", "skull", "bone", "corpse", "coffin", "tomb",
        "shadow creature", "dark figure", "glowing eyes", "claw", "fang",
        "cursed", "possession", "trapped", "chase", "hunted",
    ]

    SAFE_INDICATORS = [
        "laughed", "smiled", "hugged", "played together", "happy ending",
        "sunshine", "friends", "birthday", "love", "kind", "wonderful",
        "beautiful day", "ice cream", "puppy", "kitten", "garden",
    ]

    def run(self, dataset, params, seed=None):
        mode = params.get("mode", "dummy")
        column = params["column"]
        output_column = params.get("output_column", "is_scary")
        score_column = params.get("score_column", "scary_score")

        if mode == "zero_shot":
            return self._run_zero_shot(dataset, params)

        # Dummy mode: heuristic scoring
        logger.info("Running dummy LLM scary classifier (heuristic mode)")

        threshold = params.get("threshold", 0.4)

        def classify(row):
            text = row[column].lower()

            # Score: accumulate evidence for scary vs safe
            scary_score = 0.0

            # Check scary phrases (strong signal)
            phrase_hits = sum(1 for p in self.SCARY_PHRASES if p in text)
            scary_score += phrase_hits * 0.25

            # Check scary themes
            theme_hits = sum(1 for t in self.SCARY_THEMES if t in text)
            scary_score += theme_hits * 0.15

            # Check safe indicators (reduce score)
            safe_hits = sum(1 for s in self.SAFE_INDICATORS if s in text)
            scary_score -= safe_hits * 0.1

            # Clamp to [0, 1]
            scary_score = max(0.0, min(1.0, scary_score))

            label = "scary" if scary_score >= threshold else "not_scary"
            return {output_column: label, score_column: round(scary_score, 3)}

        return dataset.map(classify)

    def _run_zero_shot(self, dataset, params):
        """Use HuggingFace zero-shot classification pipeline."""
        from transformers import pipeline

        column = params["column"]
        output_column = params.get("output_column", "is_scary")
        score_column = params.get("score_column", "scary_score")
        model_name = params.get("model", "facebook/bart-large-mnli")
        scary_label = params.get("scary_label", "scary, frightening, horror")
        safe_label = params.get("safe_label", "safe, cheerful, wholesome")
        threshold = params.get("threshold", 0.5)

        logger.info(f"Loading zero-shot classifier: {model_name}")
        classifier = pipeline("zero-shot-classification", model=model_name)

        candidate_labels = [scary_label, safe_label]

        def classify_batch(examples):
            results = classifier(
                examples[column],
                candidate_labels=candidate_labels,
                batch_size=8,
            )
            labels = []
            scores = []
            for r in results:
                scary_idx = r["labels"].index(scary_label)
                score = r["scores"][scary_idx]
                scores.append(round(score, 3))
                labels.append("scary" if score >= threshold else "not_scary")
            return {output_column: labels, score_column: scores}

        return dataset.map(classify_batch, batched=True, batch_size=16)

    def validate_params(self, params):
        if "column" not in params:
            raise ValueError("llm_classify_scary requires 'column'")


@default_registry.register_op("perplexity_score")
class PerplexityScoreOp(BaseOp):
    """
    Score text perplexity using a reference LM.
    Params: model, column, output_column, batch_size
    """
    version = "1.0"
    is_deterministic = True
    parallelizable = True

    def run(self, dataset, params, seed=None):
        raise NotImplementedError("Implement with transformers")


@default_registry.register_op("sample")
class SampleOp(BaseOp):
    """
    Randomly sample rows. Deterministic given the seed.
    Params: n (exact count) or frac (fraction)
    """
    version = "1.0"
    is_deterministic = True
    parallelizable = False

    def run(self, dataset, params, seed=None):
        import numpy as np
        rng = np.random.default_rng(seed)
        n = params.get("n")
        frac = params.get("frac")
        if frac is not None:
            n = int(len(dataset) * frac)
        if n is None:
            raise ValueError("sample requires 'n' or 'frac'")
        indices = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
        indices.sort()
        return dataset.select(indices)
