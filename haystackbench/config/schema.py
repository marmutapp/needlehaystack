"""Pydantic v2 configuration schemas for HaystackBench experiments."""

from __future__ import annotations

import enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class TaskType(str, enum.Enum):
    """Supported NIAH task types."""
    S_RT = "s_rt"              # Single-Needle Retrieval
    M_RT = "m_rt"              # Multi-Needle Retrieval
    M_RS = "m_rs"              # Multi-Needle Reasoning
    ATC = "atc"                # Ancestral Trace Challenge
    COUNTING = "counting"      # Count needle occurrences
    KEY_VALUE = "key_value"    # Key-value retrieval
    CONFLICTING = "conflicting"  # Conflicting needles (bias test)
    DISTRACTOR = "distractor"  # Distractor needles (precision test)


class ScoringMethod(str, enum.Enum):
    """Scoring/evaluation methods."""
    EXACT = "exact"
    SUBSTRING = "substring"
    SEMANTIC = "semantic"
    LLM_JUDGE = "llm_judge"
    NUMERIC = "numeric"
    AUTO = "auto"  # Select based on task type


class NeedleType(str, enum.Enum):
    """Types of needles that can be generated."""
    SYNTHETIC_ABSTRACT = "synthetic_abstract"
    TEMPLATE = "template"
    SYNTHETIC_NUMERIC = "synthetic_numeric"
    RELATIONAL = "relational"
    KEY_VALUE = "key_value"


class HaystackSource(str, enum.Enum):
    """Available haystack text sources."""
    PAUL_GRAHAM = "paul_graham"
    WIKIPEDIA = "wikipedia"
    ARXIV = "arxiv"
    SYNTHETIC = "synthetic"
    CUSTOM = "custom"


class DepthDistribution(str, enum.Enum):
    """How to distribute needle depths in multi-needle tasks.

    uniform  — spread evenly across the whole document (depth sweep ignored)
    centered — spread evenly *around* each depth sweep value (depth is used)
    random   — place at random positions (depth sweep ignored)
    bookends — first near start, last near end (depth sweep ignored)
    """
    UNIFORM = "uniform"
    CENTERED = "centered"
    RANDOM = "random"
    BOOKENDS = "bookends"


class ATCStructure(str, enum.Enum):
    """Graph structure for Ancestral Trace Challenge."""
    CHAIN = "chain"
    TREE = "tree"
    DAG = "dag"


class ReasoningType(str, enum.Enum):
    """Type of reasoning required in M-RS tasks."""
    SUM = "sum"
    MAX = "max"
    MIN = "min"
    MEAN = "mean"
    CONDITIONAL = "conditional"
    CHAIN = "chain"


class CustomNeedleSpec(BaseModel):
    """A user-defined needle embedded directly in an experiment config.

    Stored in the settings needle library and copied into the config at
    experiment creation time so the experiment is fully self-contained.
    """
    needle_text: str
    expected_answer: str
    question: str = ""   # Optional custom question; auto-generated when empty
    name: str = ""       # Human-readable label (for display only)


class NeedleConfig(BaseModel):
    """Configuration for needle generation."""
    needle_type: NeedleType = NeedleType.SYNTHETIC_ABSTRACT
    domain: str = "general"
    template: Optional[str] = None
    value_range: tuple[int, int] = Field(default=(1, 999), description="Range for numeric values")
    ensure_unique: bool = True

    # ATC-specific
    atc_structure: ATCStructure = ATCStructure.CHAIN
    atc_hop_depth: int = Field(default=3, ge=2, le=20)
    atc_relationship_type: str = "parent"

    # M-RS-specific
    reasoning_type: ReasoningType = ReasoningType.SUM

    model_config = {"use_enum_values": True}


class HaystackConfig(BaseModel):
    """Configuration for haystack construction."""
    source: HaystackSource = HaystackSource.PAUL_GRAHAM
    language: str = "en"
    padding_strategy: str = Field(default="repeat", pattern="^(repeat|varied|mixed)$")
    custom_path: Optional[str] = None
    wikipedia_topic: Optional[str] = None
    arxiv_subject: str = "cs.AI"
    synthetic_paragraphs: int = Field(default=100, ge=10, le=10000)

    model_config = {"use_enum_values": True}


class ModelConfig(BaseModel):
    """Configuration for a single model to test."""
    provider: str
    model: str
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    system_prompt: Optional[str] = None
    extra_params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        valid = {"anthropic", "openai", "google", "mistral", "cohere", "groq", "ollama"}
        if v not in valid:
            raise ValueError(f"Provider must be one of: {', '.join(sorted(valid))}")
        return v


class ScoringConfig(BaseModel):
    """Configuration for response scoring."""
    method: ScoringMethod = ScoringMethod.AUTO
    judge_model: Optional[str] = "claude-haiku-4-5-20251001"
    judge_provider: str = "anthropic"
    semantic_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    numeric_tolerance: float = Field(default=0.01, ge=0.0, le=1.0)

    model_config = {"use_enum_values": True}


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration.

    Example::

        config = ExperimentConfig(
            name="GPT-4o S-RT Benchmark",
            task_type=TaskType.S_RT,
            context_lengths=[4096, 8192, 32768],
            depth_percents=[0.0, 0.25, 0.5, 0.75, 1.0],
            models=[ModelConfig(provider="openai", model="gpt-4o")],
        )
    """

    # Metadata
    name: str
    description: Optional[str] = None
    tags: list[str] = Field(default_factory=list)

    # Task
    task_type: TaskType = TaskType.S_RT

    # Grid
    context_lengths: list[int] = Field(
        default_factory=lambda: [4096, 8192, 32768],
        description="Context lengths in tokens to test",
    )
    depth_percents: list[float] = Field(
        default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0],
        description="Depth positions (0.0=start, 1.0=end) to test",
    )
    num_needles: list[int] = Field(
        default_factory=lambda: [1],
        description="Number of needles to insert (for M-RT and M-RS)",
    )
    depth_distribution: DepthDistribution = DepthDistribution.UNIFORM
    trials_per_cell: int = Field(default=1, ge=1, le=10)

    # Sub-configs
    needle_config: NeedleConfig = Field(default_factory=NeedleConfig)
    haystack_config: HaystackConfig = Field(default_factory=HaystackConfig)
    models: list[ModelConfig] = Field(default_factory=list)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)

    # Custom needles: when non-empty these replace synthetic needle generation.
    # The runner cycles through this list per trial, so the experiment works
    # regardless of whether num_needles > len(custom_needles).
    custom_needles: list[CustomNeedleSpec] = Field(default_factory=list)

    # Execution
    max_concurrency: int = Field(default=5, ge=1, le=100)
    timeout_seconds: int = Field(default=60, ge=5, le=3600)
    retry_attempts: int = Field(default=3, ge=0, le=10)
    resume_from_checkpoint: bool = True

    model_config = {"use_enum_values": True}

    @field_validator("context_lengths")
    @classmethod
    def validate_context_lengths(cls, v: list[int]) -> list[int]:
        for length in v:
            if length < 256:
                raise ValueError("Context lengths must be at least 256 tokens")
        return sorted(set(v))

    @field_validator("depth_percents")
    @classmethod
    def validate_depth_percents(cls, v: list[float]) -> list[float]:
        for d in v:
            if not 0.0 <= d <= 1.0:
                raise ValueError(f"Depth percent must be in [0.0, 1.0], got {d}")
        return sorted(set(v))

    @model_validator(mode="after")
    def validate_models_not_empty_for_run(self) -> ExperimentConfig:
        # Models can be empty at config-creation time (added before run)
        return self

    @property
    def total_cells(self) -> int:
        """Total number of API calls this experiment will make.

        Accounts for depth-sweep deduplication: for multi-needle tasks with
        depth-independent distributions (uniform, bookends), the depth axis
        is collapsed to a single value per num_needles entry.
        """
        _depth_independent = self.depth_distribution in {"uniform", "bookends"}
        cells = 0
        for n in self.num_needles:
            if n > 1 and _depth_independent:
                depth_count = 1  # collapsed
            else:
                depth_count = len(self.depth_percents)
            cells += len(self.context_lengths) * depth_count * self.trials_per_cell
        cells *= len(self.models)
        return cells
