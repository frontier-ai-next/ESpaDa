"""Defines contracts exchanged by pipeline runtime components."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PipelineSample:
    """Identifies one immutable canonical image and its dataset position."""

    sample_id: str
    dataset_index: int
    image_path: Path
    relative_image_path: str


@dataclass(frozen=True)
class StageResult:
    """Describes the durable outputs committed by one pipeline stage."""

    sample: PipelineSample
    stage: str
    output_paths: tuple[Path, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class StageBatchOutcome:
    """Carries either a successful stage result or one isolated sample error."""

    sample: PipelineSample
    result: StageResult | None
    error: str | None


@dataclass(frozen=True)
class RunSummary:
    """Summarizes terminal stage outcomes for one production run."""

    sample_count: int
    completed_stage_count: int
    skipped_stage_count: int
    failed_stage_count: int
    blocked_sample_count: int
