"""Unified domain-agnostic data contracts for the text style transfer factory."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class InterimChunk(BaseModel):
    """Normalized human-written target chunk produced by any pipeline builder."""

    chunk_id: str
    profile: str
    tag: str
    chosen: str
    masked_chosen: str
    mask_map: dict[str, str] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)


class StyleTransferSample(BaseModel):
    """Unified training sample schema compatible with Unsloth SFT/ORPO and LLaMA-Factory."""

    instruction: str
    input: str
    chosen: str
    rejected: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)


class GuardReport(BaseModel):
    """Result of invariant and mask-token verification between source and candidate."""

    passed: bool
    errors: list[str] = Field(default_factory=list)
    missing_tokens: list[str] = Field(default_factory=list)
    extra_tokens: list[str] = Field(default_factory=list)
    span_mismatches: dict[str, Any] = Field(default_factory=dict)
    numeric_mismatches: dict[str, Any] = Field(default_factory=dict)
    terminology_mismatches: list[str] = Field(default_factory=list)
    quality_warnings: list[str] = Field(default_factory=list)
