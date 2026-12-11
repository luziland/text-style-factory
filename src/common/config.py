"""Generic YAML configuration loader for profiles and runtime environments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class LLMConfig(BaseModel):
    """OpenAI-compatible endpoint configuration."""

    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen3:14b"
    timeout_seconds: int = 120
    max_concurrency: int = 4
    requests_per_minute: int = 120
    max_retries: int = 3
    disable_thinking: bool = True
    extra_body: dict[str, Any] = Field(
        default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}}
    )
    append_no_think_soft_switch: bool = True
    synth_input_temperature: float = 0.7
    synth_rejected_temperature: float = 0.85
    max_tokens: int = 2048


class PathsConfig(BaseModel):
    """Workspace relative data and config paths."""

    configs_dir: str = "configs"
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"


class TrainHardwareConfig(BaseModel):
    """Base model and hardware training defaults."""

    base_model: str = "unsloth/Qwen3-8B-unsloth-bnb-4bit"
    cuda_home: str = "/usr/local/cuda-12.8"
    dtype: str = "auto"
    load_in_4bit: bool = True


class EnvConfig(BaseModel):
    """Top-level environment configuration loaded from env.yaml or env.example.yaml."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    train_hardware: TrainHardwareConfig = Field(default_factory=TrainHardwareConfig)


class CleaningConfig(BaseModel):
    """Document cleaning and chunking settings for a pipeline profile."""

    supported_extensions: list[str] = Field(default_factory=lambda: [".md", ".tex"])
    chunk_min_chars: int = 250
    chunk_max_chars: int = 700
    strip_section_titles: list[str] = Field(default_factory=list)
    strip_related_work_titles: list[str] = Field(default_factory=list)
    max_citation_density_per_300: float = 6.0
    clean_pdf_artifacts: bool = True
    boilerplate_inline_patterns: list[str] = Field(default_factory=list)
    header_footer_patterns: list[str] = Field(default_factory=list)
    plain_heading_patterns: list[str] = Field(default_factory=list)
    passthrough_line_patterns: list[str] = Field(default_factory=list)


class SectionTagRule(BaseModel):
    """Maps section headings or text keywords to a task tag."""

    tag: str
    keywords: list[str] = Field(default_factory=list)


class SectionTagsConfig(BaseModel):
    """Section classification rules for a pipeline profile."""

    default_tag: str
    rules: list[SectionTagRule] = Field(default_factory=list)


class MaskRuleSpec(BaseModel):
    """Declarative rule defining protected spans to mask before LLM rewriting."""

    name: str
    category: str
    kind: Literal["latex_env", "regex"]
    env_names: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)


class InvariantRuleSpec(BaseModel):
    """Declarative rule defining unmasked spans that must stay 100% invariant."""

    name: str
    normalize_whitespace: bool = True
    patterns: list[str] = Field(default_factory=list)


class TypographyConfig(BaseModel):
    """Bidirectional CJK typography normalization settings for a profile."""

    enabled: bool = True
    latin_spacing: Literal["spaced", "compact"] = "spaced"
    preserve_trailing_colon: bool = True


class DegradationRouteSpec(BaseModel):
    """One reverse-synthesis degradation route for input X generation."""

    id: str
    name: str
    weight: float = 1.0
    instruction: str


class HeavySlopStyleSpec(BaseModel):
    """One combinatorial GPT-slop style template entry for heavy reverse-synthesis."""

    id: str
    name: str
    opening_hint: str
    mid_hint: str
    closing_hint: str


class SynthesisConfig(BaseModel):
    """Multi-route reverse synthesis, anti-copy gate, and negative mixing config."""

    degradation_routes: list[DegradationRouteSpec] = Field(default_factory=list)
    routes_per_chunk_min: int = 1
    routes_per_chunk_max: int = 2
    anti_copy_max_similarity: float = 0.70
    anti_copy_min_similarity: float = 0.0
    anti_copy_min_chars: int = 60
    anti_copy_temp_step: float = 0.12
    programmatic_bad_ratio: float = 0.30
    rejected_min_len_ratio: float = 0.95
    rejected_max_len_ratio: float = 1.35
    max_synth_attempts: int = 4
    mode_ratios: dict[str, float] = Field(default_factory=dict)
    heavy_min_len_ratio: float = 1.35
    heavy_max_len_ratio: float = 2.15
    heavy_max_similarity: float = 0.52
    heavy_min_slop_categories: int = 3
    surgical_min_len_ratio: float = 1.03
    surgical_max_len_ratio: float = 1.30
    surgical_min_slop_hits: int = 2
    clean_connector_strip_patterns: list[str] = Field(default_factory=list)
    slop_pattern_categories: dict[str, list[str]] = Field(default_factory=dict)
    negative_mode_ratios: dict[str, float] = Field(default_factory=dict)
    timid_synonym_swaps: list[list[str]] = Field(default_factory=list)
    heavy_slop_style_pool: list[HeavySlopStyleSpec] = Field(default_factory=list)


class QualityGuardConfig(BaseModel):
    """Inference-time fluency, colon, and short-list protection rules."""

    max_unpunctuated_cjk_chars: int = 38
    forbidden_patterns: list[str] = Field(default_factory=list)
    list_item_max_chars: int = 70
    protected_list_conjunctions: list[str] = Field(default_factory=list)
    skip_rewrite_slop_threshold: float = 0.12


class EsotericTermRule(BaseModel):
    """Context-gated esoteric/overkill term specification with plain replacement hint."""

    term: str
    plain_hint: str = ""
    exempt_context_keywords: list[str] = Field(default_factory=list)
    penalty: float = 0.20


class DeJargonConfig(BaseModel):
    """Plain-language de-jargon lexicons, shell-noun patterns, and concrete anchors."""

    corporate_and_grant_jargon: list[str] = Field(default_factory=list)
    corporate_penalty: float = 0.22
    overkill_esoteric_terms: list[EsotericTermRule] = Field(default_factory=list)
    abstract_shell_patterns: list[str] = Field(default_factory=list)
    shell_pattern_penalty: float = 0.22
    concrete_engineering_anchors: list[str] = Field(default_factory=list)
    dropped_anchor_penalty: float = 0.12
    rewrite_temp_boost: float = 0.10


class TrainingConfig(BaseModel):
    """LoRA/ORPO hyperparameters owned by the profile."""

    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    max_seq_length: int = 4096
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    sft_epochs: float = 2.0
    orpo_epochs: float = 1.0
    learning_rate: float = 2.0e-4
    orpo_learning_rate: float = 5.0e-5
    orpo_beta: float = 0.1
    strict_fidelity_ratio: float = 0.04
    eval_split_ratio: float = 0.05
    eval_steps: int = 25
    load_best_model_at_end: bool = True


class InferenceConfig(BaseModel):
    """Sampling and guard retry settings owned by the profile."""

    temperature: float = 0.50
    top_p: float = 0.9
    min_p: float = 0.05
    repetition_penalty: float = 1.03
    max_tokens: int = 1536
    sliding_context_chars: int = 200
    max_guard_retries: int = 2
    candidates: int = 3


class ProfileConfig(BaseModel):
    """Complete plugin profile configuration loaded from configs/<profile>_rules.yaml."""

    profile: str
    description: str = ""
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    section_tags: SectionTagsConfig
    ai_cliche_blacklist: list[str] = Field(default_factory=list)
    colloquial_blacklist: list[str] = Field(default_factory=list)
    terminology_confusion_groups: list[list[str]] = Field(default_factory=list)
    mask_rules: list[MaskRuleSpec] = Field(default_factory=list)
    invariant_rules: list[InvariantRuleSpec] = Field(default_factory=list)
    typography: TypographyConfig = Field(default_factory=TypographyConfig)
    synthesis: SynthesisConfig = Field(default_factory=SynthesisConfig)
    quality_guard: QualityGuardConfig = Field(default_factory=QualityGuardConfig)
    de_jargon: DeJargonConfig = Field(default_factory=DeJargonConfig)
    prompts: dict[str, str] = Field(default_factory=dict)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)


class SourceEntryConfig(BaseModel):
    """Single source entry inside configs/sources_manifest.yaml."""

    id: str
    domain_ratio: float
    subdomain_tag: str
    max_chunks: int
    max_year: int = 2022
    raw_subdir: str = ""
    journals: list[str] = Field(default_factory=list)
    cleaning_overrides: dict[str, Any] = Field(default_factory=dict)


class ProfileSourcesConfig(BaseModel):
    """Balanced multi-source corpus specification for a profile."""

    target_total_chunks: int = 1400
    temperature_exponent: float = 0.5
    chunk_min_chars: int = 250
    chunk_max_chars: int = 700
    max_pub_year: int = 2022
    sources: list[SourceEntryConfig] = Field(default_factory=list)


class SourcesManifestConfig(BaseModel):
    """Root schema for configs/sources_manifest.yaml."""

    profiles: dict[str, ProfileSourcesConfig] = Field(default_factory=dict)


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping file safely."""
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {path}, got {type(data).__name__}")
    return data


def load_env_config(
    path: Path | None = None,
    project_root: Path = DEFAULT_PROJECT_ROOT,
) -> EnvConfig:
    """Load runtime environment config from env.yaml (preferred) or env.example.yaml."""
    if path is not None:
        return EnvConfig.model_validate(load_yaml(path))

    configs_dir = project_root / "configs"
    active_env = configs_dir / "env.yaml"
    example_env = configs_dir / "env.example.yaml"
    target = active_env if active_env.exists() else example_env
    if not target.exists():
        return EnvConfig()
    return EnvConfig.model_validate(load_yaml(target))


def load_profile_config(
    profile: str,
    configs_dir: Path | None = None,
) -> ProfileConfig:
    """Load `configs/<profile>_rules.yaml` for any registered or plugin profile."""
    base_dir = configs_dir or (DEFAULT_PROJECT_ROOT / "configs")
    rule_file = base_dir / f"{profile}_rules.yaml"
    if not rule_file.exists():
        raise FileNotFoundError(
            f"Profile config not found for '{profile}': {rule_file}"
        )
    return ProfileConfig.model_validate(load_yaml(rule_file))


def load_sources_manifest(
    path: Path | None = None,
    project_root: Path = DEFAULT_PROJECT_ROOT,
) -> SourcesManifestConfig:
    """Load `configs/sources_manifest.yaml` describing balanced multi-source corpora."""
    target = path or (project_root / "configs" / "sources_manifest.yaml")
    if not target.exists():
        return SourcesManifestConfig()
    return SourcesManifestConfig.model_validate(load_yaml(target))


def compute_sqrt_sampling_quotas(
    counts: dict[str, int],
    target_total: int,
    *,
    exponent: float = 0.5,
    caps: dict[str, int] | None = None,
) -> dict[str, int]:
    """Allocate per-source sample quotas via p_i proportional to N_i^exponent with caps."""
    if target_total <= 0 or not counts:
        return {k: 0 for k in counts}

    eff_caps = {
        k: min(max(0, v), caps[k]) if (caps and k in caps) else max(0, v)
        for k, v in counts.items()
    }
    total_available = sum(eff_caps.values())
    if total_available <= target_total:
        return eff_caps

    quotas = {k: 0 for k in counts}
    remaining_budget = target_total
    active = {k for k, cap in eff_caps.items() if cap > 0}

    while remaining_budget > 0 and active:
        weights = {k: (counts[k] ** exponent) for k in active}
        weight_sum = sum(weights.values())
        if weight_sum <= 0:
            break

        allocated_this_round = 0
        raw_shares = {
            k: remaining_budget * (weights[k] / weight_sum) for k in active
        }
        next_active: set[str] = set()
        for k in sorted(active):
            room = eff_caps[k] - quotas[k]
            add = int(raw_shares[k])
            if add >= room:
                quotas[k] += room
                allocated_this_round += room
            else:
                quotas[k] += add
                allocated_this_round += add
                next_active.add(k)

        remaining_budget -= allocated_this_round
        if remaining_budget <= 0 or not next_active:
            break

        if allocated_this_round == 0:
            # Distribute leftover remainder units by highest fractional residual weight.
            ordered = sorted(
                next_active,
                key=lambda k: (raw_shares[k] - int(raw_shares[k]), weights[k]),
                reverse=True,
            )
            progressed = False
            for k in ordered:
                if remaining_budget <= 0:
                    break
                if quotas[k] < eff_caps[k]:
                    quotas[k] += 1
                    remaining_budget -= 1
                    progressed = True
            if not progressed:
                break
            active = {k for k in next_active if quotas[k] < eff_caps[k]}
        else:
            active = next_active

    return quotas
