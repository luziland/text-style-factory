"""Abstract pipeline builder interface and profile plugin registry."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    ProfileConfig,
    load_env_config,
    load_profile_config,
)
from src.common.llm_client import (
    AsyncLLMClient,
    CompletionClient,
    DatasetSynthesizer,
    LLMConnectionBlockedError,
    MockSynthesisClient,
    OllamaCLIClient,
    SynthesisStats,
)
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk

_PIPELINE_REGISTRY: dict[str, type[BasePipelineBuilder]] = {}


def register_pipeline(profile: str):
    """Class decorator to register a pipeline builder under a profile name."""

    def _decorator(cls: type[BasePipelineBuilder]) -> type[BasePipelineBuilder]:
        _PIPELINE_REGISTRY[profile] = cls
        return cls

    return _decorator


class BasePipelineBuilder(ABC):
    """Base interface implemented by all domain-specific data cleaning pipelines."""

    profile: str

    def __init__(
        self,
        profile_config: ProfileConfig,
        guard: MaskGuard | None = None,
    ) -> None:
        self.config = profile_config
        self.guard = guard or MaskGuard.from_profile(profile_config)

    @abstractmethod
    def clean_document(self, raw_text: str, ext: str) -> str:
        """Clean raw document text and normalize sections before chunking."""

    @abstractmethod
    def build_file(self, path: Path) -> list[InterimChunk]:
        """Parse, clean, tag, and chunk a single source file into InterimChunks."""

    def build_directory(self, input_dir: Path) -> list[InterimChunk]:
        """Process all supported files inside input_dir deterministically."""
        allowed = {ext.lower() for ext in self.config.cleaning.supported_extensions}
        files = sorted(
            p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in allowed
        )
        chunks: list[InterimChunk] = []
        for file_path in files:
            chunks.extend(self.build_file(file_path))
        return chunks

    @staticmethod
    def write_jsonl(chunks: list[InterimChunk], output_path: Path) -> Path:
        """Write InterimChunk records to a UTF-8 JSONL file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(chunk.model_dump_json() + "\n")
        return output_path


def get_registered_profiles() -> list[str]:
    """Return sorted profile names currently registered."""
    return sorted(_PIPELINE_REGISTRY.keys())


def create_builder(
    profile: str,
    configs_dir: Path | None = None,
) -> BasePipelineBuilder:
    """Instantiate the registered pipeline builder for the requested profile."""
    if profile not in _PIPELINE_REGISTRY:
        # Lazy-import built-in profile plugins by naming convention.
        try:
            __import__(f"src.pipelines.{profile}_builder")
        except ImportError:
            pass

    if profile not in _PIPELINE_REGISTRY:
        available = ", ".join(get_registered_profiles()) or "<none>"
        raise KeyError(
            f"Unknown pipeline profile '{profile}'. Registered profiles: {available}"
        )

    cfg_dir = configs_dir or (DEFAULT_PROJECT_ROOT / "configs")
    profile_cfg = load_profile_config(profile, configs_dir=cfg_dir)
    builder_cls = _PIPELINE_REGISTRY[profile]
    return builder_cls(profile_config=profile_cfg)


def run_profile_synthesis(
    *,
    profile: str,
    input_dir: Path,
    interim_output: Path,
    processed_output: Path | None,
    configs_dir: Path,
    env_config_path: Path | None = None,
    model_override: str | None = None,
    base_url_override: str | None = None,
    dry_run: bool = False,
    limit: int | None = None,
    mock_llm: bool = False,
    rebuild_interim: bool = False,
    backend: str = "openai",
) -> int:
    """Shared Phase 1 -> Phase 2 synthesis runner for any registered profile plugin."""
    console = Console()
    builder = create_builder(profile, configs_dir=configs_dir)

    if rebuild_interim or not interim_output.exists():
        chunks = builder.build_directory(input_dir)
        builder.write_jsonl(chunks, interim_output)
        console.print(
            f"[bold green]Built {len(chunks)} interim chunks[/bold green] -> {interim_output}"
        )

    env_cfg = load_env_config(path=env_config_path)
    if model_override:
        env_cfg.llm.model = model_override
    if base_url_override:
        env_cfg.llm.base_url = base_url_override

    effective_limit = 5 if (dry_run and limit is None) else limit
    if processed_output is None:
        filename = f"{profile}_dry_run.jsonl" if dry_run else f"{profile}_dataset.jsonl"
        processed_output = DEFAULT_PROJECT_ROOT / env_cfg.paths.processed_dir / filename

    async def _execute() -> SynthesisStats:
        if mock_llm:
            client: CompletionClient = MockSynthesisClient(
                ai_cliche_blacklist=builder.config.ai_cliche_blacklist
            )
            synthesizer = DatasetSynthesizer(
                client=client,
                profile_cfg=builder.config,
                llm_cfg=env_cfg.llm,
                guard=builder.guard,
                is_mock=True,
            )
            return await synthesizer.run_file(
                interim_output, processed_output, limit=effective_limit
            )

        if backend == "ollama-cli":
            import time

            start_ts = time.monotonic()

            def _log_progress(done: int, total: int, st: SynthesisStats) -> None:
                if done == total or done % 5 == 0:
                    elapsed = time.monotonic() - start_ts
                    rate = done / max(0.001, elapsed)
                    eta = (total - done) / max(1e-6, rate)
                    print(
                        f"[synth-progress] {done}/{total} done | ok={st.synthesized} "
                        f"drop={st.dropped_guard_failures} | elapsed={elapsed/60:.1f}m "
                        f"eta={eta/60:.1f}m",
                        flush=True,
                    )

            cli_client = OllamaCLIClient(
                model=env_cfg.llm.model,
                timeout_seconds=180,
                keepalive="30m",
                disable_thinking=env_cfg.llm.disable_thinking,
                append_no_think_soft_switch=env_cfg.llm.append_no_think_soft_switch,
                include_system_in_prompt=True,
            )
            synthesizer = DatasetSynthesizer(
                client=cli_client,
                profile_cfg=builder.config,
                llm_cfg=env_cfg.llm,
                guard=builder.guard,
                is_mock=False,
            )
            return await synthesizer.run_file(
                interim_output,
                processed_output,
                limit=effective_limit,
                max_mask_tokens=12,
                progress_callback=_log_progress,
            )

        client = AsyncLLMClient(env_cfg.llm)
        try:
            synthesizer = DatasetSynthesizer(
                client=client,
                profile_cfg=builder.config,
                llm_cfg=env_cfg.llm,
                guard=builder.guard,
                is_mock=False,
            )
            return await synthesizer.run_file(
                interim_output, processed_output, limit=effective_limit
            )
        finally:
            await client.close()

    try:
        stats = asyncio.run(_execute())
    except LLMConnectionBlockedError as exc:
        console.print(
            Panel(
                f"[bold red]Unable to reach LLM endpoint:[/bold red] {escape(env_cfg.llm.base_url)}\n"
                f"[yellow]Reason:[/yellow] {escape(str(exc))}\n\n"
                f"[bold]Next steps:[/bold]\n"
                f"1. If running inside a proxied sandbox that blocks local HTTP ports, execute directly in your host terminal:\n"
                f"   [cyan].venv/bin/python -m src.pipelines.{profile}_builder --dry-run --limit 5[/cyan]\n"
                f"2. To verify pipeline wiring and MaskGuard offline without a live server:\n"
                f"   [cyan].venv/bin/python -m src.pipelines.{profile}_builder --dry-run --limit 5 --mock-llm[/cyan]",
                title="LLM Endpoint Connection Diagnostic",
                expand=False,
            )
        )
        return 2

    console.print(
        f"[bold green]Synthesis complete[/bold green] -> {processed_output} | "
        f"inspected={stats.total_seen}, skipped_checkpoint={stats.skipped_checkpoint}, "
        f"synthesized={stats.synthesized}, dropped_guard_failures={stats.dropped_guard_failures}"
    )

    if dry_run:
        for idx, sample in enumerate(stats.samples, start=1):
            console.print(
                Panel(
                    f"[bold yellow]Instruction:[/bold yellow]\n{escape(sample.instruction)}\n\n"
                    f"[bold cyan]Input (X - AI Draft):[/bold cyan]\n{escape(sample.input)}\n\n"
                    f"[bold green]Chosen (Y - Human Target):[/bold green]\n{escape(sample.chosen)}\n\n"
                    f"[bold red]Rejected (Y_bad - Over-styled Negative):[/bold red]\n{escape(sample.rejected)}\n\n"
                    f"[bold white]Meta:[/bold white] chunk_id={escape(str(sample.meta.get('chunk_id')))} | "
                    f"routes={escape(str(sample.meta.get('degradation_routes')))} | "
                    f"overlap={escape(str(sample.meta.get('char_overlap_ratio')))} | "
                    f"rejected_mode={escape(str(sample.meta.get('rejected_mode')))} | "
                    f"attempts={sample.meta.get('input_attempts')} | "
                    f"mock_llm={sample.meta.get('mock_llm')}",
                    title=f"Dry-Run Sample #{idx}",
                    expand=False,
                )
            )
    return 0
