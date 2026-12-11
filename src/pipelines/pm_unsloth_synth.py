"""In-process Unsloth 4-bit 50/50 dual-mode synthesizer for Colab T4 (CPU-safe --dry-check)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

from src.common.config import DEFAULT_PROJECT_ROOT, load_env_config, load_profile_config
from src.common.llm_client import JSONLCheckpointer, SynthesisStats
from src.common.local_unsloth_synth import LocalUnslothCompletionClient
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk
from src.pipelines.pm_trilogy_builder import (
    LexiconScrubber,
    PMDualModeSynthesizer,
    select_v3_synthesis_mode,
)


def run_pm_dry_check(
    *,
    interim_path: Path,
    output_path: Path,
    model_name: str,
    max_seq_length: int,
    dtype_name: str,
    limit: int | None,
) -> dict[str, Any]:
    """Validate interim chunks and resume checkpoint state on CPU without loading GPU weights."""
    if not interim_path.exists():
        raise FileNotFoundError(f"Interim JSONL not found: {interim_path}")

    raw_lines = [
        ln for ln in interim_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if limit is not None:
        raw_lines = raw_lines[: max(0, limit)]

    checkpointer = JSONLCheckpointer(output_path)
    already_completed = 0
    already_dropped = 0
    tag_counts: Counter[str] = Counter()

    for line in raw_lines:
        lh = checkpointer.compute_line_hash(line)
        if checkpointer.is_completed(lh):
            already_completed += 1
        elif lh in checkpointer.dropped_hashes:
            already_dropped += 1
        obj = json.loads(line)
        tag_counts[str(obj.get("tag", "unknown"))] += 1

    return {
        "profile": "pm_trilogy",
        "interim_path": str(interim_path),
        "output_path": str(output_path),
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "dtype": dtype_name,
        "inspected": len(raw_lines),
        "already_checkpointed": already_completed,
        "already_dropped": already_dropped,
        "pending": len(raw_lines) - already_completed - already_dropped,
        "tag_preview": dict(tag_counts),
    }


async def run_pm_unsloth_synthesis(
    *,
    interim_path: Path,
    output_path: Path,
    configs_dir: Path,
    model_name: str,
    max_seq_length: int,
    dtype_name: str,
    limit: int | None,
) -> SynthesisStats:
    """Execute checkpointed 50/50 dual-mode synthesis on an Unsloth 4-bit model."""
    profile_cfg = load_profile_config("pm_trilogy", configs_dir=configs_dir)
    env_cfg = load_env_config()
    guard = MaskGuard.from_profile(profile_cfg)
    scrubber = LexiconScrubber(configs_dir / "pm_lexicon_scrub.yaml")

    client = LocalUnslothCompletionClient(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype_name=dtype_name,
    )
    synthesizer = PMDualModeSynthesizer(
        client=client,
        profile_cfg=profile_cfg,
        scrubber=scrubber,
        llm_cfg=env_cfg.llm,
        guard=guard,
        is_mock=False,
    )

    raw_lines = [
        ln for ln in interim_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if limit is not None:
        raw_lines = raw_lines[: max(0, limit)]

    checkpointer = JSONLCheckpointer(output_path)
    stats = SynthesisStats(total_seen=len(raw_lines))

    pending: list[tuple[int, InterimChunk, str]] = []
    for idx, raw_line in enumerate(raw_lines):
        lh = checkpointer.compute_line_hash(raw_line)
        if checkpointer.is_seen(lh):
            stats.skipped_checkpoint += 1
            continue
        pending.append((idx, InterimChunk.model_validate(json.loads(raw_line)), lh))

    total_pending = len(pending)
    if total_pending == 0:
        return stats

    start_ts = time.monotonic()
    sliding_used = 0
    for done_idx, (chunk_idx, chunk, line_hash) in enumerate(pending, start=1):
        mode = select_v3_synthesis_mode(chunk_idx)
        has_prev = bool(str(chunk.meta.get("prev_context") or "").strip())
        use_sliding = has_prev and (sliding_used < max(1, round(done_idx * 0.35)))
        try:
            sample, reason = await synthesizer.synthesize_chunk(
                chunk, line_hash, mode=mode, use_sliding_context=use_sliding
            )
        except Exception as exc:
            sample = None
            reason = str(exc) or exc.__class__.__name__

        if sample is not None:
            await checkpointer.append(sample)
            stats.synthesized += 1
            stats.samples.append(sample)
            if sample.meta.get("has_sliding_context"):
                sliding_used += 1
        else:
            stats.dropped_guard_failures += 1
            await checkpointer.record_drop(line_hash, reason or "dropped")

        if done_idx == total_pending or done_idx % 5 == 0:
            elapsed = time.monotonic() - start_ts
            rate = done_idx / max(0.001, elapsed)
            eta = (total_pending - done_idx) / max(1e-6, rate)
            print(
                f"[pm-synth] {done_idx}/{total_pending} done | ok={stats.synthesized} "
                f"drop={stats.dropped_guard_failures} | elapsed={elapsed/60:.1f}m "
                f"eta={eta/60:.1f}m",
                flush=True,
            )

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unsloth 4-bit Colab T4 50/50 dual-mode synthesizer for pm_trilogy."
    )
    parser.add_argument(
        "--interim",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "interim" / "pm_trilogy_chunks.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "processed" / "pm_trilogy_dataset.jsonl",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "configs",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
    )
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument(
        "--dtype",
        type=str,
        default="fp16",
        choices=["auto", "fp16", "bf16"],
    )
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--dry-check", action="store_true")

    args = parser.parse_args(argv)
    console = Console()
    env_cfg = load_env_config()
    model_name = args.model_name or env_cfg.train_hardware.base_model

    if args.dry_check:
        summary = run_pm_dry_check(
            interim_path=args.interim,
            output_path=args.output,
            model_name=model_name,
            max_seq_length=args.max_seq_length,
            dtype_name=args.dtype,
            limit=args.limit,
        )
        console.print(Panel.fit(json.dumps(summary, ensure_ascii=False, indent=2), title="PM Dry Check"))
        return 0

    stats = asyncio.run(
        run_pm_unsloth_synthesis(
            interim_path=args.interim,
            output_path=args.output,
            configs_dir=args.configs_dir,
            model_name=model_name,
            max_seq_length=args.max_seq_length,
            dtype_name=args.dtype,
            limit=args.limit,
        )
    )
    console.print(
        f"[bold green]PM Unsloth synthesis complete[/bold green] -> {args.output} | "
        f"seen={stats.total_seen}, skipped={stats.skipped_checkpoint}, "
        f"ok={stats.synthesized}, dropped={stats.dropped_guard_failures}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
