#!/usr/bin/env python3
"""Unified CLI for plain-engineering de-AI & de-jargon polishing (.md/.tex/.docx/.pptx).

Always run via `uv run`:
  uv run --no-sync --directory "$HOME/text-style-factory" \
    python "$HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py" <subcommand> ...
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator


def _resolve_factory_root() -> Path:
    env_root = os.environ.get("TEXT_STYLE_FACTORY_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    repo_candidate = Path(__file__).resolve().parents[3]
    if (repo_candidate / "configs" / "academic_rules.yaml").exists():
        return repo_candidate
    pointer = Path(__file__).resolve().parents[1] / ".factory_root"
    if pointer.exists():
        pointed = Path(pointer.read_text(encoding="utf-8").strip()).expanduser().resolve()
        if (pointed / "configs" / "academic_rules.yaml").exists():
            return pointed
    return (Path.home() / "text-style-factory").resolve()


FACTORY_ROOT = _resolve_factory_root()
if str(FACTORY_ROOT) not in sys.path:
    sys.path.insert(0, str(FACTORY_ROOT))

from src.common.config import ProfileConfig, load_env_config, load_profile_config  # noqa: E402
from src.common.docx_io import (  # noqa: E402
    apply_docx_rewrites,
    docx_to_markdown,
    extract_docx_blocks,
    rewrite_docx_document,
)
from src.common.llm_client import OllamaCLIClient  # noqa: E402
from src.common.mask_guard import MaskGuard  # noqa: E402
from src.common.pptx_io import (  # noqa: E402
    apply_pptx_rewrites,
    extract_pptx_blocks,
    pptx_to_markdown,
    rewrite_pptx_document,
)
from src.common.slop_scorer import SlopScorer  # noqa: E402
from src.common.typography import (  # noqa: E402
    align_list_item_prefixes,
    check_fluency_quality,
    check_list_item_invariants,
    check_semantic_preposition_reversal,
    check_trailing_colon_preserved,
    detect_prompt_or_error_leak,
    is_short_list_item,
    normalize_cjk_typography,
)
from src.factory.compare_html import BlockDiffRecord, write_compare_html  # noqa: E402
from src.factory.rewriter_cli import (  # noqa: E402
    DocumentBlock,
    DocumentRewriter,
    MockRewriterClient,
    RenderStats,
    reassemble_blocks,
    split_document_blocks,
)

LOCK_PATH = Path("/tmp/plain_eng_deai_gpu.lock")
SUPPORTED_EXTS = {".md", ".tex", ".docx", ".pptx"}


@contextlib.contextmanager
def _gpu_file_lock(lock_path: Path = LOCK_PATH) -> Iterator[None]:
    """Cross-process file lock so concurrent sub-agents serialize local 12GB GPU usage."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _write_json(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def _fail(msg: str, output_path: Path | None = None, extra: dict[str, Any] | None = None) -> "NoReturn":  # type: ignore[name-defined]
    payload: dict[str, Any] = {"ok": False, "error": msg}
    if extra:
        payload.update(extra)
    if output_path is not None:
        _write_json(output_path, payload)
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _query_gpu_status() -> dict[str, Any]:
    """Query free/used/total VRAM and active GPU compute processes via nvidia-smi."""
    info: dict[str, Any] = {
        "gpu_available": False,
        "free_vram_mib": 0,
        "used_vram_mib": 0,
        "total_vram_mib": 0,
        "temperature_c": 0,
        "compute_processes": [],
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [int(p.strip()) for p in first.split(",")[:4]]
            info.update(
                {
                    "gpu_available": True,
                    "free_vram_mib": parts[0],
                    "used_vram_mib": parts[1],
                    "total_vram_mib": parts[2],
                    "temperature_c": parts[3],
                }
            )
        p2 = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if p2.returncode == 0 and p2.stdout.strip():
            info["compute_processes"] = [
                ln.strip() for ln in p2.stdout.strip().splitlines() if ln.strip()
            ]
    except Exception as exc:
        info["gpu_query_error"] = str(exc)
    return info


def _check_ollama_model(model_name: str) -> tuple[bool, bool]:
    """Return `(model_registered, model_currently_loaded_in_vram)`."""
    registered = False
    loaded = False
    base_target = model_name.split(":", 1)[0]
    try:
        p_list = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=8, check=False
        )
        if p_list.returncode == 0:
            for ln in p_list.stdout.splitlines()[1:]:
                cols = ln.split()
                if cols and (cols[0] == model_name or cols[0].split(":", 1)[0] == base_target):
                    registered = True
                    break
        p_ps = subprocess.run(
            ["ollama", "ps"], capture_output=True, text=True, timeout=8, check=False
        )
        if p_ps.returncode == 0:
            for ln in p_ps.stdout.splitlines()[1:]:
                cols = ln.split()
                if cols and (cols[0] == model_name or cols[0].split(":", 1)[0] == base_target):
                    loaded = True
                    break
    except Exception:
        pass
    return registered, loaded


def _resolve_out_doc(input_path: Path, out_doc: Path | None, in_place: bool) -> Path:
    if in_place:
        return input_path
    target = out_doc or input_path.with_name(f"{input_path.stem}_deai{input_path.suffix}")
    if target.resolve() == input_path.resolve():
        raise ValueError(
            f"Refusing to overwrite original file '{input_path}' without explicit --in-place."
        )
    return target


def _extract_generic_blocks(
    input_path: Path,
    profile_cfg: ProfileConfig,
    *,
    include_notes: bool = False,
) -> dict[str, Any]:
    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported extension '{ext}'. Expected one of {sorted(SUPPORTED_EXTS)}.")
    if ext == ".pptx":
        return extract_pptx_blocks(input_path, profile_cfg, include_notes=include_notes)
    if ext == ".docx":
        return extract_docx_blocks(input_path, profile_cfg)

    scorer = SlopScorer.from_profile(profile_cfg)
    guard = MaskGuard.from_profile(profile_cfg)
    raw_text = input_path.read_text(encoding="utf-8")
    doc_blocks = split_document_blocks(raw_text, ext, profile_cfg, guard)
    blocks_out: list[dict[str, Any]] = []
    seq = 0
    for idx, blk in enumerate(doc_blocks):
        if blk.kind != "prose":
            continue
        seq += 1
        norm_src = (
            normalize_cjk_typography(
                blk.text,
                guard=guard,
                latin_spacing=profile_cfg.typography.latin_spacing,
            )
            if profile_cfg.typography.enabled
            else blk.text
        )
        ctx = guard.mask(norm_src)
        _, j_terms, j_hints = scorer.detect_jargon_and_esoteric(norm_src)
        blocks_out.append(
            {
                "block_id": f"m{idx}_b{seq:03d}",
                "doc_block_index": idx,
                "tag": blk.tag,
                "source_text": norm_src,
                "rewritten_text": norm_src,
                "protected_spans": list(ctx.mapping.values()),
                "orig_slop_score": round(scorer.score(norm_src), 4),
                "orig_rank_score": round(scorer.rank_score(norm_src), 4),
                "jargon_hits": [{"term": t, "plain_hint": h} for t, h in j_hints]
                if j_terms
                else [],
            }
        )
    return {
        "input_file": str(input_path),
        "format": ext,
        "integrity_metrics": {},
        "total_blocks": len(blocks_out),
        "blocks": blocks_out,
    }


def _summarize_records(records: list[BlockDiffRecord], scorer: SlopScorer) -> dict[str, Any]:
    if not records:
        return {
            "prose_blocks": 0,
            "orig_chars": 0,
            "rewritten_chars": 0,
            "compression_pct": 0.0,
            "mean_orig_slop": 0.0,
            "mean_rewritten_slop": 0.0,
            "mean_orig_rank_score": 0.0,
            "mean_rewritten_rank_score": 0.0,
            "orig_jargon_hits": 0,
            "remaining_jargon_hits": 0,
            "remaining_jargon_terms": [],
        }
    orig_chars = sum(len(r.original) for r in records)
    new_chars = sum(len(r.rewritten) for r in records)
    orig_ranks = [scorer.rank_score(r.original) for r in records]
    new_ranks = [scorer.rank_score(r.rewritten) for r in records]
    orig_j_cnt = 0
    rem_j_terms: list[str] = []
    for r in records:
        _, oj, _ = scorer.detect_jargon_and_esoteric(r.original)
        _, nj, _ = scorer.detect_jargon_and_esoteric(r.rewritten)
        orig_j_cnt += len(oj)
        rem_j_terms.extend(nj)
    comp = round((1.0 - new_chars / max(1, orig_chars)) * 100.0, 2)
    return {
        "prose_blocks": len(records),
        "orig_chars": orig_chars,
        "rewritten_chars": new_chars,
        "compression_pct": comp,
        "mean_orig_slop": round(sum(r.orig_slop for r in records) / len(records), 4),
        "mean_rewritten_slop": round(
            sum(r.rewritten_slop for r in records) / len(records), 4
        ),
        "mean_orig_rank_score": round(sum(orig_ranks) / len(records), 4),
        "mean_rewritten_rank_score": round(sum(new_ranks) / len(records), 4),
        "orig_jargon_hits": orig_j_cnt,
        "remaining_jargon_hits": len(rem_j_terms),
        "remaining_jargon_terms": sorted(set(rem_j_terms)),
    }


def cmd_preflight(args: argparse.Namespace) -> None:
    if not args.input.exists():
        _fail(f"Input file not found: {args.input}", args.output)
    profile_cfg = load_profile_config(args.profile)
    try:
        extracted = _extract_generic_blocks(
            args.input, profile_cfg, include_notes=args.include_notes
        )
    except Exception as exc:
        _fail(str(exc), args.output)

    blocks = extracted["blocks"]
    total_chars = sum(len(b["source_text"]) for b in blocks)
    high_slop_blocks = sum(
        1 for b in blocks if b["orig_rank_score"] >= 0.20 or bool(b["jargon_hits"])
    )

    gpu = _query_gpu_status()
    registered, loaded = _check_ollama_model(args.model)
    effective_free_mib = int(gpu["free_vram_mib"]) + (8600 if loaded else 0)

    if registered and effective_free_mib >= args.min_free_vram_mib:
        route = "local_gpu_v3"
        reason = (
            f"GPU has {effective_free_mib} MiB effective free VRAM (>= {args.min_free_vram_mib} MiB) "
            f"and '{args.model}' is registered."
        )
    elif total_chars <= args.short_char_threshold:
        route = "agent_assisted_short"
        reason = (
            f"Effective free VRAM is {effective_free_mib} MiB (< {args.min_free_vram_mib} MiB) "
            f"or model unavailable, and prose length is short ({total_chars} <= {args.short_char_threshold} chars): "
            "use extract-blocks -> Agent plain-engineering rewrite -> apply-blocks + audit."
        )
    else:
        route = "prompt_user_free_vram"
        reason = (
            f"Effective free VRAM is {effective_free_mib} MiB (< {args.min_free_vram_mib} MiB) "
            f"and document has {total_chars} prose chars (> {args.short_char_threshold}): "
            "pause and ask user to free GPU VRAM (or confirm --allow-cpu-spill)."
        )

    payload = {
        "ok": True,
        "input_file": str(args.input),
        "format": extracted["format"],
        "total_blocks": len(blocks),
        "high_slop_or_jargon_blocks": high_slop_blocks,
        "total_prose_chars": total_chars,
        "model": args.model,
        "model_registered": registered,
        "model_already_loaded": loaded,
        "gpu": gpu,
        "effective_free_vram_mib": effective_free_mib,
        "recommended_route": route,
        "reason": reason,
    }
    _write_json(args.output, payload)
    print(
        f"Preflight OK -> {args.output} | route={route} | blocks={len(blocks)} | chars={total_chars} | free_vram={effective_free_mib}MiB"
    )


def cmd_audit(args: argparse.Namespace) -> None:
    if not args.input.exists():
        _fail(f"Input file not found: {args.input}", args.output)
    profile_cfg = load_profile_config(args.profile)
    scorer = SlopScorer.from_profile(profile_cfg)
    guard = MaskGuard.from_profile(profile_cfg)

    try:
        extracted = _extract_generic_blocks(
            args.input, profile_cfg, include_notes=args.include_notes
        )
    except Exception as exc:
        _fail(str(exc), args.output)

    blocks = extracted["blocks"]
    block_reports: list[dict[str, Any]] = []
    all_jargon: list[str] = []
    total_exp = 0
    for b in blocks:
        txt = b["source_text"]
        exp_cnt, exp_list = scorer.count_explicit_slop(txt)
        j_pen, j_terms, j_hints = scorer.detect_jargon_and_esoteric(txt)
        total_exp += exp_cnt
        all_jargon.extend(j_terms)
        block_reports.append(
            {
                "block_id": b["block_id"],
                "tag": b["tag"],
                "chars": len(txt),
                "slop_score": round(scorer.score(txt), 4),
                "rank_score": round(scorer.rank_score(txt), 4),
                "explicit_slop_hits": exp_list,
                "jargon_penalty": j_pen,
                "jargon_hits": [{"term": t, "plain_hint": h} for t, h in j_hints],
                "preview": txt[:90],
            }
        )

    guard_verification: dict[str, Any] | None = None
    if args.source is not None:
        if not args.source.exists():
            _fail(f"Source comparison file not found: {args.source}", args.output)
        src_ext = args.source.suffix.lower()
        if src_ext == ".docx":
            src_full = docx_to_markdown(args.source, profile_cfg)
        elif src_ext == ".pptx":
            src_full = pptx_to_markdown(
                args.source, profile_cfg, include_notes=args.include_notes
            )
        else:
            src_full = args.source.read_text(encoding="utf-8")

        cand_ext = args.input.suffix.lower()
        if cand_ext == ".docx":
            cand_full = docx_to_markdown(args.input, profile_cfg)
        elif cand_ext == ".pptx":
            cand_full = pptx_to_markdown(
                args.input, profile_cfg, include_notes=args.include_notes
            )
        else:
            cand_full = args.input.read_text(encoding="utf-8")

        rep = guard.verify_pair(src_full, cand_full)
        leaks = detect_prompt_or_error_leak(cand_full)
        guard_verification = {
            "passed": rep.passed and not leaks,
            "errors": [*rep.errors, *( [f"leaks={leaks}"] if leaks else [] )],
            "numeric_mismatches": rep.numeric_mismatches,
            "terminology_mismatches": rep.terminology_mismatches,
        }

    mean_s = (
        round(sum(r["slop_score"] for r in block_reports) / len(block_reports), 4)
        if block_reports
        else 0.0
    )
    mean_rs = (
        round(sum(r["rank_score"] for r in block_reports) / len(block_reports), 4)
        if block_reports
        else 0.0
    )
    payload = {
        "ok": True,
        "input_file": str(args.input),
        "total_blocks": len(block_reports),
        "total_prose_chars": sum(r["chars"] for r in block_reports),
        "mean_slop_score": mean_s,
        "mean_rank_score": mean_rs,
        "total_explicit_slop_hits": total_exp,
        "total_jargon_hits": len(all_jargon),
        "distinct_jargon_terms": sorted(set(all_jargon)),
        "guard_verification": guard_verification,
        "blocks": block_reports,
    }
    _write_json(args.output, payload)
    print(
        f"Audit OK -> {args.output} | blocks={len(block_reports)} | mean_score={mean_s} | mean_rank={mean_rs} | jargon_hits={len(all_jargon)}"
    )


def cmd_extract_blocks(args: argparse.Namespace) -> None:
    if not args.input.exists():
        _fail(f"Input file not found: {args.input}", args.output)
    profile_cfg = load_profile_config(args.profile)
    try:
        payload = _extract_generic_blocks(
            args.input, profile_cfg, include_notes=args.include_notes
        )
    except Exception as exc:
        _fail(str(exc), args.output)
    payload["ok"] = True
    _write_json(args.output, payload)
    print(
        f"Extracted {payload['total_blocks']} editable blocks -> {args.output}"
    )


def cmd_apply_blocks(args: argparse.Namespace) -> None:
    if not args.input.exists():
        _fail(f"Input file not found: {args.input}", args.output)
    if not args.blocks_json.exists():
        _fail(f"Blocks JSON not found: {args.blocks_json}", args.output)

    profile_cfg = load_profile_config(args.profile)
    scorer = SlopScorer.from_profile(profile_cfg)
    guard = MaskGuard.from_profile(profile_cfg)

    try:
        out_doc = _resolve_out_doc(args.input, args.out_doc, args.in_place)
    except ValueError as exc:
        _fail(str(exc), args.output)

    raw_data = json.loads(args.blocks_json.read_text(encoding="utf-8"))
    blocks_list = raw_data.get("blocks", raw_data) if isinstance(raw_data, dict) else raw_data
    if not isinstance(blocks_list, list):
        _fail("Expected 'blocks' list in --blocks-json.", args.output)
    rewrites_by_id = {
        str(item["block_id"]): str(item.get("rewritten_text", item.get("source_text", "")))
        for item in blocks_list
        if isinstance(item, dict) and "block_id" in item
    }

    ext = args.input.suffix.lower()
    t0 = time.monotonic()
    with tempfile.NamedTemporaryFile(
        prefix="deai_apply_", suffix=ext, dir=out_doc.parent, delete=False
    ) as tmp_fh:
        staging_out = Path(tmp_fh.name)

    try:
        if ext == ".pptx":
            stats = apply_pptx_rewrites(
                args.input,
                staging_out,
                rewrites_by_id,
                profile_cfg,
                guard=guard,
                slop_scorer=scorer,
                include_notes=args.include_notes,
            )
        elif ext == ".docx":
            stats = apply_docx_rewrites(
                args.input,
                staging_out,
                rewrites_by_id,
                profile_cfg,
                guard=guard,
                slop_scorer=scorer,
            )
        elif ext in {".md", ".tex"}:
            raw_text = args.input.read_text(encoding="utf-8")
            doc_blocks = split_document_blocks(raw_text, ext, profile_cfg, guard)
            stats = RenderStats()
            rendered_blocks: list[DocumentBlock] = []
            typo_cfg = profile_cfg.typography
            qg = profile_cfg.quality_guard
            seq = 0
            for idx, blk in enumerate(doc_blocks):
                if blk.kind != "prose":
                    rendered_blocks.append(blk)
                    continue
                seq += 1
                bid = f"m{idx}_b{seq:03d}"
                stats.total_prose_blocks += 1
                norm_src = (
                    normalize_cjk_typography(
                        blk.text, guard=guard, latin_spacing=typo_cfg.latin_spacing
                    )
                    if typo_cfg.enabled
                    else blk.text
                )
                orig_slop = scorer.score(norm_src)
                cand_raw = rewrites_by_id.get(bid, norm_src)
                cand = (
                    normalize_cjk_typography(
                        cand_raw, guard=guard, latin_spacing=typo_cfg.latin_spacing
                    )
                    if typo_cfg.enabled
                    else cand_raw
                )
                cand = align_list_item_prefixes(norm_src, cand)
                list_mode = is_short_list_item(norm_src, max_chars=qg.list_item_max_chars)
                errs: list[str] = []
                leaks = detect_prompt_or_error_leak(cand)
                if leaks:
                    errs.append(f"Prompt/diagnostic error leak rejected: {leaks}")
                rep = guard.verify_pair(norm_src, cand)
                if not rep.passed:
                    errs.extend(rep.errors)
                if typo_cfg.preserve_trailing_colon and not check_trailing_colon_preserved(
                    norm_src, cand
                ):
                    errs.append("Trailing lead-in colon '：' was dropped")
                errs.extend(
                    check_fluency_quality(
                        norm_src,
                        cand,
                        max_unpunctuated_cjk=qg.max_unpunctuated_cjk_chars,
                        forbidden_patterns=qg.forbidden_patterns,
                    )
                )
                errs.extend(check_semantic_preposition_reversal(norm_src, cand))
                if list_mode:
                    errs.extend(
                        check_list_item_invariants(
                            norm_src, cand, qg.protected_list_conjunctions
                        )
                    )

                if errs:
                    stats.fallback_blocks += 1
                    final_txt = norm_src
                    stats.records.append(
                        BlockDiffRecord(
                            block_index=seq,
                            tag=blk.tag,
                            original=norm_src,
                            rewritten=final_txt,
                            orig_slop=orig_slop,
                            rewritten_slop=orig_slop,
                            candidates_generated=1,
                            candidates_passed=0,
                            fell_back=True,
                            is_list_item=list_mode,
                            note=f"Guard fallback: {'; '.join(errs[:2])}",
                        )
                    )
                else:
                    stats.rewritten_blocks += 1
                    final_txt = cand
                    stats.records.append(
                        BlockDiffRecord(
                            block_index=seq,
                            tag=blk.tag,
                            original=norm_src,
                            rewritten=final_txt,
                            orig_slop=orig_slop,
                            rewritten_slop=scorer.score(final_txt),
                            candidates_generated=1,
                            candidates_passed=1,
                            fell_back=False,
                            is_list_item=list_mode,
                        )
                    )
                rendered_blocks.append(
                    DocumentBlock(
                        kind="prose",
                        text=final_txt,
                        tag=blk.tag,
                        separator_before=blk.separator_before,
                    )
                )
            staging_out.write_text(reassemble_blocks(rendered_blocks), encoding="utf-8")
        else:
            _fail(f"Unsupported extension: {ext}", args.output)

        out_doc.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging_out), str(out_doc))
    finally:
        if staging_out.exists():
            staging_out.unlink()

    compare_html = out_doc.with_suffix(".compare.html")
    if stats.records:
        write_compare_html(
            compare_html,
            title=f"{args.input.name} -> {out_doc.name}",
            profile=args.profile,
            model="agent-assisted+MaskGuard",
            records=stats.records,
            integrity_metrics=stats.integrity_metrics or None,
        )

    elapsed = round(time.monotonic() - t0, 3)
    metrics = _summarize_records(stats.records, scorer)
    payload = {
        "ok": True,
        "mode": "apply_blocks",
        "input_file": str(args.input),
        "output_doc": str(out_doc),
        "compare_html": str(compare_html) if stats.records else None,
        "elapsed_seconds": elapsed,
        "rewritten_blocks": stats.rewritten_blocks,
        "fallback_blocks": stats.fallback_blocks,
        "integrity_metrics": stats.integrity_metrics,
        "metrics": metrics,
    }
    _write_json(args.output, payload)
    print(
        f"Applied blocks OK -> {out_doc} | summary={args.output} | rewritten={stats.rewritten_blocks}/{stats.total_prose_blocks} | fallbacks={stats.fallback_blocks}"
    )


def cmd_rewrite(args: argparse.Namespace) -> None:
    if not args.input.exists():
        _fail(f"Input file not found: {args.input}", args.output)
    ext = args.input.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        _fail(f"Unsupported extension '{ext}'.", args.output)

    try:
        out_doc = _resolve_out_doc(args.input, args.out_doc, args.in_place)
    except ValueError as exc:
        _fail(str(exc), args.output)

    profile_cfg = load_profile_config(args.profile)
    env_cfg = load_env_config()
    model_name = args.model or "academic-rewriter-v3"

    if not args.mock_llm:
        registered, loaded = _check_ollama_model(model_name)
        if not registered:
            _fail(
                f"Ollama model '{model_name}' is not registered. Run: "
                f"(cd {FACTORY_ROOT / 'outputs' / 'gguf'} && ollama create academic-rewriter-v3 -f academic-rewriter-v3.Modelfile)",
                args.output,
            )
        gpu = _query_gpu_status()
        effective_free = int(gpu["free_vram_mib"]) + (8600 if loaded else 0)
        if not args.allow_cpu_spill and effective_free < args.min_free_vram_mib:
            _fail(
                f"Insufficient free GPU VRAM ({effective_free} MiB < {args.min_free_vram_mib} MiB). "
                "Free GPU VRAM first, use extract-blocks/apply-blocks for short texts, or pass --allow-cpu-spill.",
                args.output,
                extra={"gpu": gpu, "effective_free_vram_mib": effective_free},
            )

    scorer = SlopScorer.from_profile(profile_cfg)
    t0 = time.monotonic()

    def _on_progress(done: int, total: int, tag: str, retries: int, fell_back: bool) -> None:
        status = "fallback" if fell_back else "ok"
        print(
            f"[{done}/{total}] {tag} | retries={retries} | status={status}",
            file=sys.stderr,
            flush=True,
        )

    async def _execute_rewrite(target_path: Path) -> RenderStats:
        if args.mock_llm:
            client: Any = MockRewriterClient(profile_cfg.ai_cliche_blacklist)
        else:
            client = OllamaCLIClient(
                model=model_name,
                timeout_seconds=max(240, env_cfg.llm.timeout_seconds),
                keepalive="15m",
                disable_thinking=True,
                append_no_think_soft_switch=True,
            )
        rewriter = DocumentRewriter(
            client=client,
            profile_cfg=profile_cfg,
            slop_scorer=scorer,
            candidates=args.candidates,
        )
        if ext == ".docx":
            st, _ = await rewrite_docx_document(
                args.input,
                target_path,
                rewriter,
                profile_cfg,
                progress_callback=_on_progress,
            )
            return st
        if ext == ".pptx":
            st, _ = await rewrite_pptx_document(
                args.input,
                target_path,
                rewriter,
                profile_cfg,
                include_notes=args.include_notes,
                progress_callback=_on_progress,
            )
            return st
        raw_text = args.input.read_text(encoding="utf-8")
        rendered, st = await rewriter.rewrite_document(
            raw_text, ext, progress_callback=_on_progress
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(rendered, encoding="utf-8")
        return st

    out_doc.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix="deai_rw_", suffix=ext, dir=out_doc.parent, delete=False
    ) as tmp_fh:
        staging_doc = Path(tmp_fh.name)

    try:
        with _gpu_file_lock():
            stats = asyncio.run(_execute_rewrite(staging_doc))
            if args.unload_after and not args.mock_llm:
                subprocess.run(
                    ["ollama", "stop", model_name],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
        shutil.move(str(staging_doc), str(out_doc))
    finally:
        if staging_doc.exists():
            staging_doc.unlink()

    compare_html = out_doc.with_suffix(".compare.html")
    if stats.records:
        write_compare_html(
            compare_html,
            title=f"{args.input.name} -> {out_doc.name}",
            profile=args.profile,
            model="mock-llm" if args.mock_llm else model_name,
            records=stats.records,
            integrity_metrics=stats.integrity_metrics or None,
        )

    elapsed = round(time.monotonic() - t0, 2)
    metrics = _summarize_records(stats.records, scorer)
    payload = {
        "ok": True,
        "mode": "local_gpu_rewrite" if not args.mock_llm else "mock_rewrite",
        "model": "mock-llm" if args.mock_llm else model_name,
        "input_file": str(args.input),
        "output_doc": str(out_doc),
        "compare_html": str(compare_html) if stats.records else None,
        "elapsed_seconds": elapsed,
        "rewritten_blocks": stats.rewritten_blocks,
        "guard_retries": stats.guard_retries,
        "fallback_blocks": stats.fallback_blocks,
        "integrity_metrics": stats.integrity_metrics,
        "metrics": metrics,
    }
    _write_json(args.output, payload)
    print(
        f"Rewrite OK -> {out_doc} | compare={compare_html} | summary={args.output} | "
        f"compression={metrics['compression_pct']}% | rank_score={metrics['mean_orig_rank_score']}->{metrics['mean_rewritten_rank_score']}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plain-engineering de-AI & de-jargon workflow CLI (.md, .tex, .docx, .pptx)."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_pre = sub.add_parser(
        "preflight", help="Check GPU VRAM, Ollama model status, and recommend routing."
    )
    p_pre.add_argument("--input", type=Path, required=True)
    p_pre.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    p_pre.add_argument("--profile", type=str, default="academic")
    p_pre.add_argument("--model", type=str, default="academic-rewriter-v3")
    p_pre.add_argument("--min-free-vram-mib", type=int, default=9000)
    p_pre.add_argument("--short-char-threshold", type=int, default=1200)
    p_pre.add_argument("--include-notes", action="store_true")
    p_pre.set_defaults(func=cmd_preflight)

    p_rw = sub.add_parser(
        "rewrite", help="Run lossless local academic-rewriter-v3 polishing with Best-of-N."
    )
    p_rw.add_argument("--input", type=Path, required=True)
    p_rw.add_argument("--output", type=Path, required=True, help="Summary JSON path.")
    p_rw.add_argument(
        "--out-doc",
        type=Path,
        default=None,
        help="Destination document path (defaults to <stem>_deai<ext>).",
    )
    p_rw.add_argument("--profile", type=str, default="academic")
    p_rw.add_argument("--model", type=str, default="academic-rewriter-v3")
    p_rw.add_argument("--candidates", type=int, default=3)
    p_rw.add_argument("--min-free-vram-mib", type=int, default=9000)
    p_rw.add_argument("--include-notes", action="store_true")
    p_rw.add_argument("--unload-after", action="store_true")
    p_rw.add_argument("--allow-cpu-spill", action="store_true")
    p_rw.add_argument("--in-place", action="store_true")
    p_rw.add_argument("--mock-llm", action="store_true")
    p_rw.set_defaults(func=cmd_rewrite)

    p_aud = sub.add_parser(
        "audit", help="Millisecond CPU-only AI-slop + de-jargon scorer and MaskGuard validator."
    )
    p_aud.add_argument("--input", type=Path, required=True)
    p_aud.add_argument("--output", type=Path, required=True, help="Audit JSON path.")
    p_aud.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional original file for 100% MaskGuard math/unit invariance verification.",
    )
    p_aud.add_argument("--profile", type=str, default="academic")
    p_aud.add_argument("--include-notes", action="store_true")
    p_aud.set_defaults(func=cmd_audit)

    p_ext = sub.add_parser(
        "extract-blocks", help="Extract editable prose blocks JSON for VRAM-busy Agent-assisted mode."
    )
    p_ext.add_argument("--input", type=Path, required=True)
    p_ext.add_argument("--output", type=Path, required=True, help="Extracted blocks JSON path.")
    p_ext.add_argument("--profile", type=str, default="academic")
    p_ext.add_argument("--include-notes", action="store_true")
    p_ext.set_defaults(func=cmd_extract_blocks)

    p_app = sub.add_parser(
        "apply-blocks", help="Validate with MaskGuard and write Agent-rewritten blocks losslessly back."
    )
    p_app.add_argument("--input", type=Path, required=True)
    p_app.add_argument("--blocks-json", type=Path, required=True)
    p_app.add_argument("--output", type=Path, required=True, help="Summary JSON path.")
    p_app.add_argument("--out-doc", type=Path, default=None)
    p_app.add_argument("--profile", type=str, default="academic")
    p_app.add_argument("--include-notes", action="store_true")
    p_app.add_argument("--in-place", action="store_true")
    p_app.set_defaults(func=cmd_apply_blocks)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
