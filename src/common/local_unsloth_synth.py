"""Domain-agnostic Unsloth local/Colab inference client for zero-API-cost dataset synthesis."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    LLMConfig,
    load_env_config,
    load_profile_config,
)
from src.common.llm_client import (
    DatasetSynthesizer,
    JSONLCheckpointer,
    strip_thinking_artifacts,
)
from src.common.mask_guard import MaskGuard


class LocalUnslothCompletionClient:
    """Implements CompletionClient using an in-process Unsloth 4-bit model (e.g. on Colab T4)."""

    def __init__(
        self,
        model_name: str,
        *,
        max_seq_length: int = 4096,
        dtype_name: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.dtype_name = dtype_name
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = asyncio.Lock()

    def load(self) -> None:
        """Lazy-load Unsloth 4-bit model onto GPU only when synthesis executes."""
        if self._model is not None:
            return
        import torch
        from unsloth import FastLanguageModel

        norm = self.dtype_name.strip().lower()
        torch_dtype = None
        if norm in {"fp16", "float16"}:
            torch_dtype = torch.float16
        elif norm in {"bf16", "bfloat16"}:
            torch_dtype = torch.bfloat16

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_seq_length,
            dtype=torch_dtype,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None
        self._model = model
        self._tokenizer = tokenizer

    def _generate_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> str:
        self.load()
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(
            self._model.device
        )
        input_len = inputs["input_ids"].shape[1]
        capped_new = min(max_tokens, max(512, int(input_len * 1.4)))
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=capped_new,
                do_sample=temperature > 0,
                temperature=max(0.05, temperature),
                top_p=top_p,
                use_cache=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated_ids = outputs[0][input_len:]
        raw_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        return strip_thinking_artifacts(raw_text)

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        purpose: str = "generic",
    ) -> str:
        del extra_body, purpose
        effective_max = max_tokens or 1536
        async with self._lock:
            return await asyncio.to_thread(
                self._generate_sync,
                system_prompt,
                user_prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=effective_max,
            )


def run_dry_check(
    *,
    profile: str,
    interim_path: Path,
    output_path: Path,
    model_name: str,
    max_seq_length: int,
    dtype_name: str,
    limit: int | None,
) -> dict[str, Any]:
    """Validate interim chunks and checkpoint status without loading GPU weights."""
    if not interim_path.exists():
        raise FileNotFoundError(f"Interim JSONL not found: {interim_path}")

    raw_lines = [
        line
        for line in interim_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        raw_lines = raw_lines[: max(0, limit)]

    checkpointer = JSONLCheckpointer(output_path)
    already_done = sum(
        1
        for line in raw_lines
        if checkpointer.is_completed(checkpointer.compute_line_hash(line))
    )
    return {
        "profile": profile,
        "interim_path": str(interim_path),
        "output_path": str(output_path),
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "dtype": dtype_name,
        "inspected": len(raw_lines),
        "already_checkpointed": already_done,
        "pending": len(raw_lines) - already_done,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="In-process Unsloth reverse-AI synthesis CLI (for Colab T4 / GPU)."
    )
    parser.add_argument(
        "--profile",
        "--task",
        dest="profile",
        type=str,
        required=True,
        help="Profile name (loads configs/<profile>_rules.yaml).",
    )
    parser.add_argument(
        "--interim",
        type=Path,
        default=None,
        help="Input InterimChunk JSONL path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output StyleTransferSample JSONL path (checkpointed).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="4-bit base model ID (defaults to env train_hardware.base_model).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=4096,
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of interim chunks to synthesize.",
    )
    parser.add_argument(
        "--max-guard-retries",
        type=int,
        default=None,
        help="Optional override for MaskGuard retry count during synthesis.",
    )
    parser.add_argument(
        "--max-mask-tokens",
        type=int,
        default=None,
        help="Optional filter skipping chunks with more than N mask tokens.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["auto", "fp16", "bf16"],
        help="Model precision (fp16 recommended for Colab T4).",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "configs",
        help="Directory containing <profile>_rules.yaml.",
    )
    parser.add_argument(
        "--env-config",
        type=Path,
        default=None,
        help="Optional path to env.yaml.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect input chunks and checkpoint status without loading GPU.",
    )
    args = parser.parse_args()

    console = Console()
    profile_cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)
    env_cfg = load_env_config(path=args.env_config)

    interim_path = args.interim or (
        DEFAULT_PROJECT_ROOT / env_cfg.paths.interim_dir / f"{args.profile}_chunks.jsonl"
    )
    output_path = args.output or (
        DEFAULT_PROJECT_ROOT
        / env_cfg.paths.processed_dir
        / f"{args.profile}_dataset.jsonl"
    )
    model_name = args.model_name or env_cfg.train_hardware.base_model
    dtype_name = args.dtype or env_cfg.train_hardware.dtype

    if args.dry_run:
        info = run_dry_check(
            profile=args.profile,
            interim_path=interim_path,
            output_path=output_path,
            model_name=model_name,
            max_seq_length=args.max_seq_length,
            dtype_name=dtype_name,
            limit=args.limit,
        )
        console.print(
            Panel(
                json.dumps(info, ensure_ascii=False, indent=2),
                title="Local Unsloth Synthesis Dry-Run",
                expand=False,
            )
        )
        return

    if args.max_guard_retries is not None:
        profile_cfg.inference.max_guard_retries = max(0, args.max_guard_retries)

    client = LocalUnslothCompletionClient(
        model_name=model_name,
        max_seq_length=args.max_seq_length,
        dtype_name=dtype_name,
    )
    llm_cfg = LLMConfig(
        model=model_name,
        max_concurrency=1,
        requests_per_minute=0,
        synth_input_temperature=env_cfg.llm.synth_input_temperature,
        synth_rejected_temperature=env_cfg.llm.synth_rejected_temperature,
        max_tokens=env_cfg.llm.max_tokens,
    )
    synthesizer = DatasetSynthesizer(
        client=client,
        profile_cfg=profile_cfg,
        llm_cfg=llm_cfg,
        guard=MaskGuard.from_profile(profile_cfg),
        is_mock=False,
    )
    start_ts = time.monotonic()

    def _on_progress(done: int, total: int, st: Any) -> None:
        elapsed = int(time.monotonic() - start_ts)
        print(
            f"[Synth {done}/{total}] synthesized={st.synthesized} "
            f"dropped={st.dropped_guard_failures} elapsed={elapsed}s",
            flush=True,
        )

    stats = asyncio.run(
        synthesizer.run_file(
            interim_path,
            output_path,
            limit=args.limit,
            max_mask_tokens=args.max_mask_tokens,
            progress_callback=_on_progress,
        )
    )
    console.print(
        f"[bold green]Unsloth synthesis complete[/bold green] -> {output_path} | "
        f"inspected={stats.total_seen}, skipped_checkpoint={stats.skipped_checkpoint}, "
        f"synthesized={stats.synthesized}, dropped_guard_failures={stats.dropped_guard_failures}"
    )


if __name__ == "__main__":
    main()
