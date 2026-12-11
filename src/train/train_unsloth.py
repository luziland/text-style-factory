"""Domain-agnostic Unsloth QLoRA SFT & ORPO trainer (Colab T4 & local GPU compatible)."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
import traceback
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    ProfileConfig,
    load_env_config,
    load_profile_config,
)
from src.common.schema import StyleTransferSample

VALID_EXPORT_FORMATS = {"lora", "gguf_q5_k_m", "gguf_q8_0", "merged_16bit"}
QWEN3_NOTHINK_ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load_style_samples(dataset_path: Path) -> list[StyleTransferSample]:
    """Load unified StyleTransferSample JSONL records."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    samples: list[StyleTransferSample] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        samples.append(StyleTransferSample.model_validate(json.loads(stripped)))
    if not samples:
        raise ValueError(f"Dataset is empty: {dataset_path}")
    return samples


def resolve_precision(requested_dtype: str, bf16_supported: bool) -> tuple[bool, bool]:
    """Return (use_fp16, use_bf16) ensuring Colab T4 falls back cleanly to fp16."""
    norm = requested_dtype.strip().lower()
    if norm == "auto":
        return (not bf16_supported, bf16_supported)
    if norm in {"fp16", "float16"}:
        return (True, False)
    if norm in {"bf16", "bfloat16"}:
        return (False, True)
    raise ValueError(
        f"Unsupported dtype '{requested_dtype}'. Expected one of: auto, fp16, bf16."
    )


def format_chat_messages(
    messages: list[dict[str, str]],
    tokenizer: Any | None = None,
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Format Qwen3 ChatML messages locked to empty <think> prefix (enable_thinking=False)."""
    needs_assistant_prefix = add_generation_prompt or any(
        msg.get("role") == "assistant" for msg in messages
    )
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        rendered = ""
        try:
            rendered = str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=False,
                )
            )
        except TypeError:
            rendered = str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            )
        if not needs_assistant_prefix or QWEN3_NOTHINK_ASSISTANT_PREFIX in rendered:
            return rendered

    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "assistant":
            parts.append(f"{QWEN3_NOTHINK_ASSISTANT_PREFIX}{content}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append(QWEN3_NOTHINK_ASSISTANT_PREFIX)
    return "".join(parts)


def build_sft_records(
    samples: list[StyleTransferSample],
    profile_cfg: ProfileConfig,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build SFT message records and mix in strict-fidelity identity samples."""
    system_prompt = profile_cfg.prompts["system_rewrite"].strip()
    fidelity_inst = profile_cfg.prompts.get("strict_fidelity_instruction", "").strip()

    records: list[dict[str, Any]] = []
    for s in samples:
        records.append(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"{s.instruction.strip()}\n\n{s.input}"},
                    {"role": "assistant", "content": s.chosen},
                ],
                "is_strict_fidelity": False,
            }
        )

    ratio = profile_cfg.training.strict_fidelity_ratio
    if ratio > 0 and fidelity_inst and samples:
        rng = random.Random(seed)
        num_fidelity = min(len(samples), max(1, round(len(samples) * ratio)))
        chosen_subset = rng.sample(samples, num_fidelity)
        for s in chosen_subset:
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"{fidelity_inst}\n\n{s.chosen}"},
                        {"role": "assistant", "content": s.chosen},
                    ],
                    "is_strict_fidelity": True,
                }
            )
        rng.shuffle(records)

    return records


def build_orpo_records(
    samples: list[StyleTransferSample],
    profile_cfg: ProfileConfig,
) -> list[dict[str, Any]]:
    """Build ORPO preference records from samples containing distinct rejected outputs."""
    system_prompt = profile_cfg.prompts["system_rewrite"].strip()
    records: list[dict[str, Any]] = []
    for s in samples:
        if not s.rejected.strip() or s.rejected.strip() == s.chosen.strip():
            continue
        records.append(
            {
                "prompt_messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"{s.instruction.strip()}\n\n{s.input}"},
                ],
                "chosen": s.chosen,
                "rejected": s.rejected,
            }
        )
    return records


def split_train_eval_records(
    records: list[Any],
    eval_ratio: float,
    *,
    seed: int = 42,
) -> tuple[list[Any], list[Any]]:
    """Deterministically split records into (train, eval) sets when eval_ratio > 0."""
    if eval_ratio <= 0 or len(records) < 10:
        return list(records), []
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    eval_count = max(1, min(len(shuffled) // 3, round(len(shuffled) * eval_ratio)))
    return shuffled[eval_count:], shuffled[:eval_count]


def _filter_supported_kwargs(
    callable_obj: Any, kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Filter kwargs to parameters accepted by callable_obj unless **kwargs is present."""
    target = callable_obj.__init__ if inspect.isclass(callable_obj) else callable_obj
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _tokenizer_kwarg(trainer_cls: Any, tokenizer: Any) -> dict[str, Any]:
    """Route tokenizer under `processing_class` (TRL >=0.15) or `tokenizer` (older TRL)."""
    try:
        params = inspect.signature(trainer_cls.__init__).parameters
    except (TypeError, ValueError):
        return {"processing_class": tokenizer}
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    return {"tokenizer": tokenizer}


def _import_orpo_classes() -> tuple[Any, Any, str]:
    """Resolve ORPOConfig/ORPOTrainer across TRL versions, falling back to DPO."""
    try:
        from trl import ORPOConfig, ORPOTrainer

        return ORPOConfig, ORPOTrainer, "trl.ORPOTrainer"
    except ImportError:
        pass
    try:
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer

        return ORPOConfig, ORPOTrainer, "trl.experimental.orpo.ORPOTrainer"
    except ImportError:
        from trl import DPOConfig, DPOTrainer

        return DPOConfig, DPOTrainer, "trl.DPOTrainer (fallback)"


def parse_export_formats(export_arg: str) -> list[str]:
    """Validate comma-separated export format options."""
    items = [item.strip().lower() for item in export_arg.split(",") if item.strip()]
    if not items:
        return ["lora"]
    unknown = [item for item in items if item not in VALID_EXPORT_FORMATS]
    if unknown:
        raise ValueError(
            f"Unknown export format(s): {unknown}. Allowed: {sorted(VALID_EXPORT_FORMATS)}"
        )
    return items


def run_training(
    *,
    profile_cfg: ProfileConfig,
    stage: str,
    dataset_path: Path,
    output_dir: Path,
    model_name: str,
    resume_adapter: Path | None,
    max_seq_length: int,
    epochs: float,
    batch_size: int,
    grad_accum: int,
    dtype_name: str,
    export_formats: list[str],
    dry_run: bool,
    export_only: bool = False,
) -> int:
    """Execute SFT or ORPO training, --export-only conversion, or --dry-run preview."""
    console = Console()
    if export_only and resume_adapter is None:
        raise ValueError("--export-only requires --resume-adapter <adapter_dir>.")

    samples = [] if export_only else load_style_samples(dataset_path)

    if export_only:
        summary_msg = f"export_only=True | adapter={resume_adapter}"
        preview_text = f"Will load adapter {resume_adapter} and export {export_formats}."
    elif stage == "sft":
        sft_records = build_sft_records(samples, profile_cfg)
        train_recs, eval_recs = split_train_eval_records(
            sft_records, profile_cfg.training.eval_split_ratio
        )
        fidelity_count = sum(1 for r in sft_records if r["is_strict_fidelity"])
        summary_msg = (
            f"stage=sft | base_samples={len(samples)} | "
            f"strict_fidelity_added={fidelity_count} ({profile_cfg.training.strict_fidelity_ratio:.0%}) | "
            f"train_records={len(train_recs)} | eval_records={len(eval_recs)}"
        )
        preview_text = format_chat_messages(train_recs[0]["messages"])
    else:
        orpo_records = build_orpo_records(samples, profile_cfg)
        if not orpo_records:
            raise ValueError(
                f"No valid (chosen, rejected) pairs found in {dataset_path} for {stage.upper()}."
            )
        train_recs, eval_recs = split_train_eval_records(
            orpo_records, profile_cfg.training.eval_split_ratio
        )
        summary_msg = (
            f"stage={stage} | total_preference_pairs={len(orpo_records)} | "
            f"train_pairs={len(train_recs)} | eval_pairs={len(eval_recs)}"
        )
        preview_prompt = format_chat_messages(
            train_recs[0]["prompt_messages"], add_generation_prompt=True
        )
        preview_text = (
            f"[PROMPT]\n{preview_prompt}\n"
            f"[CHOSEN]\n{train_recs[0]['chosen'][:300]}\n\n"
            f"[REJECTED]\n{train_recs[0]['rejected'][:300]}"
        )

    if dry_run:
        fp16_t4, bf16_t4 = resolve_precision(dtype_name, bf16_supported=False)
        console.print(
            Panel(
                f"[bold cyan]Profile:[/bold cyan] {profile_cfg.profile}\n"
                f"[bold cyan]Dataset:[/bold cyan] {dataset_path}\n"
                f"[bold cyan]Model:[/bold cyan] {resume_adapter or model_name}\n"
                f"[bold cyan]Summary:[/bold cyan] {summary_msg}\n"
                f"[bold cyan]LoRA:[/bold cyan] r={profile_cfg.training.lora_r}, "
                f"alpha={profile_cfg.training.lora_alpha}, "
                f"dropout={profile_cfg.training.lora_dropout}, "
                f"modules={profile_cfg.training.target_modules}\n"
                f"[bold cyan]SeqLen / Precision(T4-sim):[/bold cyan] "
                f"max_seq_length={max_seq_length}, fp16={fp16_t4}, bf16={bf16_t4}\n"
                f"[bold cyan]Exports:[/bold cyan] {export_formats}\n\n"
                f"[bold green]Formatted Preview #1:[/bold green]\n{preview_text[:900]}",
                title=f"Train Dry-Run ({profile_cfg.profile} / {stage})",
                expand=False,
            )
        )
        return 0

    # Heavy GPU dependencies are lazy-imported only during actual training runs.
    import torch
    from datasets import Dataset
    from unsloth import FastLanguageModel

    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16, use_bf16 = resolve_precision(dtype_name, bf16_supported=bf16_supported)
    torch_dtype = None
    if dtype_name.lower() in {"fp16", "float16"}:
        torch_dtype = torch.float16
    elif dtype_name.lower() in {"bf16", "bfloat16"}:
        torch_dtype = torch.bfloat16

    load_target = str(resume_adapter) if resume_adapter else model_name
    console.print(
        f"[bold green]Loading 4-bit model:[/bold green] {load_target} "
        f"(fp16={use_fp16}, bf16={use_bf16}, max_seq_length={max_seq_length})"
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=load_target,
        max_seq_length=max_seq_length,
        dtype=torch_dtype,
        load_in_4bit=True,
    )
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if not export_only:
        if not hasattr(model, "peft_config"):
            model = FastLanguageModel.get_peft_model(
                model,
                r=profile_cfg.training.lora_r,
                target_modules=profile_cfg.training.target_modules,
                lora_alpha=profile_cfg.training.lora_alpha,
                lora_dropout=profile_cfg.training.lora_dropout,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
        else:
            if hasattr(FastLanguageModel, "for_training"):
                FastLanguageModel.for_training(model)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            trainable_lora = 0
            for pname, param in model.named_parameters():
                if "lora_" in pname:
                    param.requires_grad = True
                    trainable_lora += 1
            console.print(
                f"[bold cyan]Prepared resumed LoRA adapter for training[/bold cyan] "
                f"(lora_tensors={trainable_lora})"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer = None

    if not export_only and stage == "sft":
        from trl import SFTConfig, SFTTrainer

        all_sft = build_sft_records(samples, profile_cfg)
        sft_train_recs, sft_eval_recs = split_train_eval_records(
            all_sft, profile_cfg.training.eval_split_ratio
        )
        train_ds = Dataset.from_list(
            [
                {"text": format_chat_messages(rec["messages"], tokenizer=tokenizer)}
                for rec in sft_train_recs
            ]
        )
        eval_ds = (
            Dataset.from_list(
                [
                    {"text": format_chat_messages(rec["messages"], tokenizer=tokenizer)}
                    for rec in sft_eval_recs
                ]
            )
            if sft_eval_recs
            else None
        )
        eval_kwargs: dict[str, Any] = {}
        if eval_ds is not None:
            steps_n = max(5, profile_cfg.training.eval_steps)
            eval_kwargs = {
                "eval_strategy": "steps",
                "evaluation_strategy": "steps",
                "eval_steps": steps_n,
                "save_strategy": "steps",
                "save_steps": steps_n,
                "save_total_limit": 2,
                "load_best_model_at_end": profile_cfg.training.load_best_model_at_end,
                "metric_for_best_model": "eval_loss",
                "greater_is_better": False,
            }
        sft_cfg_kwargs = _filter_supported_kwargs(
            SFTConfig,
            {
                "output_dir": str(output_dir / "checkpoints"),
                "per_device_train_batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "warmup_ratio": 0.05,
                "num_train_epochs": epochs,
                "learning_rate": profile_cfg.training.learning_rate,
                "fp16": use_fp16,
                "bf16": use_bf16,
                "logging_steps": 1,
                "optim": "adamw_8bit",
                "weight_decay": 0.01,
                "lr_scheduler_type": "cosine",
                "seed": 42,
                "report_to": "none",
                "dataset_text_field": "text",
                "packing": False,
                "max_seq_length": max_seq_length,
                "max_length": max_seq_length,
                **eval_kwargs,
            },
        )
        sft_trainer_kwargs = _filter_supported_kwargs(
            SFTTrainer,
            {
                "model": model,
                "train_dataset": train_ds,
                **({"eval_dataset": eval_ds} if eval_ds is not None else {}),
                "dataset_text_field": "text",
                "max_seq_length": max_seq_length,
                "packing": False,
                "args": SFTConfig(**sft_cfg_kwargs),
                **_tokenizer_kwarg(SFTTrainer, tokenizer),
            },
        )
        trainer = SFTTrainer(**sft_trainer_kwargs)
        trainer.train()
    elif not export_only:
        os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
        try:
            from unsloth import PatchDPOTrainer

            PatchDPOTrainer()
        except Exception:
            pass

        all_pref = build_orpo_records(samples, profile_cfg)
        pref_train_recs, pref_eval_recs = split_train_eval_records(
            all_pref, profile_cfg.training.eval_split_ratio
        )
        pref_rows = [
            {
                "prompt": format_chat_messages(
                    rec["prompt_messages"],
                    tokenizer=tokenizer,
                    add_generation_prompt=True,
                ),
                "chosen": rec["chosen"],
                "rejected": rec["rejected"],
            }
            for rec in pref_train_recs
        ]
        train_ds = Dataset.from_list(pref_rows)
        eval_ds = (
            Dataset.from_list(
                [
                    {
                        "prompt": format_chat_messages(
                            rec["prompt_messages"],
                            tokenizer=tokenizer,
                            add_generation_prompt=True,
                        ),
                        "chosen": rec["chosen"],
                        "rejected": rec["rejected"],
                    }
                    for rec in pref_eval_recs
                ]
            )
            if pref_eval_recs
            else None
        )

        def _build_and_train(cfg_cls: Any, trainer_cls: Any, impl_name: str) -> Any:
            console.print(f"[bold cyan]Preference trainer:[/bold cyan] {impl_name}")
            eval_kwargs: dict[str, Any] = {}
            if eval_ds is not None:
                steps_n = max(5, profile_cfg.training.eval_steps)
                eval_kwargs = {
                    "eval_strategy": "steps",
                    "evaluation_strategy": "steps",
                    "eval_steps": steps_n,
                    "save_strategy": "steps",
                    "save_steps": steps_n,
                    "save_total_limit": 2,
                    "load_best_model_at_end": profile_cfg.training.load_best_model_at_end,
                    "metric_for_best_model": "eval_loss",
                    "greater_is_better": False,
                }
            cfg_kwargs = _filter_supported_kwargs(
                cfg_cls,
                {
                    "output_dir": str(output_dir / "checkpoints"),
                    "per_device_train_batch_size": batch_size,
                    "gradient_accumulation_steps": grad_accum,
                    "warmup_ratio": 0.05,
                    "num_train_epochs": epochs,
                    "learning_rate": profile_cfg.training.orpo_learning_rate,
                    "beta": profile_cfg.training.orpo_beta,
                    "max_length": max_seq_length,
                    "max_prompt_length": max(512, max_seq_length // 2),
                    "fp16": use_fp16,
                    "bf16": use_bf16,
                    "logging_steps": 1,
                    "optim": "adamw_8bit",
                    "lr_scheduler_type": "cosine",
                    "remove_unused_columns": False,
                    "seed": 42,
                    "report_to": "none",
                    **eval_kwargs,
                },
            )
            tr_kwargs = _filter_supported_kwargs(
                trainer_cls,
                {
                    "model": model,
                    "ref_model": None,
                    "train_dataset": train_ds,
                    **({"eval_dataset": eval_ds} if eval_ds is not None else {}),
                    "args": cfg_cls(**cfg_kwargs),
                    **_tokenizer_kwarg(trainer_cls, tokenizer),
                },
            )
            pref_trainer = trainer_cls(**tr_kwargs)
            pref_trainer.train()
            return pref_trainer

        if stage == "dpo":
            from trl import DPOConfig, DPOTrainer

            trainer = _build_and_train(DPOConfig, DPOTrainer, "trl.DPOTrainer")
        else:
            ORPOConfig, ORPOTrainer, trainer_impl = _import_orpo_classes()
            try:
                trainer = _build_and_train(ORPOConfig, ORPOTrainer, trainer_impl)
            except (ImportError, TypeError, AttributeError, KeyError) as exc:
                console.print(
                    f"[bold yellow]{trainer_impl} failed ({type(exc).__name__}: {exc}); "
                    f"falling back to Unsloth-patched trl.DPOTrainer...[/bold yellow]"
                )
                traceback.print_exc()
                from trl import DPOConfig, DPOTrainer

                trainer = _build_and_train(
                    DPOConfig, DPOTrainer, "trl.DPOTrainer (auto-fallback)"
                )

    if trainer is not None:
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ordered_exports = (
        ["lora"] + [f for f in export_formats if f != "lora"]
        if "lora" in export_formats
        else list(export_formats)
    )
    for fmt in ordered_exports:
        if fmt != "lora":
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if fmt == "lora":
            adapter_dir = output_dir / "lora_adapter"
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            console.print(f"[bold green]Saved LoRA adapter[/bold green] -> {adapter_dir}")
        elif fmt == "gguf_q5_k_m":
            gguf_dir = output_dir / "gguf_q5_k_m"
            model.save_pretrained_gguf(
                str(gguf_dir), tokenizer, quantization_method="q5_k_m"
            )
            from src.factory.register_ollama import generate_modelfile

            gguf_files = sorted(gguf_dir.glob("*.gguf"))
            target_gguf = gguf_files[0] if gguf_files else (gguf_dir / f"{profile_cfg.profile}_Q5_K_M.gguf")
            mf_path = gguf_dir / f"{profile_cfg.profile}.Modelfile"
            mf_path.write_text(generate_modelfile(target_gguf, profile_cfg), encoding="utf-8")
            console.print(f"[bold green]Exported Q5_K_M GGUF[/bold green] -> {gguf_dir} (+ Modelfile)")
        elif fmt == "gguf_q8_0":
            gguf_dir = output_dir / "gguf_q8_0"
            model.save_pretrained_gguf(
                str(gguf_dir), tokenizer, quantization_method="q8_0"
            )
            from src.factory.register_ollama import generate_modelfile

            gguf_files = sorted(gguf_dir.glob("*.gguf"))
            target_gguf = gguf_files[0] if gguf_files else (gguf_dir / f"{profile_cfg.profile}_Q8_0.gguf")
            mf_path = gguf_dir / f"{profile_cfg.profile}.Modelfile"
            mf_path.write_text(generate_modelfile(target_gguf, profile_cfg), encoding="utf-8")
            console.print(f"[bold green]Exported Q8_0 GGUF[/bold green] -> {gguf_dir} (+ Modelfile)")
        elif fmt == "merged_16bit":
            merged_dir = output_dir / "merged_16bit"
            model.save_pretrained_merged(
                str(merged_dir), tokenizer, save_method="merged_16bit"
            )
            console.print(f"[bold green]Exported merged 16-bit[/bold green] -> {merged_dir}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unsloth QLoRA SFT/ORPO trainer driven by profile YAML rules."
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
        "--stage",
        type=str,
        choices=["sft", "orpo", "dpo"],
        required=True,
        help="Training stage: sft, orpo, or dpo.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Input StyleTransferSample JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for checkpoints and exported LoRA/GGUF weights.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Base 4-bit model ID/path (defaults to env train_hardware.base_model).",
    )
    parser.add_argument(
        "--resume-adapter",
        type=Path,
        default=None,
        help="Optional Stage-1 LoRA adapter directory to continue into ORPO.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Override max_seq_length from profile training config.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=None,
        help="Override training epochs from profile training config.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Per-device train batch size (default 1 for T4/12GB VRAM).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["auto", "fp16", "bf16"],
        help="Precision mode (auto selects fp16 on Colab T4, bf16 on sm_80+).",
    )
    parser.add_argument(
        "--export",
        type=str,
        default="lora",
        help="Comma-separated exports: lora,gguf_q5_k_m,gguf_q8_0,merged_16bit",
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
        help="Validate dataset formatting and config without loading GPU weights.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip training and export --resume-adapter into --export formats.",
    )
    args = parser.parse_args()

    profile_cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)
    env_cfg = load_env_config(path=args.env_config)

    dataset_path = args.dataset or (
        DEFAULT_PROJECT_ROOT
        / env_cfg.paths.processed_dir
        / f"{args.profile}_dataset.jsonl"
    )
    output_dir = args.output_dir or (
        DEFAULT_PROJECT_ROOT / "outputs" / f"{args.profile}_{args.stage}"
    )
    model_name = args.model_name or env_cfg.train_hardware.base_model
    max_seq_length = args.max_seq_length or profile_cfg.training.max_seq_length
    epochs = (
        args.epochs
        if args.epochs is not None
        else (
            float(profile_cfg.training.sft_epochs)
            if args.stage == "sft"
            else float(profile_cfg.training.orpo_epochs)
        )
    )
    dtype_name = args.dtype or env_cfg.train_hardware.dtype
    export_formats = parse_export_formats(args.export)

    code = run_training(
        profile_cfg=profile_cfg,
        stage=args.stage,
        dataset_path=dataset_path,
        output_dir=output_dir,
        model_name=model_name,
        resume_adapter=args.resume_adapter,
        max_seq_length=max_seq_length,
        epochs=epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        dtype_name=dtype_name,
        export_formats=export_formats,
        dry_run=args.dry_run,
        export_only=args.export_only,
    )
    if code != 0:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
