"""Export profile datasets and QLoRA configs for LLaMA-Factory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    ProfileConfig,
    load_env_config,
    load_profile_config,
)
from src.train.train_unsloth import (
    build_orpo_records,
    build_sft_records,
    load_style_samples,
)


def export_llamafactory_bundle(
    *,
    profile_cfg: ProfileConfig,
    dataset_path: Path,
    output_dir: Path,
    model_name: str,
    precision: str = "fp16",
) -> dict[str, Path]:
    """Write dataset_info.json, SFT/ORPO JSONL files, and LLaMA-Factory training YAMLs."""
    samples = load_style_samples(dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_records = build_sft_records(samples, profile_cfg)
    sft_rows: list[dict[str, str]] = []
    for rec in sft_records:
        msgs = rec["messages"]
        sft_rows.append(
            {
                "system": msgs[0]["content"],
                "instruction": msgs[1]["content"],
                "input": "",
                "output": msgs[2]["content"],
            }
        )

    orpo_records = build_orpo_records(samples, profile_cfg)
    orpo_rows: list[dict[str, str]] = []
    for rec in orpo_records:
        pmsgs = rec["prompt_messages"]
        orpo_rows.append(
            {
                "system": pmsgs[0]["content"],
                "instruction": pmsgs[1]["content"],
                "input": "",
                "chosen": rec["chosen"],
                "rejected": rec["rejected"],
            }
        )

    sft_file = output_dir / "sft_data.jsonl"
    orpo_file = output_dir / "orpo_data.jsonl"
    sft_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n",
        encoding="utf-8",
    )
    orpo_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in orpo_rows)
        + ("\n" if orpo_rows else ""),
        encoding="utf-8",
    )

    sft_key = f"{profile_cfg.profile}_sft"
    orpo_key = f"{profile_cfg.profile}_orpo"
    dataset_info: dict[str, Any] = {
        sft_key: {
            "file_name": sft_file.name,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        },
        orpo_key: {
            "file_name": orpo_file.name,
            "ranking": True,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "chosen": "chosen",
                "rejected": "rejected",
                "system": "system",
            },
        },
    }
    dataset_info_file = output_dir / "dataset_info.json"
    dataset_info_file.write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    use_fp16 = precision.lower() == "fp16"
    use_bf16 = precision.lower() == "bf16"
    lora_target = ",".join(profile_cfg.training.target_modules)

    common_cfg: dict[str, Any] = {
        "model_name_or_path": model_name,
        "quantization_bit": 4,
        "quantization_method": "bitsandbytes",
        "finetuning_type": "lora",
        "lora_rank": profile_cfg.training.lora_r,
        "lora_alpha": profile_cfg.training.lora_alpha,
        "lora_dropout": profile_cfg.training.lora_dropout,
        "lora_target": lora_target,
        "template": "qwen3_nothink",
        "dataset_dir": str(output_dir),
        "cutoff_len": profile_cfg.training.max_seq_length,
        "overwrite_cache": True,
        "preprocessing_num_workers": 4,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "logging_steps": 5,
        "save_steps": 100,
        "plot_loss": True,
        "overwrite_output_dir": True,
        "fp16": use_fp16,
        "bf16": use_bf16,
    }

    sft_yaml = {
        **common_cfg,
        "stage": "sft",
        "do_train": True,
        "dataset": sft_key,
        "learning_rate": profile_cfg.training.learning_rate,
        "num_train_epochs": float(profile_cfg.training.sft_epochs),
        "output_dir": f"saves/{profile_cfg.profile}/lora/sft",
    }
    orpo_yaml = {
        **common_cfg,
        "stage": "orpo",
        "do_train": True,
        "dataset": orpo_key,
        "pref_beta": profile_cfg.training.orpo_beta,
        "pref_loss": "orpo",
        "learning_rate": profile_cfg.training.orpo_learning_rate,
        "num_train_epochs": float(profile_cfg.training.orpo_epochs),
        "output_dir": f"saves/{profile_cfg.profile}/lora/orpo",
    }

    sft_yaml_file = output_dir / f"{profile_cfg.profile}_sft.yaml"
    orpo_yaml_file = output_dir / f"{profile_cfg.profile}_orpo.yaml"
    sft_yaml_file.write_text(
        yaml.safe_dump(sft_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    orpo_yaml_file.write_text(
        yaml.safe_dump(orpo_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    return {
        "dataset_info": dataset_info_file,
        "sft_data": sft_file,
        "orpo_data": orpo_file,
        "sft_yaml": sft_yaml_file,
        "orpo_yaml": orpo_yaml_file,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export LLaMA-Factory dataset_info.json, JSONL, and SFT/ORPO YAMLs."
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
        "--dataset",
        type=Path,
        default=None,
        help="Input StyleTransferSample JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target output directory for LLaMA-Factory bundle.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp16", "bf16"],
        default="fp16",
        help="Training precision flag in exported YAML (fp16 for Colab T4, bf16 for sm_80+).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Override base model name/path.",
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
    args = parser.parse_args()

    profile_cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)
    env_cfg = load_env_config(path=args.env_config)
    dataset_path = args.dataset or (
        DEFAULT_PROJECT_ROOT
        / env_cfg.paths.processed_dir
        / f"{args.profile}_dataset.jsonl"
    )
    output_dir = args.output_dir or (
        DEFAULT_PROJECT_ROOT / "outputs" / "llamafactory" / args.profile
    )
    model_name = args.model_name or env_cfg.train_hardware.base_model

    paths = export_llamafactory_bundle(
        profile_cfg=profile_cfg,
        dataset_path=dataset_path,
        output_dir=output_dir,
        model_name=model_name,
        precision=args.precision,
    )
    Console().print(
        f"[bold green]Exported LLaMA-Factory bundle[/bold green] -> {output_dir}\n"
        + "\n".join(f"  {k}: {v.name}" for k, v in paths.items())
    )


if __name__ == "__main__":
    main()
