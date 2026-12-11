"""Generate profile-tuned Ollama Modelfile from a trained GGUF and register it via `ollama create`."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from src.common.config import DEFAULT_PROJECT_ROOT, ProfileConfig, load_profile_config

QWEN3_NOTHINK_TEMPLATE = (
    '{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}'
    '{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}'
    '<|im_start|>assistant\n<think>\n\n</think>\n\n'
)


def generate_modelfile(
    gguf_path: Path | None,
    profile_cfg: ProfileConfig,
    *,
    num_ctx: int = 4096,
    lora_adapter_path: Path | None = None,
    base_ollama_model: str = "qwen3:8b",
) -> str:
    """Build an Ollama Modelfile locking in profile sampling params and system prompt."""
    inf = profile_cfg.inference
    system_prompt = profile_cfg.prompts["system_rewrite"].strip().replace('"""', '\\"""')

    lines: list[str] = [
        "# Qwen3 enable_thinking=False ChatML parity Modelfile",
        "# Serial 12GB VRAM tip: run `ollama stop <stage1_14b_model>` before running this Q8_0 stylist.",
    ]
    if lora_adapter_path is not None:
        lines.append(f"FROM {base_ollama_model}")
        lines.append(f"ADAPTER {lora_adapter_path.resolve()}")
    elif gguf_path is not None:
        lines.append(f"FROM {gguf_path.resolve()}")
    else:
        raise ValueError("Either gguf_path or lora_adapter_path must be provided.")

    lines.extend(
        [
            "",
            f'TEMPLATE """{QWEN3_NOTHINK_TEMPLATE}"""',
            "",
            f'SYSTEM """{system_prompt}"""',
            "",
            f"PARAMETER temperature {inf.temperature}",
            f"PARAMETER top_p {inf.top_p}",
            f"PARAMETER min_p {inf.min_p}",
            f"PARAMETER repeat_penalty {inf.repetition_penalty}",
            f"PARAMETER num_ctx {num_ctx}",
            'PARAMETER stop "<|im_end|>"',
            'PARAMETER stop "<|endoftext|>"',
            "",
        ]
    )
    return "\n".join(lines)


def download_gguf_from_gdrive(file_id: str, dest_path: Path) -> Path:
    """Download a Colab-exported GGUF file from Google Drive via `gdrive readonly download`."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("gdrive") is None:
        raise FileNotFoundError(
            "`gdrive` CLI not found on PATH; download the GGUF manually and pass --gguf."
        )
    subprocess.run(
        ["gdrive", "readonly", "download", file_id, "--out", str(dest_path)],
        check=True,
    )
    return dest_path


def register_ollama_model(model_name: str, modelfile_path: Path) -> str:
    """Register the GGUF + Modelfile into local Ollama via `ollama create`."""
    if shutil.which("ollama") is None:
        raise FileNotFoundError("`ollama` CLI not found on PATH.")
    subprocess.run(
        ["ollama", "create", model_name, "-f", str(modelfile_path)],
        check=True,
    )
    proc = subprocess.run(
        ["ollama", "list"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register a Colab-exported GGUF model into local Ollama with profile params."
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
        "--model-name",
        type=str,
        required=True,
        help="Target Ollama model tag (e.g. style-rewriter).",
    )
    parser.add_argument(
        "--gguf",
        type=Path,
        default=None,
        help="Local path to the exported .gguf file.",
    )
    parser.add_argument(
        "--from-gdrive",
        type=str,
        default=None,
        help="Google Drive file ID of the exported .gguf to download automatically.",
    )
    parser.add_argument(
        "--lora-adapter",
        type=Path,
        default=None,
        help="Optional local LoRA adapter directory (uses ADAPTER directive in Modelfile).",
    )
    parser.add_argument(
        "--base-ollama-model",
        type=str,
        default="qwen3:8b",
        help="Base Ollama model tag when registering via --lora-adapter.",
    )
    parser.add_argument(
        "--modelfile-out",
        type=Path,
        default=None,
        help="Output path for the generated Modelfile.",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=4096,
        help="Ollama context window size.",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "configs",
        help="Directory containing <profile>_rules.yaml.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and print Modelfile without calling `ollama create`.",
    )
    args = parser.parse_args()

    if not args.gguf and not args.from_gdrive and not args.lora_adapter:
        parser.error(
            "Provide one of --gguf <path>, --from-gdrive <FILE_ID>, or --lora-adapter <dir>."
        )

    console = Console()
    profile_cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)

    gguf_path: Path | None = None
    if args.lora_adapter is None:
        gguf_path = args.gguf or (
            DEFAULT_PROJECT_ROOT / "outputs" / "gguf" / f"{args.model_name}.gguf"
        )
        if args.from_gdrive and not args.dry_run:
            console.print(
                f"[bold cyan]Downloading GGUF from Google Drive ({args.from_gdrive})...[/bold cyan]"
            )
            download_gguf_from_gdrive(args.from_gdrive, gguf_path)

        if not args.dry_run and not gguf_path.exists():
            raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
    elif not args.dry_run and not args.lora_adapter.exists():
        raise FileNotFoundError(f"LoRA adapter directory not found: {args.lora_adapter}")

    modelfile_path = args.modelfile_out or (
        DEFAULT_PROJECT_ROOT / "outputs" / "gguf" / f"{args.model_name}.Modelfile"
    )
    modelfile_path.parent.mkdir(parents=True, exist_ok=True)
    content = generate_modelfile(
        gguf_path,
        profile_cfg,
        num_ctx=args.num_ctx,
        lora_adapter_path=args.lora_adapter,
        base_ollama_model=args.base_ollama_model,
    )
    modelfile_path.write_text(content, encoding="utf-8")

    if args.dry_run:
        console.print(
            Panel(
                content,
                title=f"Modelfile Dry-Run -> {modelfile_path}",
                expand=False,
            )
        )
        return

    ollama_list_out = register_ollama_model(args.model_name, modelfile_path)
    console.print(
        Panel(
            f"[bold green]Registered Ollama model:[/bold green] {args.model_name}\n"
            f"[bold cyan]Modelfile:[/bold cyan] {modelfile_path}\n\n"
            f"{ollama_list_out.strip()}",
            title="Ollama Registration Complete",
            expand=False,
        )
    )


if __name__ == "__main__":
    main()
