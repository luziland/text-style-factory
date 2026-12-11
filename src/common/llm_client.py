"""Domain-agnostic async OpenAI-compatible client, JSONL checkpointer, and reverse synthesizer."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Protocol
import random

import httpx2
import openai

from src.common.config import DegradationRouteSpec, LLMConfig, ProfileConfig
from src.common.mask_guard import LOOSE_TOKEN_PATTERN, TOKEN_PATTERN, MaskGuard
from src.common.schema import InterimChunk, StyleTransferSample
from src.common.typography import (
    check_trailing_colon_preserved,
    corrupt_typography_and_syntax,
    detect_prompt_or_error_leak,
    normalize_cjk_typography,
)

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_OPEN_TAIL_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_THINK_CLOSE_HEAD_RE = re.compile(r"^[\s\S]*?</think>", re.IGNORECASE)
_NO_THINK_CMD_RE = re.compile(r"(?:^|\s)/no_think(?=\s|$)")
_OUTER_FENCE_RE = re.compile(r"\A```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n```\Z")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07")
_SYNTH_LOOSE_TOKEN_RE = re.compile(
    r"⟪\s*([A-Z0-9]+(?:_[A-Z0-9]+)*)\s*[:_\-\s]\s*(\d+)\s*⟫"
)


class LLMConnectionBlockedError(RuntimeError):
    """Raised when the configured LLM endpoint is unreachable or blocked by proxy/policy."""


def strip_thinking_artifacts(text: str) -> str:
    """Remove model thinking tags, soft switches, and accidental outer markdown fences."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        cleaned = _THINK_OPEN_TAIL_RE.sub("", cleaned)
    if "</think>" in cleaned.lower():
        cleaned = _THINK_CLOSE_HEAD_RE.sub("", cleaned)
    cleaned = _NO_THINK_CMD_RE.sub("", cleaned).strip()
    fence_match = _OUTER_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


class AsyncRateLimiter:
    """Coroutine-safe minimum-interval rate limiter."""

    def __init__(self, requests_per_minute: int) -> None:
        self.min_interval = (
            60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        )
        self._lock = asyncio.Lock()
        self._last_request_ts = 0.0

    async def acquire(self) -> None:
        if self.min_interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_request_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request_ts = time.monotonic()


class JSONLCheckpointer:
    """Line-hash JSONL checkpointer with crash-recovery prefix repair."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.dropped_path = output_path.with_suffix(output_path.suffix + ".dropped.jsonl")
        self.completed_hashes: set[str] = set()
        self.dropped_hashes: set[str] = set()
        self.repaired_lines = 0
        self._write_lock = asyncio.Lock()
        self._load_existing()

    @staticmethod
    def compute_line_hash(raw_line: str) -> str:
        """Compute deterministic SHA-256 hash for a single interim JSONL line."""
        normalized = raw_line.rstrip("\r\n")
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def _load_existing(self) -> None:
        if not self.output_path.exists():
            return

        valid_lines: list[str] = []
        needs_rewrite = False
        raw_lines = self.output_path.read_text(encoding="utf-8").splitlines()

        for raw in raw_lines:
            stripped = raw.strip()
            if not stripped:
                needs_rewrite = True
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                self.repaired_lines += 1
                needs_rewrite = True
                continue
            if not isinstance(record, dict):
                self.repaired_lines += 1
                needs_rewrite = True
                continue
            valid_lines.append(stripped)
            meta = record.get("meta")
            if isinstance(meta, dict) and isinstance(meta.get("line_hash"), str):
                self.completed_hashes.add(meta["line_hash"])

        if needs_rewrite:
            content = "\n".join(valid_lines) + ("\n" if valid_lines else "")
            self.output_path.write_text(content, encoding="utf-8")

        if self.dropped_path.exists():
            for raw in self.dropped_path.read_text(encoding="utf-8").splitlines():
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and isinstance(rec.get("line_hash"), str):
                    self.dropped_hashes.add(rec["line_hash"])

    def is_completed(self, line_hash: str) -> bool:
        return line_hash in self.completed_hashes

    def is_seen(self, line_hash: str) -> bool:
        return line_hash in self.completed_hashes or line_hash in self.dropped_hashes

    async def record_drop(self, line_hash: str, reason: str) -> None:
        """Record a permanently dropped chunk hash so resumes skip it."""
        if not line_hash:
            return
        payload = json.dumps({"line_hash": line_hash, "reason": reason}, ensure_ascii=False) + "\n"
        async with self._write_lock:
            self.dropped_path.parent.mkdir(parents=True, exist_ok=True)
            with self.dropped_path.open("a", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
            self.dropped_hashes.add(line_hash)

    async def append(self, sample: StyleTransferSample) -> None:
        """Append one verified sample atomically and record its hash."""
        line_hash = str(sample.meta.get("line_hash", ""))
        payload = sample.model_dump_json() + "\n"
        async with self._write_lock:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
            if line_hash:
                self.completed_hashes.add(line_hash)


class CompletionClient(Protocol):
    """Minimal async chat-completion protocol shared by live and mock clients."""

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
    ) -> str: ...


class AsyncLLMClient:
    """Async OpenAI-compatible client with thinking suppression, rate limit, and retries."""

    def __init__(
        self,
        llm_cfg: LLMConfig,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.cfg = llm_cfg
        self._client = openai.AsyncOpenAI(
            api_key=llm_cfg.api_key,
            base_url=llm_cfg.base_url,
            timeout=float(llm_cfg.timeout_seconds),
            max_retries=0,
            http_client=http_client,
        )
        self._semaphore = asyncio.Semaphore(max(1, llm_cfg.max_concurrency))
        self._rate_limiter = AsyncRateLimiter(llm_cfg.requests_per_minute)

    async def close(self) -> None:
        await self._client.close()

    def _build_extra_body(
        self, caller_extra: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        merged: dict[str, Any] = {}
        if self.cfg.disable_thinking and self.cfg.extra_body:
            merged.update(self.cfg.extra_body)
        if caller_extra:
            merged.update(caller_extra)
        return merged or None

    def _prepare_user_prompt(self, user_prompt: str) -> str:
        if (
            self.cfg.disable_thinking
            and self.cfg.append_no_think_soft_switch
            and "/no_think" not in user_prompt
        ):
            return f"{user_prompt.rstrip()}\n/no_think"
        return user_prompt

    @staticmethod
    def _is_blocked_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        status = getattr(exc, "status_code", None)
        return status == 403 or "not allowed" in msg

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
        del purpose  # Used only by MockSynthesisClient
        prepared_user = self._prepare_user_prompt(user_prompt)
        merged_extra = self._build_extra_body(extra_body)
        effective_max_tokens = max_tokens or self.cfg.max_tokens

        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                async with self._semaphore:
                    await self._rate_limiter.acquire()
                    response = await self._client.chat.completions.create(
                        model=self.cfg.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prepared_user},
                        ],
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=effective_max_tokens,
                        extra_body=merged_extra,
                    )
                content = response.choices[0].message.content or ""
                return strip_thinking_artifacts(content)
            except (
                openai.PermissionDeniedError,
                openai.AuthenticationError,
                openai.BadRequestError,
            ) as exc:
                if self._is_blocked_error(exc):
                    raise LLMConnectionBlockedError(
                        f"Endpoint {self.cfg.base_url} blocked ({exc})"
                    ) from exc
                raise
            except openai.APIStatusError as exc:
                if self._is_blocked_error(exc):
                    raise LLMConnectionBlockedError(
                        f"Endpoint {self.cfg.base_url} blocked ({exc})"
                    ) from exc
                if exc.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise
                last_exc = exc
            except (
                openai.APITimeoutError,
                openai.RateLimitError,
                openai.APIConnectionError,
            ) as exc:
                if self._is_blocked_error(exc):
                    raise LLMConnectionBlockedError(
                        f"Endpoint {self.cfg.base_url} blocked ({exc})"
                    ) from exc
                last_exc = exc

            if attempt < self.cfg.max_retries:
                await asyncio.sleep(min(2**attempt, 8))

        assert last_exc is not None
        if isinstance(last_exc, openai.APIConnectionError):
            raise LLMConnectionBlockedError(
                f"Failed to connect to {self.cfg.base_url}: {last_exc}"
            ) from last_exc
        raise last_exc


class OllamaCLIClient:
    """Async wrapper invoking local `ollama run` CLI without HTTP proxy routing."""

    def __init__(
        self,
        model: str,
        *,
        timeout_seconds: int = 300,
        keepalive: str = "30m",
        disable_thinking: bool = True,
        append_no_think_soft_switch: bool = True,
        include_system_in_prompt: bool = False,
        max_concurrency: int = 1,
    ) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.keepalive = keepalive
        self.disable_thinking = disable_thinking
        self.append_no_think_soft_switch = append_no_think_soft_switch
        self.include_system_in_prompt = include_system_in_prompt
        self.max_concurrency = max(1, max_concurrency)
        self._semaphore = asyncio.Semaphore(self.max_concurrency)

    async def close(self) -> None:
        """No persistent network connections to close."""
        return None

    def _prepare_user_prompt(self, user_prompt: str) -> str:
        if (
            self.disable_thinking
            and self.append_no_think_soft_switch
            and "/no_think" not in user_prompt
        ):
            return f"{user_prompt.rstrip()}\n/no_think"
        return user_prompt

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
        del temperature, top_p, max_tokens, extra_body, purpose
        prompt_text = user_prompt
        if self.include_system_in_prompt and system_prompt.strip():
            prompt_text = f"[系统要求]\n{system_prompt.strip()}\n\n{user_prompt.lstrip()}"
        prepared_user = self._prepare_user_prompt(prompt_text)
        cmd = [
            "ollama",
            "run",
            "--nowordwrap",
            "--keepalive",
            self.keepalive,
        ]
        if self.disable_thinking:
            cmd.append("--think=false")
        cmd.extend([self.model, prepared_user])
        async with self._semaphore:
            last_err = ""
            for attempt in range(2):
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                except FileNotFoundError as exc:
                    raise LLMConnectionBlockedError(
                        "`ollama` CLI binary not found on PATH"
                    ) from exc

                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        proc.communicate(), timeout=self.timeout_seconds
                    )
                except asyncio.TimeoutError as exc:
                    proc.kill()
                    await proc.communicate()
                    last_err = f"`ollama run {self.model}` timed out after {self.timeout_seconds}s"
                    if attempt == 0:
                        continue
                    raise RuntimeError(last_err) from exc

                if proc.returncode == 0:
                    raw = stdout_bytes.decode("utf-8", errors="replace").replace("\r", "")
                    cleaned = _ANSI_ESCAPE_RE.sub("", raw)
                    return strip_thinking_artifacts(cleaned)

                err_txt = _ANSI_ESCAPE_RE.sub(
                    "", stderr_bytes.decode("utf-8", errors="replace")
                ).strip()
                last_err = f"`ollama run {self.model}` exited with {proc.returncode}: {err_txt}"
                if any(
                    conn_tok in err_txt.lower()
                    for conn_tok in ("could not connect", "connection refused", "no such file")
                ):
                    raise LLMConnectionBlockedError(last_err)
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise RuntimeError(last_err)

        raise RuntimeError(last_err)


class MockSynthesisClient:
    """Offline deterministic client for verifying synthesis, Guard loops, and checkpointing."""

    def __init__(self, ai_cliche_blacklist: list[str] | None = None) -> None:
        self.cliches = ai_cliche_blacklist or [
            "值得注意的是",
            "与此同时",
            "不仅",
            "而且",
            "总而言之",
        ]
        self.calls = 0

    @staticmethod
    def _extract_body(user_prompt: str) -> str:
        parts = user_prompt.strip().split("\n\n", 1)
        return parts[1].strip() if len(parts) > 1 else user_prompt.strip()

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
        del system_prompt, temperature, top_p, max_tokens, extra_body
        self.calls += 1
        body = self._extract_body(user_prompt)
        c0 = self.cliches[3] if len(self.cliches) > 3 else "值得注意的是"
        c1 = self.cliches[2] if len(self.cliches) > 2 else "与此同时"
        c2 = self.cliches[4] if len(self.cliches) > 4 else "总而言之"

        if purpose == "synth_rejected":
            return (
                f"在当今极具深远意义的探索语境之下，该方案极大程度地赋能了整体架构的跨越式飞跃，"
                f"进而构筑起不可估量的关键基石：\n{body}\n"
                f"这一突破性举措无疑为后续范式演进铺就了令人瞩目的坚实道路。"
            )
        return (
            f"{c0}，在实际推进过程中，不仅上述机制展现出了显著的协同价值，"
            f"而且{c1}，以下核心过程也得到了系统呈现：\n{body}\n"
            f"{c2}，该部分为后续环节提供了重要支撑。"
        )


@dataclass
class SynthesisStats:
    """Summary counters and produced samples for a synthesis batch."""

    total_seen: int = 0
    skipped_checkpoint: int = 0
    synthesized: int = 0
    dropped_guard_failures: int = 0
    samples: list[StyleTransferSample] = field(default_factory=list)


def compute_unmasked_char_overlap(masked_a: str, masked_b: str) -> float:
    """Compute character-level similarity ignoring mask tokens and whitespace."""
    plain_a = re.sub(r"\s+", "", TOKEN_PATTERN.sub("", masked_a))
    plain_b = re.sub(r"\s+", "", TOKEN_PATTERN.sub("", masked_b))
    if not plain_a or not plain_b:
        return 0.0
    return float(SequenceMatcher(None, plain_a, plain_b).ratio())


def count_slop_pattern_hits(
    text: str, categories_map: dict[str, list[str]]
) -> tuple[int, list[str], list[str]]:
    """Count regex/phrase hits and distinct matched categories from a declarative pattern map."""
    if not text or not categories_map:
        return 0, [], []
    total_hits = 0
    matched_cats: list[str] = []
    matched_snips: list[str] = []
    for cat_name, patterns in categories_map.items():
        cat_hit = False
        for pat_str in patterns:
            if not pat_str:
                continue
            try:
                pat = re.compile(pat_str)
            except re.error:
                pat = re.compile(re.escape(pat_str))
            m = pat.search(text)
            if m:
                total_hits += 1
                cat_hit = True
                if len(matched_snips) < 12:
                    matched_snips.append(m.group(0)[:24])
        if cat_hit:
            matched_cats.append(cat_name)
    return total_hits, matched_cats, matched_snips


def strip_clean_connectors(text: str, patterns: list[str]) -> str:
    """Clean stray editorial transition fillers configured by the profile before synthesis."""
    if not text or not patterns:
        return text
    cleaned = text
    for pat_str in patterns:
        if not pat_str:
            continue
        try:
            pat = re.compile(pat_str)
        except re.error:
            continue
        cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def build_timid_synonym_swap_negative(
    slop_draft: str,
    swaps: list[list[str]],
    guard: MaskGuard,
    *,
    seed: int = 0,
    max_swaps: int = 10,
) -> tuple[str, int]:
    """Construct an anti-lazy hard negative by swapping surface words while keeping slop structure."""
    if not slop_draft or not swaps:
        return slop_draft, 0
    ctx = guard.mask(slop_draft)
    working = ctx.masked_text
    pairs = [pair for pair in swaps if isinstance(pair, list) and len(pair) >= 2 and pair[0] and pair[1] and pair[0] != pair[1]]
    if not pairs:
        return slop_draft, 0

    rng = random.Random(seed)
    # Apply longest multi-word cliché swaps first inside shuffled order so multi-word phrases aren't shadowed.
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda p: len(p[0]), reverse=True)

    swap_count = 0
    for src_term, dst_term in shuffled:
        if src_term in working and dst_term not in working:
            working = working.replace(src_term, dst_term, 1)
            swap_count += 1
            if swap_count >= max_swaps:
                break

    unmasked = guard.unmask(working, ctx)
    return unmasked, swap_count


class DatasetSynthesizer:
    """Domain-agnostic reverse-synthesis pipeline with anti-copy & MaskGuard gates."""

    def __init__(
        self,
        client: CompletionClient,
        profile_cfg: ProfileConfig,
        llm_cfg: LLMConfig | None = None,
        guard: MaskGuard | None = None,
        is_mock: bool = False,
        programmatic_bad_ratio: float | None = None,
    ) -> None:
        self.client = client
        self.profile_cfg = profile_cfg
        self.llm_cfg = llm_cfg or LLMConfig()
        self.guard = guard or MaskGuard.from_profile(profile_cfg)
        self.is_mock = is_mock
        self.programmatic_bad_ratio_override = programmatic_bad_ratio
        self.programmatic_bad_ratio = (
            programmatic_bad_ratio
            if programmatic_bad_ratio is not None
            else profile_cfg.synthesis.programmatic_bad_ratio
        )

    def _render_prompt(self, key: str, **kwargs: Any) -> str:
        template = self.profile_cfg.prompts.get(key)
        if not template:
            raise KeyError(
                f"Prompt '{key}' missing in profile '{self.profile_cfg.profile}'"
            )
        return template.format(**kwargs).strip()

    @staticmethod
    def _sanitize_rejected(text: str) -> str:
        """Strip any leftover broken mask brackets from rejected samples."""
        cleaned = LOOSE_TOKEN_PATTERN.sub("", text)
        return cleaned.replace("⟪", "").replace("⟫", "").strip()

    def _select_degradation_routes(
        self, line_hash: str
    ) -> list[DegradationRouteSpec]:
        routes = self.profile_cfg.synthesis.degradation_routes
        if not routes:
            return []
        syn = self.profile_cfg.synthesis
        seed = int.from_bytes(
            hashlib.sha256(line_hash.encode("utf-8")).digest()[:8], "big"
        )
        rng = random.Random(seed)
        k_min = max(1, min(len(routes), syn.routes_per_chunk_min))
        k_max = max(k_min, min(len(routes), syn.routes_per_chunk_max))
        k = rng.randint(k_min, k_max)
        # Weighted sampling without replacement
        pool = list(routes)
        chosen: list[DegradationRouteSpec] = []
        for _ in range(k):
            weights = [max(0.01, r.weight) for r in pool]
            pick = rng.choices(pool, weights=weights, k=1)[0]
            chosen.append(pick)
            pool.remove(pick)
        return chosen

    def _use_programmatic_negative(self, line_hash: str) -> bool:
        if self.programmatic_bad_ratio <= 0.0:
            return False
        if self.programmatic_bad_ratio >= 1.0:
            return True
        bucket = (
            int.from_bytes(
                hashlib.sha256(f"neg:{line_hash}".encode("utf-8")).digest()[:4], "big"
            )
            / 2**32
        )
        return bucket < self.programmatic_bad_ratio

    def _select_synth_mode(
        self, line_hash: str, chunk_index: int | None = None
    ) -> str:
        mode_ratios = self.profile_cfg.synthesis.mode_ratios
        if not mode_ratios:
            return "legacy"
        # Deterministic 20-slot stratified cycle matching configured mode proportions.
        total_w = sum(max(0.0, v) for v in mode_ratios.values()) or 1.0
        names = list(mode_ratios.keys())
        counts = {
            k: max(0, round(20 * (max(0.0, mode_ratios[k]) / total_w)))
            for k in names
        }
        while sum(counts.values()) < 20 and names:
            counts[names[0]] += 1
        while sum(counts.values()) > 20 and names:
            heaviest = max(names, key=lambda k: counts[k])
            if counts[heaviest] > 0:
                counts[heaviest] -= 1
            else:
                break

        cycle: list[str] = []
        rem = dict(counts)
        if set(names) == {"heavy_slop_excision", "surgical_colloquial", "clean_conservation"} and counts.get("heavy_slop_excision") == 15 and counts.get("surgical_colloquial") == 3 and counts.get("clean_conservation") == 2:
            surgical_slots = {3, 9, 14}
            clean_slots = {6, 17}
            for s in range(20):
                if s in surgical_slots:
                    cycle.append("surgical_colloquial")
                elif s in clean_slots:
                    cycle.append("clean_conservation")
                else:
                    cycle.append("heavy_slop_excision")
        else:
            while any(v > 0 for v in rem.values()):
                for k in names:
                    if rem[k] > 0:
                        cycle.append(k)
                        rem[k] -= 1

        if not cycle:
            return "legacy"
        slot = (
            chunk_index % len(cycle)
            if chunk_index is not None
            else int.from_bytes(
                hashlib.sha256(f"mode:{line_hash}".encode("utf-8")).digest()[:4], "big"
            )
            % len(cycle)
        )
        return cycle[slot]

    def _build_heavy_style_directive(self, line_hash: str) -> tuple[str, list[str]]:
        pool = self.profile_cfg.synthesis.heavy_slop_style_pool
        if not pool:
            return "", []
        seed = int.from_bytes(
            hashlib.sha256(f"style:{line_hash}".encode("utf-8")).digest()[:8], "big"
        )
        rng = random.Random(seed)
        if len(pool) >= 3:
            open_spec, mid_spec, close_spec = rng.sample(pool, 3)
        else:
            open_spec = rng.choice(pool)
            mid_spec = rng.choice(pool)
            close_spec = rng.choice(pool)
        directive = (
            f"- 段首铺垫风格（{open_spec.id}·{open_spec.name}）：{open_spec.opening_hint}\n"
            f"- 中段骨架与口语风格（{mid_spec.id}·{mid_spec.name}）：{mid_spec.mid_hint}\n"
            f"- 段尾升华风格（{close_spec.id}·{close_spec.name}）：{close_spec.closing_hint}"
        )
        return directive, [open_spec.id, mid_spec.id, close_spec.id]

    def _select_negative_mode(self, line_hash: str, synth_mode: str) -> str:
        neg_ratios = self.profile_cfg.synthesis.negative_mode_ratios
        if self.programmatic_bad_ratio_override is not None or not neg_ratios:
            return (
                "programmatic_typography_corruption"
                if self._use_programmatic_negative(line_hash)
                else "llm_overstyled"
            )
        bucket = (
            int.from_bytes(
                hashlib.sha256(f"negmode:{line_hash}".encode("utf-8")).digest()[:4], "big"
            )
            / 2**32
        )
        if synth_mode == "clean_conservation":
            return "grammar_typo_corruption" if bucket < 0.70 else "llm_overstyled"
        total_w = sum(max(0.0, v) for v in neg_ratios.values()) or 1.0
        cum = 0.0
        for name, weight in neg_ratios.items():
            cum += max(0.0, weight) / total_w
            if bucket < cum:
                return name
        return list(neg_ratios.keys())[-1]

    async def synthesize_chunk(
        self,
        chunk: InterimChunk,
        line_hash: str,
        *,
        chunk_index: int | None = None,
    ) -> tuple[StyleTransferSample | None, str]:
        """Synthesize (input X, rejected Y_bad) for one chunk with typography parity & anti-copy."""
        typo_cfg = self.profile_cfg.typography
        syn_cfg = self.profile_cfg.synthesis

        raw_chosen = strip_clean_connectors(
            chunk.chosen, syn_cfg.clean_connector_strip_patterns
        )
        chosen_text = (
            normalize_cjk_typography(
                raw_chosen,
                guard=self.guard,
                latin_spacing=typo_cfg.latin_spacing,
            )
            if typo_cfg.enabled
            else raw_chosen
        )

        ctx = self.guard.mask(chosen_text)
        plain_y_len = len(re.sub(r"\s+", "", TOKEN_PATTERN.sub("", ctx.masked_text)))
        enforce_v3_gates = (not self.is_mock) and (
            plain_y_len >= syn_cfg.anti_copy_min_chars
        )

        chosen_slop_hits, chosen_slop_cats, _ = count_slop_pattern_hits(
            chosen_text, syn_cfg.slop_pattern_categories
        )

        synth_mode = (
            self._select_synth_mode(line_hash, chunk_index)
            if enforce_v3_gates
            else "legacy"
        )
        if synth_mode != "legacy" and chosen_slop_hits > 0:
            # Target Y must be clean prose without baked-in slop clichés.
            return None, f"Target prose already contains slop patterns: {chosen_slop_cats}"

        max_attempts = max(
            self.profile_cfg.inference.max_guard_retries + 1,
            syn_cfg.max_synth_attempts,
        )
        selected_routes = self._select_degradation_routes(line_hash)
        routes_instruction = "\n".join(
            f"- 路线 {r.id}（{r.name}）：{r.instruction}" for r in selected_routes
        ) or "- 改写为典型 AI 套话与连接词草稿。"

        accepted_x: str | None = None
        accepted_masked_x: str | None = None
        accepted_overlap = 0.0
        accepted_len_ratio = 1.0
        accepted_slop_hits = 0
        accepted_slop_cats: list[str] = []
        heavy_style_combo: list[str] = []
        last_errors: list[str] = []
        attempts_used = 0
        temp_bump = 0.0

        if synth_mode == "clean_conservation":
            attempts_used = 1
            seed_c = int.from_bytes(
                hashlib.sha256(f"clean:{line_hash}".encode("utf-8")).digest()[:4], "big"
            )
            rng_c = random.Random(seed_c)
            candidate_x = chosen_text
            stripped_lead = chosen_text.lstrip()
            fillers = [
                f
                for f in self.profile_cfg.ai_cliche_blacklist
                if 2 <= len(f) <= 5 and f in {"与此同时", "值得注意的是", "换言之", "具体而言"}
            ]
            # Strictly only prepend a transition filler when prose begins with pure CJK text.
            if (
                fillers
                and rng_c.random() < 0.45
                and re.match(r"^[\u4e00-\u9fff]", stripped_lead)
            ):
                filler = rng_c.choice(fillers)
                with_filler = f"{filler}，{stripped_lead}"
                cand_norm = (
                    normalize_cjk_typography(
                        with_filler,
                        guard=self.guard,
                        latin_spacing=typo_cfg.latin_spacing,
                    )
                    if typo_cfg.enabled
                    else with_filler
                )
                if self.guard.verify_pair(chosen_text, cand_norm, ctx=ctx).passed:
                    candidate_x = cand_norm
            accepted_x = candidate_x
            accepted_masked_x = self.guard.mask(candidate_x).masked_text
            accepted_overlap = round(
                compute_unmasked_char_overlap(ctx.masked_text, accepted_masked_x), 4
            )
            accepted_len_ratio = round(len(accepted_x) / max(1, len(chosen_text)), 4)
            in_hits, in_cats, _ = count_slop_pattern_hits(
                accepted_x, syn_cfg.slop_pattern_categories
            )
            accepted_slop_hits = in_hits
            accepted_slop_cats = in_cats
        else:
            if (
                synth_mode == "heavy_slop_excision"
                and "synth_heavy_slop_system" in self.profile_cfg.prompts
                and "synth_heavy_slop_user" in self.profile_cfg.prompts
            ):
                sys_key, user_key = "synth_heavy_slop_system", "synth_heavy_slop_user"
            elif (
                synth_mode == "surgical_colloquial"
                and "synth_surgical_colloquial_system" in self.profile_cfg.prompts
                and "synth_surgical_colloquial_user" in self.profile_cfg.prompts
            ):
                sys_key, user_key = (
                    "synth_surgical_colloquial_system",
                    "synth_surgical_colloquial_user",
                )
            else:
                sys_key, user_key = "synth_ai_input_system", "synth_ai_input_user"

            input_system = self._render_prompt(sys_key)
            user_template = self.profile_cfg.prompts.get(user_key, "")
            ends_with_colon = chosen_text.rstrip().endswith(("：", ":"))
            if ctx.mapping:
                mask_reminder = (
                    "必须 100% 逐个原样保留以下全部占位符（一个都不能删、也不能更改或新增）："
                    + ", ".join(ctx.mapping.keys())
                )
            else:
                mask_reminder = "本段不含任何占位符，输出正文严禁出现 ⟪ 或 ⟫ 字符。"

            style_directive = ""
            if synth_mode == "heavy_slop_excision":
                style_directive, heavy_style_combo = self._build_heavy_style_directive(
                    line_hash
                )
                if ends_with_colon:
                    style_lines = [
                        ln
                        for ln in style_directive.splitlines()
                        if not ln.startswith("- 段尾升华风格")
                    ]
                    style_lines.append(
                        "- 【冒号守恒】原文以全角冒号“：”结尾以引出下文公式或条目，严禁在末尾追加任何结尾升华句，所有注水只能加在段首与中段，末字符必须保持为全角冒号“：”！"
                    )
                    style_directive = "\n".join(style_lines)
            elif synth_mode == "surgical_colloquial" and ends_with_colon:
                mask_reminder += (
                    "\n注意：原文以全角冒号“：”结尾，输出末字符必须仍为全角冒号“：”。"
                )

            render_kwargs: dict[str, Any] = {"tag": chunk.tag, "text": ctx.masked_text}
            if "{routes_instruction}" in user_template:
                render_kwargs["routes_instruction"] = routes_instruction
            if "{style_directive}" in user_template:
                render_kwargs["style_directive"] = (
                    style_directive
                    or "- 结合本段真实技术主题灵活用词，严禁照搬模板词句。"
                )
            if "{mask_reminder}" in user_template:
                render_kwargs["mask_reminder"] = mask_reminder
            base_input_user = self._render_prompt(user_key, **render_kwargs)
            base_temp = (
                max(0.85, self.llm_cfg.synth_input_temperature)
                if synth_mode == "heavy_slop_excision"
                else self.llm_cfg.synth_input_temperature
            )

            for attempt in range(max_attempts):
                attempts_used = attempt + 1
                user_prompt = base_input_user
                if attempt > 0 and last_errors:
                    feedback = "; ".join(last_errors)
                    user_prompt = (
                        f"{base_input_user}\n\n"
                        f"[上一次生成未通过校验，请严格修正后重新生成：{feedback}]"
                    )

                masked_x = await self.client.complete(
                    input_system,
                    user_prompt,
                    temperature=min(1.15, base_temp + temp_bump),
                    max_tokens=self.llm_cfg.max_tokens,
                    purpose="synth_input",
                )
                if not masked_x.strip():
                    last_errors = ["Empty output"]
                    continue

                if detect_prompt_or_error_leak(masked_x):
                    last_errors = ["Prompt/error leak in synthesized output"]
                    continue

                masked_x = _SYNTH_LOOSE_TOKEN_RE.sub(
                    lambda m: (
                        f"⟪{m.group(1)}_{m.group(2)}⟫"
                        if f"⟪{m.group(1)}_{m.group(2)}⟫" in ctx.mapping
                        else m.group(0)
                    ),
                    masked_x,
                )
                unmasked_x = self.guard.unmask(masked_x, ctx)
                if "⟪" in unmasked_x or "⟫" in unmasked_x:
                    last_errors = ["Leftover unresolved mask bracket in unmasked output"]
                    continue

                if typo_cfg.enabled:
                    unmasked_x = normalize_cjk_typography(
                        unmasked_x,
                        guard=self.guard,
                        latin_spacing=typo_cfg.latin_spacing,
                    )

                report = self.guard.verify_pair(
                    chosen_text,
                    unmasked_x,
                    ctx=ctx,
                    masked_candidate=masked_x,
                )
                if not report.passed:
                    temp_bump += syn_cfg.anti_copy_temp_step
                    last_errors = report.errors
                    continue

                if typo_cfg.preserve_trailing_colon and not check_trailing_colon_preserved(
                    chosen_text, unmasked_x
                ):
                    last_errors = ["Trailing lead-in colon '：' must be preserved"]
                    continue

                overlap = compute_unmasked_char_overlap(ctx.masked_text, masked_x)
                len_ratio = len(unmasked_x) / max(1, len(chosen_text))
                in_hits, in_cats, _ = count_slop_pattern_hits(
                    unmasked_x, syn_cfg.slop_pattern_categories
                )

                if enforce_v3_gates:
                    if synth_mode == "heavy_slop_excision":
                        errs_heavy: list[str] = []
                        if len_ratio < syn_cfg.heavy_min_len_ratio:
                            errs_heavy.append(
                                f"膨胀率不足 ({len_ratio:.2f} < {syn_cfg.heavy_min_len_ratio:.2f})，必须在段首与段尾嫁接零数字空话并扩写骨架"
                            )
                        elif len_ratio > syn_cfg.heavy_max_len_ratio:
                            errs_heavy.append(
                                f"过度膨胀 ({len_ratio:.2f} > {syn_cfg.heavy_max_len_ratio:.2f})，请精简至原文 {syn_cfg.heavy_min_len_ratio:.2f}~{syn_cfg.heavy_max_len_ratio:.2f} 倍"
                            )
                        if overlap > syn_cfg.heavy_max_similarity:
                            errs_heavy.append(
                                f"字面重合度过高 ({overlap:.2%} > {syn_cfg.heavy_max_similarity:.0%})，必须彻底重构句法"
                            )
                        if len(in_cats) < syn_cfg.heavy_min_slop_categories:
                            errs_heavy.append(
                                f"套话类别不足 ({len(in_cats)} < {syn_cfg.heavy_min_slop_categories})，须补足首尾空话、并非…而是/双刃剑及口语词"
                            )
                        if errs_heavy:
                            temp_bump += syn_cfg.anti_copy_temp_step
                            last_errors = errs_heavy
                            continue
                    elif synth_mode == "surgical_colloquial":
                        errs_surg: list[str] = []
                        if (
                            len_ratio < syn_cfg.surgical_min_len_ratio
                            or len_ratio > syn_cfg.surgical_max_len_ratio
                        ):
                            errs_surg.append(
                                f"局部渗透长度比越界 ({len_ratio:.2f}，应为 {syn_cfg.surgical_min_len_ratio:.2f}~{syn_cfg.surgical_max_len_ratio:.2f} 倍)"
                            )
                        if unmasked_x.strip() == chosen_text.strip():
                            errs_surg.append("不能原样输出原文，必须植入局部口语或目标口号")
                        if in_hits < syn_cfg.surgical_min_slop_hits:
                            errs_surg.append(
                                f"局部口语/空话命中不足 ({in_hits} < {syn_cfg.surgical_min_slop_hits})"
                            )
                        if errs_surg:
                            temp_bump += syn_cfg.anti_copy_temp_step
                            last_errors = errs_surg
                            continue
                    elif overlap > syn_cfg.anti_copy_max_similarity:
                        temp_bump += syn_cfg.anti_copy_temp_step
                        last_errors = [
                            f"字面重合度过高 ({overlap:.2%} > {syn_cfg.anti_copy_max_similarity:.0%})，必须大幅重组句法并替换连接词/口语词，禁止照抄原文"
                        ]
                        continue

                accepted_x = unmasked_x
                accepted_masked_x = self.guard.mask(unmasked_x).masked_text
                accepted_overlap = round(overlap, 4)
                accepted_len_ratio = round(len_ratio, 4)
                accepted_slop_hits = in_hits
                accepted_slop_cats = in_cats
                break

        if accepted_x is None or accepted_masked_x is None:
            return None, f"Guard/anti-copy failed after {attempts_used} attempts ({synth_mode}): {last_errors}"

        rejected_text = ""
        rejected_mode = ""
        timid_swap_count = 0
        neg_choice = self._select_negative_mode(line_hash, synth_mode)
        seed_neg = int.from_bytes(
            hashlib.sha256(f"negseed:{line_hash}".encode("utf-8")).digest()[:4], "big"
        )

        if neg_choice == "timid_synonym_swap" and enforce_v3_gates:
            swapped_cand, swap_cnt = build_timid_synonym_swap_negative(
                accepted_x,
                syn_cfg.timid_synonym_swaps,
                self.guard,
                seed=seed_neg,
            )
            if typo_cfg.enabled and swapped_cand:
                swapped_cand = normalize_cjk_typography(
                    swapped_cand,
                    guard=self.guard,
                    latin_spacing=typo_cfg.latin_spacing,
                )
            if (
                swap_cnt >= 2
                and swapped_cand.strip()
                and swapped_cand.strip() != chosen_text.strip()
                and swapped_cand.strip() != accepted_x.strip()
            ):
                rejected_text = swapped_cand.strip()
                rejected_mode = "timid_synonym_swap"
                timid_swap_count = swap_cnt
            else:
                neg_choice = "llm_overstyled"

        if not rejected_text and neg_choice in {
            "grammar_typo_corruption",
            "programmatic_typography_corruption",
        }:
            prog_cand = corrupt_typography_and_syntax(
                chosen_text, guard=self.guard, seed=seed_neg
            )
            if prog_cand.strip() and prog_cand.strip() != chosen_text.strip():
                rejected_text = prog_cand.strip()
                rejected_mode = neg_choice

        if not rejected_text:
            rejected_mode = "llm_overstyled"
            rejected_system = self._render_prompt("synth_bad_rejected_system")
            rejected_user = self._render_prompt(
                "synth_bad_rejected_user", tag=chunk.tag, text=ctx.masked_text
            )
            min_rej_len = int(len(chosen_text) * syn_cfg.rejected_min_len_ratio)
            max_rej_len = int(len(chosen_text) * syn_cfg.rejected_max_len_ratio)
            rej_max_tokens = min(
                self.llm_cfg.max_tokens,
                max(256, int(len(chosen_text) * 1.5)),
            )
            for rej_attempt in range(2):
                attempt_rejected_user = rejected_user
                if rej_attempt > 0 and not self.is_mock:
                    attempt_rejected_user = (
                        f"{rejected_user}\n\n"
                        f"【字数硬约束】请精简浮夸废话，将总字数严格控制在 {min_rej_len}~{max_rej_len} 字之间。"
                    )
                raw_rejected = await self.client.complete(
                    rejected_system,
                    attempt_rejected_user,
                    temperature=self.llm_cfg.synth_rejected_temperature,
                    max_tokens=rej_max_tokens,
                    purpose="synth_rejected",
                )
                candidate_rejected = self._sanitize_rejected(
                    self.guard.unmask(raw_rejected, ctx)
                )
                if typo_cfg.enabled and candidate_rejected:
                    candidate_rejected = normalize_cjk_typography(
                        candidate_rejected,
                        guard=self.guard,
                        latin_spacing=typo_cfg.latin_spacing,
                    )
                if candidate_rejected and candidate_rejected.strip() != chosen_text.strip():
                    cand_len = len(candidate_rejected.strip())
                    if (
                        self.is_mock
                        or plain_y_len < syn_cfg.anti_copy_min_chars
                        or (min_rej_len <= cand_len <= max_rej_len)
                    ):
                        rejected_text = candidate_rejected.strip()
                        break

        if not rejected_text:
            prog_cand = corrupt_typography_and_syntax(
                chosen_text, guard=self.guard, seed=seed_neg
            )
            if prog_cand.strip() and prog_cand.strip() != chosen_text.strip():
                rejected_text = prog_cand.strip()
                rejected_mode = "grammar_typo_corruption_fallback"

        if not rejected_text:
            return None, "Failed to generate distinct non-empty rejected sample"

        instruction = self._render_prompt("dataset_instruction", tag=chunk.tag)
        sample = StyleTransferSample(
            instruction=instruction,
            input=accepted_x,
            chosen=chosen_text,
            rejected=rejected_text,
            meta={
                **chunk.meta,
                "profile": chunk.profile,
                "chunk_id": chunk.chunk_id,
                "tag": chunk.tag,
                "line_hash": line_hash,
                "guard_verified": True,
                "synth_mode": synth_mode,
                "len_ratio": accepted_len_ratio,
                "input_attempts": attempts_used,
                "degradation_routes": [r.id for r in selected_routes]
                if synth_mode == "legacy"
                else [],
                "char_overlap_ratio": accepted_overlap,
                "slop_hits_input": accepted_slop_hits,
                "slop_categories_input": accepted_slop_cats,
                "slop_hits_chosen": chosen_slop_hits,
                "heavy_style_combo": heavy_style_combo,
                "rejected_mode": rejected_mode,
                "timid_swap_count": timid_swap_count,
                "mock_llm": self.is_mock,
            },
        )
        return sample, ""

    async def run_file(
        self,
        interim_jsonl: Path,
        output_jsonl: Path,
        *,
        limit: int | None = None,
        max_mask_tokens: int | None = None,
        progress_callback: Callable[[int, int, SynthesisStats], None] | None = None,
    ) -> SynthesisStats:
        """Process interim chunks concurrently with line-hash resume checkpointing."""
        raw_lines = [
            line
            for line in interim_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if limit is not None:
            raw_lines = raw_lines[: max(0, limit)]

        checkpointer = JSONLCheckpointer(output_jsonl)
        stats = SynthesisStats(total_seen=len(raw_lines))

        pending: list[tuple[int, InterimChunk, str]] = []
        for idx, raw_line in enumerate(raw_lines):
            line_hash = checkpointer.compute_line_hash(raw_line)
            if checkpointer.is_seen(line_hash):
                stats.skipped_checkpoint += 1
                continue
            chunk = InterimChunk.model_validate(json.loads(raw_line))
            if max_mask_tokens is not None and len(chunk.mask_map) > max_mask_tokens:
                stats.dropped_guard_failures += 1
                await checkpointer.record_drop(
                    line_hash, f"max_mask_tokens>{max_mask_tokens}"
                )
                continue
            pending.append((idx, chunk, line_hash))

        if not pending:
            return stats

        total_pending = len(pending)
        completed_count = 0
        progress_lock = asyncio.Lock()
        max_workers = max(
            1,
            int(getattr(self.client, "max_concurrency", self.llm_cfg.max_concurrency)),
        )
        worker_sem = asyncio.Semaphore(max_workers)

        async def _worker(
            chunk_idx: int, chunk: InterimChunk, line_hash: str
        ) -> StyleTransferSample | None:
            nonlocal completed_count
            async with worker_sem:
                reason = ""
                try:
                    sample, reason = await self.synthesize_chunk(
                        chunk, line_hash, chunk_index=chunk_idx
                    )
                except LLMConnectionBlockedError:
                    raise
                except Exception as exc:
                    sample = None
                    reason = str(exc) or exc.__class__.__name__
                if sample is not None:
                    await checkpointer.append(sample)
                else:
                    await checkpointer.record_drop(line_hash, reason or "dropped")
            async with progress_lock:
                completed_count += 1
                if sample is None:
                    stats.dropped_guard_failures += 1
                else:
                    stats.synthesized += 1
                    stats.samples.append(sample)
                if progress_callback is not None:
                    progress_callback(completed_count, total_pending, stats)
            return sample

        await asyncio.gather(
            *(_worker(idx, chunk, lhash) for idx, chunk, lhash in pending)
        )
        return stats
