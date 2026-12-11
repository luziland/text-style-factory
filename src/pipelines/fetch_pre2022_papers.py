"""Fetch open-access pre-2022 Chinese academic papers and convert them to clean Markdown."""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from rich.console import Console

from src.common.config import DEFAULT_PROJECT_ROOT

BASE_HOST = "https://www.aas.net.cn"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

_DOI_RE = re.compile(r"10\.16383/j\.aas\.c\d+")
_META_RE = re.compile(
    r'<meta\s+name="([^"]+)"\s+content="([^"]*)"', re.IGNORECASE
)
_ARTICLE_ID_RE = re.compile(
    r'id="articleId"[^>]*value="([0-9a-zA-Z-]+)"|value="([0-9a-zA-Z-]+)"[^>]*id="articleId"',
    re.IGNORECASE,
)
_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class JournalSpec:
    """Open-access RHW-CMS journal crawling specification (strict pre-2022)."""

    key: str
    name: str
    host: str
    doi_regex: str
    subdir: str
    default_max_papers: int = 40


JOURNAL_REGISTRY: dict[str, JournalSpec] = {
    "aas": JournalSpec(
        key="aas",
        name="自动化学报",
        host="https://www.aas.net.cn",
        doi_regex=r"10\.16383/j\.aas\.c\d+",
        subdir="",
        default_max_papers=48,
    ),
    "co": JournalSpec(
        key="co",
        name="中国光学",
        host="https://www.chineseoptics.net.cn",
        doi_regex=r"10\.37188/CO\.[0-9A-Za-z-]+",
        subdir="physics_exp",
        default_max_papers=40,
    ),
    "jr": JournalSpec(
        key="jr",
        name="雷达学报",
        host="https://radars.ac.cn",
        doi_regex=r"10\.12000/JR\d+",
        subdir="physics_exp",
        default_max_papers=40,
    ),
    "jeit": JournalSpec(
        key="jeit",
        name="电子与信息学报",
        host="https://jeit.ac.cn",
        doi_regex=r"10\.11999/JEIT\d+",
        subdir="hardware_inst",
        default_max_papers=40,
    ),
}


@dataclass
class ArticleMetadata:
    title: str
    year: int
    doi: str
    url: str
    article_id: str
    keywords: str = ""
    abstract_cn: str = ""
    journal: str = "自动化学报"


def _http_get(url: str, timeout: float = 15.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _http_post_form(url: str, form: dict[str, str], timeout: float = 15.0) -> str:
    data = urllib.parse.urlencode(form).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "X-Requested-With": "XMLHttpRequest",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def fetch_issue_dois(
    year: int,
    issue: int,
    *,
    host: str = BASE_HOST,
    doi_pattern: re.Pattern[str] = _DOI_RE,
) -> list[str]:
    """Discover unique DOIs for a given publication year and issue on an RHW-CMS site."""
    if year >= 2022:
        raise ValueError(f"Refusing year >= 2022: {year}")
    url = f"{host}/cn/article/{year}/{issue}"
    page_html = _http_get(url)
    seen: dict[str, None] = {}
    for match in doi_pattern.finditer(page_html):
        seen.setdefault(match.group(0), None)
    return list(seen.keys())


def parse_article_metadata(
    page_html: str,
    doi: str,
    *,
    host: str = BASE_HOST,
    journal_name: str = "自动化学报",
) -> ArticleMetadata | None:
    """Extract citation metadata and articleId; enforce strict year < 2022."""
    metas: dict[str, str] = {}
    for name, content in _META_RE.findall(page_html):
        metas.setdefault(name.lower(), html_lib.unescape(content).strip())

    year_str = metas.get("citation_year", "")
    if not year_str.isdigit():
        date_str = metas.get("citation_date", "") or metas.get("citation_publication_date", "")
        if len(date_str) >= 4 and date_str[:4].isdigit():
            year_str = date_str[:4]
    if not year_str.isdigit():
        return None
    year = int(year_str)
    if year >= 2022 or year < 2010:
        return None

    aid_match = _ARTICLE_ID_RE.search(page_html)
    if not aid_match:
        return None
    article_id = aid_match.group(1) or aid_match.group(2)
    title = metas.get("citation_title", "").strip()
    if not title:
        return None

    abs_match = re.search(
        r'class="abstract-cn"[\s\S]*?<p[^>]*>([\s\S]*?)</p>', page_html, re.IGNORECASE
    )
    abstract_cn = ""
    if abs_match:
        abstract_cn = re.sub(r"<[^>]+>", "", html_lib.unescape(abs_match.group(1)))
        abstract_cn = re.sub(r"\s+", " ", abstract_cn).strip()

    return ArticleMetadata(
        title=title,
        year=year,
        doi=doi,
        url=f"{host}/cn/article/doi/{doi}",
        article_id=article_id,
        keywords=metas.get("citation_keywords", ""),
        abstract_cn=abstract_cn,
        journal=journal_name,
    )


def _normalize_display_math(raw_math: str) -> str:
    """Normalize AAS display math so MaskGuard never sees nested $$ + equation tags."""
    cleaned = html_lib.unescape(raw_math).strip()
    if not cleaned:
        return ""
    if cleaned.startswith("$$") and cleaned.endswith("$$"):
        cleaned = cleaned[2:-2].strip()
    cleaned = re.sub(r"^\\begin\{equation\*?\}\s*", "", cleaned)
    cleaned = re.sub(r"\s*\\end\{equation\*?\}$", "", cleaned).strip()
    if not cleaned:
        return ""
    if cleaned.startswith("\\begin{"):
        return cleaned
    return f"$$\n{cleaned}\n$$"


class _AASHTMLConverter(HTMLParser):
    """Lightweight DOM-free state machine converting AAS htmlContent into Markdown."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.blocks: list[str] = []
        self._stack: list[str] = []

        self._skip_depth = 0
        self._skip_tags: list[str] = []

        self._in_formula_table = False
        self._formula_table_depth = 0
        self._formula_td_idx = 0
        self._in_formula_td = False
        self._formula_buf: list[str] = []

        self._in_fig = False
        self._fig_depth = 0
        self._fig_img_src = ""
        self._fig_title_parts: list[str] = []
        self._in_fig_title = False

        self._in_heading = False
        self._heading_level = 2
        self._heading_buf: list[str] = []

        self._in_para = False
        self._para_buf: list[str] = []
        self._in_sup = False
        self._sup_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        tag_l = tag.lower()

        if self._skip_depth > 0:
            self._skip_tags.append(tag_l)
            self._skip_depth += 1
            return

        if tag_l == "table" and "formula" in cls.split():
            self._in_formula_table = True
            self._formula_table_depth = 1
            self._formula_td_idx = 0
            self._formula_buf = []
            return

        if self._in_formula_table:
            if tag_l == "table":
                self._formula_table_depth += 1
            elif tag_l == "td" and self._formula_table_depth == 1:
                self._formula_td_idx += 1
                if self._formula_td_idx == 1:
                    self._in_formula_td = True
            return

        # Skip bulky data tables and button toolbars
        if (
            tag_l in {"table", "script", "style"}
            or "article_table_fulltext" in cls.lower()
            or "figure_button" in cls.lower()
            or "tabletextbox" in cls.lower()
        ):
            self._skip_depth = 1
            self._skip_tags = [tag_l]
            return

        if tag_l == "div" and ("_figclass" in cls or "figure" in cls.split()):
            self._in_fig = True
            self._fig_depth = 1
            self._fig_img_src = ""
            self._fig_title_parts = []
            return

        if self._in_fig:
            if tag_l == "div":
                self._fig_depth += 1
            if tag_l == "img" and not self._fig_img_src:
                self._fig_img_src = attr_map.get("src", "").strip()
            if tag_l == "div" and "figuretitle" in cls.lower():
                self._in_fig_title = True
            return

        if tag_l in {"h2", "h3", "h4", "h5"}:
            self._in_heading = True
            self._heading_level = min(4, int(tag_l[1]))
            self._heading_buf = []
            return

        if tag_l == "p" and not self._in_heading:
            self._in_para = True
            self._para_buf = []
            return

        if self._in_para and tag_l == "sup":
            self._in_sup = True
            self._sup_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()

        if self._skip_depth > 0:
            self._skip_depth -= 1
            if self._skip_tags:
                self._skip_tags.pop()
            return

        if self._in_formula_table:
            if tag_l == "td" and self._in_formula_td:
                self._in_formula_td = False
            elif tag_l == "table":
                self._formula_table_depth -= 1
                if self._formula_table_depth == 0:
                    self._in_formula_table = False
                    norm = _normalize_display_math("".join(self._formula_buf))
                    if norm:
                        self.blocks.append(norm)
            return

        if self._in_fig:
            if tag_l == "div":
                if self._in_fig_title and self._fig_depth <= 2:
                    self._in_fig_title = False
                self._fig_depth -= 1
                if self._fig_depth == 0:
                    self._in_fig = False
                    caption = re.sub(
                        r"\s+", " ", html_lib.unescape("".join(self._fig_title_parts))
                    ).strip()
                    caption = caption.replace("[", "(").replace("]", ")") or "论文插图"
                    src = self._fig_img_src or "figures/figure.jpg"
                    self.blocks.append(f"![{caption}]({src})")
            return

        if self._in_heading and tag_l in {"h2", "h3", "h4", "h5"}:
            self._in_heading = False
            title = re.sub(
                r"\s+", " ", html_lib.unescape("".join(self._heading_buf))
            ).strip()
            if title:
                prefix = "#" * self._heading_level
                self.blocks.append(f"{prefix} {title}")
            return

        if self._in_para:
            if tag_l == "sup" and self._in_sup:
                self._in_sup = False
                cite = re.sub(
                    r"\s+", "", html_lib.unescape("".join(self._sup_buf))
                )
                if cite:
                    self._para_buf.append(cite)
                return
            if tag_l == "p":
                self._in_para = False
                para = html_lib.unescape("".join(self._para_buf))
                para = re.sub(r"[ \t\r\n]+", " ", para).strip()
                if para:
                    self.blocks.append(para)

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_formula_table:
            if self._in_formula_td:
                self._formula_buf.append(data)
            return
        if self._in_fig:
            if self._in_fig_title:
                self._fig_title_parts.append(data)
            return
        if self._in_heading:
            self._heading_buf.append(data)
            return
        if self._in_para:
            if self._in_sup:
                self._sup_buf.append(data)
            else:
                self._para_buf.append(data)

    def handle_entityref(self, name: str) -> None:
        self.handle_data(html_lib.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        self.handle_data(html_lib.unescape(f"&#{name};"))


def convert_rhw_html_to_markdown(
    html_content: str,
    meta: ArticleMetadata,
    journal_name: str | None = None,
) -> str | None:
    """Convert raw RHW-CMS htmlContent fragment to clean Markdown; enforce Chinese OA quality gates."""
    cleaned_html = _COMMENT_RE.sub("", html_content)
    parser = _AASHTMLConverter()
    parser.feed(cleaned_html)
    parser.close()

    blocks = [b for b in parser.blocks if b.strip()]
    # Normalize heading levels so top-level body sections sit at `## ` (level 2),
    # matching `## 摘要` and `## 引言` in heading_stack.
    heading_levels = [
        len(b) - len(b.lstrip("#"))
        for b in blocks
        if b.startswith("#")
    ]
    if heading_levels:
        shift = min(heading_levels) - 2
        if shift > 0:
            normalized_blocks: list[str] = []
            for b in blocks:
                if b.startswith("#"):
                    lvl = len(b) - len(b.lstrip("#"))
                    new_lvl = max(2, lvl - shift)
                    normalized_blocks.append(("#" * new_lvl) + b[lvl:])
                else:
                    normalized_blocks.append(b)
            blocks = normalized_blocks
    if blocks and not blocks[0].startswith("#"):
        blocks.insert(0, "## 引言")
    body_text = "\n\n".join(blocks)
    zh_count = len(_CHINESE_CHAR_RE.findall(body_text))
    ascii_count = len(_ASCII_LETTER_RE.findall(body_text))
    heading_count = sum(1 for b in blocks if b.startswith("#"))

    if zh_count < 1800 or heading_count < 2:
        return None
    if zh_count / max(1, zh_count + ascii_count) < 0.35:
        return None

    safe_title = meta.title.replace('"', '\\"')
    j_name = (journal_name or meta.journal or "自动化学报").replace('"', '\\"')
    frontmatter = (
        "---\n"
        f'title: "{safe_title}"\n'
        f"year: {meta.year}\n"
        f'journal: "{j_name}"\n'
        f'doi: "{meta.doi}"\n'
        f'url: "{meta.url}"\n'
        "---\n\n"
    )
    abstract_block = (
        f"## 摘要\n\n{meta.abstract_cn}\n\n" if len(meta.abstract_cn) >= 80 else ""
    )
    return frontmatter + abstract_block + body_text + "\n"


def convert_aas_html_to_markdown(
    html_content: str, meta: ArticleMetadata
) -> str | None:
    """Backward-compatible wrapper for AAS HTML conversion."""
    return convert_rhw_html_to_markdown(html_content, meta, journal_name="自动化学报")


def fetch_journal_corpus(
    spec: JournalSpec,
    *,
    output_root: Path,
    max_papers: int | None = None,
    years: tuple[int, ...] = (2021, 2020, 2019),
    delay_seconds: float = 0.2,
) -> list[Path]:
    """Crawl open-access pre-2022 papers from one RHW-CMS journal."""
    console = Console()
    target_dir = output_root / spec.subdir if spec.subdir else output_root
    target_dir.mkdir(parents=True, exist_ok=True)
    limit = max_papers if max_papers is not None else spec.default_max_papers
    doi_pat = re.compile(spec.doi_regex)

    saved: list[Path] = []
    seen_dois: set[str] = set()
    per_year_target = max(1, (limit + len(years) - 1) // len(years))

    for year in years:
        if year >= 2022:
            continue
        year_saved = 0
        for issue in range(1, 13):
            if len(saved) >= limit or year_saved >= per_year_target:
                break
            try:
                dois = fetch_issue_dois(year, issue, host=spec.host, doi_pattern=doi_pat)
            except Exception as exc:
                console.print(f"[yellow][{spec.key}] Skip issue {year}/{issue}: {exc}[/yellow]")
                continue

            for doi in dois:
                if len(saved) >= limit or year_saved >= per_year_target:
                    break
                if doi in seen_dois:
                    continue
                seen_dois.add(doi)

                slug_raw = doi.split("/")[-1]
                if spec.key == "aas":
                    slug = slug_raw.split(".")[-1]
                else:
                    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", slug_raw)
                target_path = target_dir / f"{spec.key}_{year}_{slug}.md"
                if target_path.exists():
                    saved.append(target_path)
                    year_saved += 1
                    continue

                try:
                    page_html = _http_get(f"{spec.host}/cn/article/doi/{doi}")
                    meta = parse_article_metadata(
                        page_html, doi, host=spec.host, journal_name=spec.name
                    )
                    if meta is None or meta.year >= 2022:
                        continue
                    resp_raw = _http_post_form(
                        f"{spec.host}/article/htmlContent?v",
                        {"id": meta.article_id},
                    )
                    payload = json.loads(resp_raw)
                    hc = payload.get("htmlContent", "")
                    if not hc:
                        continue
                    md_text = convert_rhw_html_to_markdown(hc, meta, journal_name=spec.name)
                    if md_text is None:
                        continue

                    out_file = target_dir / f"{spec.key}_{meta.year}_{slug}.md"
                    out_file.write_text(md_text, encoding="utf-8")
                    saved.append(out_file)
                    year_saved += 1
                    console.print(
                        f"[green][{spec.key} {len(saved)}/{limit}][/green] "
                        f"{meta.year} | {meta.doi} | {meta.title[:36]}"
                    )
                except Exception as exc:
                    console.print(f"[yellow][{spec.key}] Skip {doi}: {exc}[/yellow]")
                finally:
                    time.sleep(delay_seconds)

    return saved


def fetch_pre2022_corpus(
    *,
    output_dir: Path,
    max_papers: int = 48,
    years: tuple[int, ...] = (2021, 2020, 2019),
    delay_seconds: float = 0.25,
) -> list[Path]:
    """Crawl open-access pre-2022 AAS papers balanced across years and write Markdown files."""
    return fetch_journal_corpus(
        JOURNAL_REGISTRY["aas"],
        output_root=output_dir,
        max_papers=max_papers,
        years=years,
        delay_seconds=delay_seconds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch pre-2022 open-access Chinese academic papers from verified OA journals."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "raw" / "academic",
        help="Root directory for fetched Markdown papers.",
    )
    parser.add_argument(
        "--journals",
        type=str,
        default="aas",
        help=f"Comma-separated journal keys or 'all' (available: {','.join(JOURNAL_REGISTRY)}).",
    )
    parser.add_argument(
        "--max-papers",
        "--max-per-journal",
        dest="max_per_journal",
        type=int,
        default=40,
        help="Maximum number of pre-2022 papers to download per journal.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.2,
        help="Polite delay between HTTP requests in seconds.",
    )
    args = parser.parse_args()

    keys = (
        list(JOURNAL_REGISTRY.keys())
        if args.journals.strip().lower() == "all"
        else [k.strip().lower() for k in args.journals.split(",") if k.strip()]
    )
    unknown = [k for k in keys if k not in JOURNAL_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown journal key(s): {unknown}. Available: {list(JOURNAL_REGISTRY)}"
        )

    total_files: list[Path] = []
    for key in keys:
        spec = JOURNAL_REGISTRY[key]
        files = fetch_journal_corpus(
            spec,
            output_root=args.output_dir,
            max_papers=args.max_per_journal,
            delay_seconds=args.delay,
        )
        total_files.extend(files)

    Console().print(
        f"[bold green]Saved/verified {len(total_files)} pre-2022 papers across {keys}[/bold green] -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
