"""Automated CommonMark/GFM rendering and structural verification for all active Markdown docs."""

from __future__ import annotations

import re
import time
import unittest
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

try:
    from markdown_it import MarkdownIt
except ImportError:  # pragma: no cover - optional in standalone curriculum repo
    MarkdownIt = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
CURRICULUM_ROOT = REPO_ROOT.parent / "kor-restaurant-absa-pipeline"
EXCLUDED_PARTS = {".venv", ".git", ".specify", ".agents", "specs", "node_modules"}

MD_RENDERER = MarkdownIt("commonmark").enable(["table", "strikethrough"]) if MarkdownIt else None


@dataclass
class RenderingDefect:
    """Represents a single Markdown rendering or structural defect."""

    file_path: str
    line_number: int
    category: str
    snippet: str


class _TextOutsideCodeParser(HTMLParser):
    """Collects rendered HTML text nodes outside <code> and <pre> elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.code_depth = 0
        self.text_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("code", "pre"):
            self.code_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("code", "pre") and self.code_depth > 0:
            self.code_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.code_depth == 0:
            self.text_chunks.append(data)


def discover_in_scope_markdown_files() -> list[Path]:
    """Return all 15 active in-scope Markdown documents across both repositories."""
    files: list[Path] = []
    if CURRICULUM_ROOT.is_dir():
        for path in sorted(CURRICULUM_ROOT.rglob("*.md")):
            if not any(part in EXCLUDED_PARTS for part in path.parts):
                files.append(path)
    internal_report = REPO_ROOT / "absa_pipeline" / "outputs" / "audit" / "audit_report.md"
    if internal_report.is_file():
        files.append(internal_report)
    return files


def _strip_inline_code(line: str) -> str:
    """Remove inline backtick code spans from a single Markdown line."""
    return re.sub(r"`+[^`]*`+", "", line)


def _github_heading_slugs(text: str) -> set[str]:
    """Generate GitHub-style heading anchor slugs for a Markdown document."""
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    in_code = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^#{1,6}\s+(.+?)\s*#*$", stripped)
        if not m:
            continue
        heading = re.sub(r"`([^`]*)`", r"\1", m.group(1))
        heading = re.sub(r"\*\*([^*]+)\*\*", r"\1", heading)
        heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
        slug = heading.strip().lower()
        slug = re.sub(r"[^\w\s\uac00-\ud7a3-]", "", slug)
        slug = re.sub(r"\s", "-", slug)
        if slug in counts:
            counts[slug] += 1
            unique_slug = f"{slug}-{counts[slug]}"
        else:
            counts[slug] = 0
            unique_slug = slug
        slugs.add(unique_slug)
    return slugs


def _split_table_row(line: str) -> list[str]:
    """Split a Markdown table row by unescaped pipe delimiters."""
    trimmed = line.strip()
    if trimmed.startswith("|"):
        trimmed = trimmed[1:]
    if trimmed.endswith("|"):
        trimmed = trimmed[:-1]
    return re.split(r"(?<!\\)\|", trimmed)


def audit_markdown_file(path: Path) -> list[RenderingDefect]:
    """Run CommonMark/GFM rendering and structural checks on a single Markdown file."""
    defects: list[RenderingDefect] = []
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    rel = str(path)

    # 1. Check CommonMark/GFM HTML rendering for literal ** leaks outside <code>/<pre>
    html = MD_RENDERER.render(content)
    parser = _TextOutsideCodeParser()
    parser.feed(html)
    rendered_text = "".join(parser.text_chunks)
    if "**" in rendered_text:
        in_code = False
        for idx, line in enumerate(lines, 1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            line_html = MD_RENDERER.render(line)
            lp = _TextOutsideCodeParser()
            lp.feed(line_html)
            if "**" in "".join(lp.text_chunks):
                defects.append(
                    RenderingDefect(rel, idx, "bold_flanking_break", line.strip()[:120])
                )

    # 2. Check GFM single-tilde (~) range collisions and unclosed fences
    in_code = False
    fence_start_line = 0
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                fence_start_line = idx
            else:
                in_code = False
            continue
        if in_code:
            continue
        no_code = _strip_inline_code(line)
        unescaped_tildes = re.findall(r"(?<!\\)~", no_code)
        if len(unescaped_tildes) >= 2:
            defects.append(
                RenderingDefect(rel, idx, "gfm_tilde_strikethrough", stripped[:120])
            )
    if in_code:
        defects.append(
            RenderingDefect(rel, fence_start_line, "unclosed_fence", "Unclosed ``` fence")
        )

    # 3. Check Markdown tables
    in_code = False
    table_block: list[tuple[int, str]] = []

    def _flush_table() -> None:
        if not table_block:
            return
        if len(table_block) < 2:
            ln, txt = table_block[0]
            defects.append(RenderingDefect(rel, ln, "malformed_table", txt[:120]))
            table_block.clear()
            return
        header_cols = len(_split_table_row(table_block[0][1]))
        sep_line = table_block[1][1].strip()
        if not re.match(r"^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$", sep_line):
            defects.append(
                RenderingDefect(rel, table_block[1][0], "malformed_table", sep_line[:120])
            )
        for ln, row_txt in table_block[1:]:
            if len(_split_table_row(row_txt)) != header_cols:
                defects.append(
                    RenderingDefect(rel, ln, "malformed_table", row_txt[:120])
                )
        table_block.clear()

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            _flush_table()
            in_code = not in_code
            continue
        if in_code:
            continue
        if stripped.startswith("|") and "|" in stripped[1:]:
            table_block.append((idx, stripped))
        else:
            _flush_table()
    _flush_table()

    # 4. Check README.md IMPORTANT callout block (legal notice) & purpose section
    if path.name == "README.md" and path.parent == CURRICULUM_ROOT:
        purpose_idx = next(
            (i for i, l in enumerate(lines) if "교안의 목적과 목표 범위" in l),
            None,
        )
        legal_idx = next(
            (i for i, l in enumerate(lines) if "교육·연구 목적 및 법적 준수 안내" in l),
            None,
        )
        if purpose_idx is None or legal_idx is None or legal_idx == 0 or "[!IMPORTANT]" not in lines[legal_idx - 1]:
            defects.append(
                RenderingDefect(
                    rel,
                    (legal_idx + 1) if legal_idx is not None else 1,
                    "broken_callout",
                    "README.md missing purpose section or legal [!IMPORTANT] callout",
                )
            )

    # 4b. Check tight headings (ATX heading outside fenced code block followed by non-blank line)
    in_code = False
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if idx < len(lines) and re.match(r"^#{1,6}\s+", stripped) and lines[idx].strip() != "":
            defects.append(
                RenderingDefect(rel, idx, "tight_heading", stripped[:120])
            )

    # 5. Check relative file links and heading anchors
    in_code = False
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        no_code = _strip_inline_code(line)
        for m in re.finditer(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)", no_code):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if "#" in target:
                file_part, anchor = target.split("#", 1)
            else:
                file_part, anchor = target, ""
            target_path = (path.parent / file_part).resolve() if file_part else path
            if not target_path.exists():
                defects.append(
                    RenderingDefect(rel, idx, "broken_link_or_anchor", target)
                )
                continue
            if anchor and target_path.suffix == ".md":
                slugs = _github_heading_slugs(target_path.read_text(encoding="utf-8"))
                if anchor not in slugs:
                    defects.append(
                        RenderingDefect(rel, idx, "broken_link_or_anchor", target)
                    )

    return defects


class TestMarkdownRendering(unittest.TestCase):
    """Verify all 15 active Markdown files render cleanly under CommonMark/GFM."""

    @unittest.skipUnless(
        MarkdownIt is not None and (REPO_ROOT / "absa_pipeline").is_dir() and CURRICULUM_ROOT.is_dir(),
        "Requires markdown-it-py and internal 16_bert + sibling curriculum repos",
    )
    def test_all_in_scope_markdown_files_clean(self) -> None:
        start = time.monotonic()
        files = discover_in_scope_markdown_files()
        self.assertEqual(len(files), 15, f"Expected 15 files, found {len(files)}: {files}")

        all_defects: list[RenderingDefect] = []
        for path in files:
            all_defects.extend(audit_markdown_file(path))

        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 10.0, f"Audit took {elapsed:.2f}s (>= 10s budget)")

        if all_defects:
            summary = "\n".join(
                f"  {d.file_path}:{d.line_number} [{d.category}] {d.snippet}"
                for d in all_defects
            )
            self.fail(f"Found {len(all_defects)} Markdown rendering defects:\n{summary}")


if __name__ == "__main__":
    unittest.main()
