"""Per-format document loaders. Each returns Documents with `source` (+ `page`/`slide`) metadata.

Supported: .pdf, .docx, .md, .pptx  (legacy .ppt is intentionally not supported yet)
"""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document


def load_pdf(path: Path, source: str) -> list[Document]:
    import pymupdf

    docs = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": source, "page": i}))
    return docs


def load_docx(path: Path, source: str) -> list[Document]:
    from docx import Document as DocxDocument
    from docx.table import Table

    parts: list[str] = []
    for block in DocxDocument(str(path)).iter_inner_content():  # body order: paragraphs + tables
        if isinstance(block, Table):
            for row in block.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
            continue
        text = block.text.strip()
        if not text:
            continue
        style = (block.style.name or "") if block.style is not None else ""
        if style.startswith("Heading") and style[-1:].isdigit():
            text = "#" * int(style[-1]) + " " + text
        parts.append(text)
    text = "\n".join(parts).strip()
    return [Document(page_content=text, metadata={"source": source})] if text else []


_URL_LINE = re.compile(r"^https?://\S+$")

# A line repeated on at least this share of a markdown file's pages is treated as
# site chrome (menus, footers, "related posts" lists) and removed from the pages.
BOILERPLATE_MIN_PAGES = 5
BOILERPLATE_PAGE_RATIO = 0.1
BOILERPLATE_MAX_LINE = 1000  # long repeated paragraphs (e.g. press-release "About us") count too


@dataclass
class _Page:
    title: str | None
    lines: list[str]
    url: str | None = None


# Crawled URLs that never hold real site content. Cloudflare serves `/cdn-cgi/` pages to
# crawlers: email-protection stubs and AI-Labyrinth decoy pages full of generated filler.
EXCLUDED_URL_PARTS = ("/cdn-cgi/",)


def _split_h1_pages(text: str) -> list[_Page]:
    pages: list[_Page] = []
    title: str | None = None
    lines: list[str] = []

    def flush() -> None:
        if title is None and not any(x.strip() for x in lines):
            return
        body = list(lines)
        while body and not body[0].strip():
            body.pop(0)
        url = None
        if body and _URL_LINE.match(body[0].strip()):
            url = body.pop(0).strip()
        pages.append(_Page(title, body, url))

    for line in text.splitlines():
        if line.startswith("# "):
            flush()
            title, lines = line[2:].strip(), []
        else:
            lines.append(line)
    flush()
    return pages


def _group_crawl_pages(pages: list[_Page]) -> list[_Page]:
    """In a website crawl (most `# ` sections start with a URL), a `# ` heading without a URL
    is a heading inside the previous page, not a new page. Also drops excluded URLs."""
    with_url = sum(p.url is not None for p in pages)
    if len(pages) < BOILERPLATE_MIN_PAGES or with_url < len(pages) * 0.5:
        return pages
    grouped: list[_Page] = []
    for p in pages:
        if p.url is None and grouped:
            heading = [f"## {p.title}"] if p.title else []
            grouped[-1].lines += ["", *heading, *p.lines]
        else:
            grouped.append(p)
    return [p for p in grouped if not (p.url and any(x in p.url for x in EXCLUDED_URL_PARTS))]


def strip_boilerplate(pages: list[_Page]) -> list[str]:
    """Remove lines repeated across many pages (menus, footers, related-post lists), in place.

    Returns the distinct removed lines that look informative (e.g. a phone number in the
    header), so they can be kept once instead of on every page.
    """
    if len(pages) < BOILERPLATE_MIN_PAGES:
        return []
    df: Counter[str] = Counter()
    for p in pages:
        df.update({s for x in p.lines if (s := x.strip()) and len(s) <= BOILERPLATE_MAX_LINE})
    limit = max(3, int(len(pages) * BOILERPLATE_PAGE_RATIO))
    boiler = {line for line, n in df.items() if n >= limit}
    for p in pages:
        p.lines = [x for x in p.lines if x.strip() not in boiler]
    return sorted(
        (line for line in boiler if len(line) >= 20 and not _URL_LINE.match(line)),
        key=lambda line: -df[line],
    )


_TITLE_SEPARATORS = (" - ", " | ", " – ", " — ")


def strip_site_suffix(titles: list[str | None]) -> dict[str, str]:
    """Map titles like 'Team - Acme™' to 'Team' when most pages share the ' - Acme™' suffix.

    A site name on every title makes every page look relevant to any question that
    mentions the company, so it's removed before titles are used as chunk headers.
    """
    present = [t for t in titles if t]
    if len(present) < BOILERPLATE_MIN_PAGES:
        return {}
    suffixes: Counter[str] = Counter()
    for t in present:
        for sep in _TITLE_SEPARATORS:
            if sep in t:
                suffixes[sep + t.rsplit(sep, 1)[1]] += 1
    if not suffixes:
        return {}
    suffix, n = suffixes.most_common(1)[0]
    if n < len(present) * 0.5:
        return {}
    return {t: t[: -len(suffix)].strip() for t in present if t.endswith(suffix) and t != suffix}


def load_markdown(path: Path, source: str) -> list[Document]:
    """One Document per page, cleaned of crawl noise.

    Works for normal markdown and for website crawls (`# Page title` + URL per page):
    drops Cloudflare decoy pages, strips repeated menus/footers and the site-name suffix
    from titles.
    """
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    pages = _group_crawl_pages(_split_h1_pages(text))
    site_wide = strip_boilerplate(pages)
    short_titles = strip_site_suffix([p.title for p in pages])

    docs = []
    for p in pages:
        title = short_titles.get(p.title, p.title) if p.title else None
        # Crawled pages often repeat the full <title> as a body line.
        lines = [x for x in p.lines if not (x.strip() and x.strip() in short_titles)]
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if not body:
            continue
        meta: dict = {"source": source}
        if p.url:
            meta["url"] = p.url
        if title:
            meta["title"] = title
        docs.append(Document(page_content=f"# {title}\n\n{body}" if title else body, metadata=meta))
    if site_wide:
        docs.append(
            Document(
                page_content="# Site-wide information\n\n" + "\n".join(site_wide),
                metadata={"source": source, "title": "Site-wide information"},
            )
        )
    return docs


def _shape_texts(shapes) -> list[str]:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    out: list[str] = []
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            out.extend(_shape_texts(shape.shapes))
        elif shape.has_text_frame and shape.text_frame.text.strip():
            out.append(shape.text_frame.text.strip())
        elif getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    out.append(" | ".join(cells))
    return out


def load_pptx(path: Path, source: str) -> list[Document]:
    from pptx import Presentation

    docs = []
    for i, slide in enumerate(Presentation(str(path)).slides, start=1):
        parts = _shape_texts(slide.shapes)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker notes: {notes}")
        text = "\n".join(parts).strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": source, "slide": i}))
    return docs


LOADERS: dict[str, Callable[[Path, str], list[Document]]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".pptx": load_pptx,
}


def discover(root: Path) -> list[Path]:
    """Supported files under `root`, skipping Office lock files (~$foo.docx) and hidden files."""
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in LOADERS and not p.name.startswith(("~$", "."))
    )


def load_file(path: Path, source: str) -> list[Document]:
    return LOADERS[path.suffix.lower()](path, source)
