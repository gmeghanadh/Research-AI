"""PDF parsing: layout-aware text, page identity, sections, figures and captions.

Why not just `pdfminer` text dump?
---------------------------------
The challenge requires page-anchored citations and figure/caption linkage. A
flat text dump destroys both. We therefore work with PyMuPDF's block model:

* each block keeps its bounding box and font size, which lets us
  - order two-column layouts correctly,
  - detect section headings,
  - associate a caption with the image/vector region above it.
* figures and tables are cropped from the rendered page (not only from
  embedded rasters) because architecture diagrams in papers are usually
  vector graphics. Rendering the region captures both.
* repeated running headers/footers are detected across pages and removed so
  they cannot pollute retrieval.

Known limitations are documented in docs/design_decisions.md: complex
multi-column tables are kept as caption + page crop rather than parsed into
cells, and OCR is optional (scanned pages are flagged, not silently trusted).
"""

from __future__ import annotations

import hashlib
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from .textutil import normalize, word_count

CAPTION_RE = re.compile(
    r"^\s*(?P<kind>figure|fig\.?|table|tab\.?)\s*(?P<num>\d+[a-zA-Z]?)\s*(?P<sep>[:.\-|\u2013])\s*(?P<rest>.*)$",
    re.I,
)
HEADING_NUM_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+[A-Z]")
PAGE_NUM_RE = re.compile(r"^\s*(?:page\s*)?\d{1,3}\s*(?:/\s*\d{1,3})?\s*$", re.I)
BULLET_RE = re.compile(r"^\s*(?:[-\u2022\u00b7\u25cf\u25aa]|\(?\d{1,2}[.)])\s+")

MIN_FIGURE_PIXELS = 40


@dataclass
class Block:
    text: str
    bbox: tuple[float, float, float, float]
    size: float = 0.0
    bold: bool = False
    kind: str = "text"  # text | image
    is_caption: bool = False
    caption_label: str = ""
    caption_kind: str = ""
    caption_rest: str = ""
    section: str = ""
    section_number: int = 0

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def y0(self) -> float:
        return self.bbox[1]


@dataclass
class ParsedPage:
    page_no: int
    blocks: list[Block]
    text: str
    n_images: int
    is_scanned: bool
    quality: str


@dataclass
class ParsedDocument:
    title: str
    authors: list[str]
    abstract: str
    pages: list[ParsedPage]
    figures: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    n_pages: int = 0


# --------------------------------------------------------------------------- text
def clean_text(text: str) -> str:
    """De-hyphenate line breaks and normalise whitespace/ligatures."""
    text = text.replace("\u00ad", "")
    # Join words broken across lines: "retrie-\nval" -> "retrieval"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return normalize(text)


def _span_text(span: dict) -> str:
    return span.get("text", "")


def extract_blocks(page: pymupdf.Page) -> list[Block]:
    """Extract text and image blocks with style information."""
    try:
        data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    except Exception:
        return []
    blocks: list[Block] = []
    for raw in data.get("blocks", []):
        bbox = tuple(round(float(v), 2) for v in raw.get("bbox", (0, 0, 0, 0)))
        if raw.get("type") == 1:  # image
            if bbox[2] - bbox[0] > 20 and bbox[3] - bbox[1] > 20:
                blocks.append(Block(text="", bbox=bbox, kind="image"))
            continue
        lines: list[str] = []
        sizes: list[float] = []
        bold = False
        for line in raw.get("lines", []):
            spans = line.get("spans", [])
            line_text = ""
            for span in spans:
                piece = _span_text(span)
                if not piece:
                    continue
                if line_text and not line_text.endswith(" ") and not piece.startswith(" "):
                    line_text += " "
                line_text += piece
                sizes.append(float(span.get("size", 0)))
                bold = bold or bool(int(span.get("flags", 0)) & 16)
            if line_text.strip():
                lines.append(line_text)
        text = clean_text("\n".join(lines))
        if not text or len(text) < 2:
            continue
        blocks.append(
            Block(
                text=text,
                bbox=bbox,
                size=round(max(sizes) if sizes else 0.0, 1),
                bold=bold,
            )
        )
    return blocks


# ----------------------------------------------------------------- order blocks
def order_blocks(blocks: list[Block], page_width: float) -> list[Block]:
    """Order blocks for two-column academic layouts.

    Strategy: find a vertical gutter; split the page into horizontal bands at
    full-width blocks (title/abstract/wide figures); inside each band read the
    left column top-to-bottom, then the right column.
    """
    if not blocks:
        return []
    if page_width <= 0:
        return sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))

    narrow = [b for b in blocks if b.width < 0.72 * page_width]
    left = [b for b in narrow if (b.bbox[0] + b.bbox[2]) / 2 < page_width * 0.46]
    right = [b for b in narrow if (b.bbox[0] + b.bbox[2]) / 2 > page_width * 0.54]
    two_column = len(left) >= 3 and len(right) >= 3

    if not two_column:
        return sorted(blocks, key=lambda b: (round(b.bbox[1] / 6), b.bbox[0]))

    wide = [b for b in blocks if b.width >= 0.72 * page_width]
    ordered: list[Block] = []
    remaining = sorted(blocks, key=lambda b: b.bbox[1])

    # Split into bands separated by wide blocks.
    band: list[Block] = []
    for b in remaining:
        if b in wide:
            ordered.extend(_order_band(band, page_width))
            band = []
            ordered.append(b)
        else:
            band.append(b)
    ordered.extend(_order_band(band, page_width))
    return ordered


def _order_band(band: list[Block], page_width: float) -> list[Block]:
    if not band:
        return []
    left = sorted([b for b in band if (b.bbox[0] + b.bbox[2]) / 2 <= page_width / 2], key=lambda b: b.bbox[1])
    right = sorted([b for b in band if (b.bbox[0] + b.bbox[2]) / 2 > page_width / 2], key=lambda b: b.bbox[1])
    return left + right


# ----------------------------------------------------------- marginal removal
def _marginal_candidates(doc: pymupdf.Document, pages_blocks: list[list[Block]]) -> set[str]:
    counts: dict[str, int] = {}
    for blocks in pages_blocks:
        seen = set()
        for b in (blocks[:2] + blocks[-2:]):
            key = re.sub(r"\d+", "#", b.text.lower())[:90]
            if key and len(b.text) < 120 and key not in seen:
                seen.add(key)
                counts[key] = counts.get(key, 0) + 1
    threshold = max(3, int(len(pages_blocks) * 0.4))
    return {k for k, v in counts.items() if v >= threshold}


def _is_marginal(block: Block, marginals: set[str]) -> bool:
    if PAGE_NUM_RE.match(block.text) and len(block.text) < 12:
        return True
    key = re.sub(r"\d+", "#", block.text.lower())[:90]
    return key in marginals


# ------------------------------------------------------------------- headings
def _body_font_size(blocks: list[Block]) -> float:
    sizes = [b.size for b in blocks if b.kind == "text" for _ in range(max(1, word_count(b.text)))]
    return statistics.median(sizes) if sizes else 10.0


def _looks_like_heading(block: Block, body_size: float) -> bool:
    if block.kind != "text" or block.is_caption:
        return False
    text = block.text.strip()
    if not text or len(text) > 120 or word_count(text) > 18:
        return False
    # Author affiliations are often typeset larger than body text and must not
    # become section names (it poisons section-based retrieval).
    if re.search(r"(university|institute|department|laborator|college|school of|inc\.|corp\.|@)", text, re.I):
        return False
    if text.endswith((".", ";", ",")) and not HEADING_NUM_RE.match(text):
        return False
    if BULLET_RE.match(text):
        return False
    if HEADING_NUM_RE.match(text):
        return True
    if block.size >= body_size * 1.18:
        return True
    if block.bold and block.size >= body_size * 1.03 and len(text) < 80:
        return True
    return bool(re.fullmatch(r"(abstract|introduction|related work|method(s|ology)?|approach|"
                             r"experiments?|results?|evaluation|discussion|conclusion(s)?|limitations?|"
                             r"references|appendix|acknowledg(e)?ments?)", text, re.I))


def _assign_sections(blocks: list[Block], body_size: float, initial: str = "Front matter") -> str:
    current = initial
    number = 0
    for block in blocks:
        if _looks_like_heading(block, body_size):
            number += 1
            current = block.text.strip()
            block.section = ""
            # Normalise obvious headings for display.
            block.text = re.sub(r"\s+", " ", block.text).strip()
            continue
        block.section = current
        block.section_number = number
    return current


# ------------------------------------------------------------------- captions
def detect_captions(blocks: list[Block]) -> None:
    for block in blocks:
        if block.kind != "text":
            continue
        m = CAPTION_RE.match(block.text)
        if not m:
            continue
        rest = m.group("rest").strip()
        # Reject in-text references such as "Figure 3 shows that ..." because
        # they lack the caption separator and tend to be short fragments.
        if len(rest) < 15:
            continue
        if len(block.text) > 1400:
            continue
        kind_raw = m.group("kind").lower()
        kind = "table" if kind_raw.startswith("tab") else "figure"
        label = f"{'Table' if kind == 'table' else 'Figure'} {m.group('num')}"
        block.is_caption = True
        block.caption_kind = kind
        block.caption_label = label
        block.caption_rest = rest


# ------------------------------------------------------------------ figure crop
def _union(rects: list[pymupdf.Rect]) -> pymupdf.Rect:
    out = rects[0]
    for r in rects[1:]:
        out = out | r
    return out


def _figure_region(page: pymupdf.Page, caption: Block, blocks: list[Block]) -> tuple[pymupdf.Rect | None, str]:
    """Find the visual region belonging to a caption.

    Order of preference:
      1. embedded raster image(s) near the caption,
      2. vector drawing cluster above/below the caption (architecture diagrams,
         plots and tables drawn with lines),
      3. for tables with no drawings, the text-cell band above the caption.
    """
    page_rect = page.rect
    cap = pymupdf.Rect(caption.bbox)

    def _images(above: bool) -> list[pymupdf.Rect]:
        found: list[pymupdf.Rect] = []
        for b in blocks:
            if b.kind != "image":
                continue
            r = pymupdf.Rect(b.bbox)
            if r.width < 60 or r.height < 40:
                continue
            gap = (cap.y0 - r.y1) if above else (r.y0 - cap.y1)
            if -40 <= gap < 420:
                overlap = min(r.x1, cap.x1) - max(r.x0, cap.x0)
                if overlap > min(r.width, cap.width) * 0.25:
                    found.append(r)
        return found

    for above in (True, False):
        cands = _images(above)
        if cands:
            nearest = min(cands, key=lambda r: abs((cap.y0 - r.y1) if above else (r.y0 - cap.y1)))
            group = [r for r in cands if abs(r.y0 - nearest.y0) < 30 and abs(r.x0 - nearest.x0) < page_rect.width * 0.5]
            return _union(group), "embedded"

    # Vector graphics: union every drawing in the band, then sanity-check size.
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    all_rects = []
    for d in drawings:
        r = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        if r.is_empty or (r.width < 2 and r.height < 2):
            continue
        if r.y0 > page_rect.y0 + 10 and r.y1 < page_rect.y1 - 10:
            all_rects.append(r)
    for above in (True, False):
        band: list[pymupdf.Rect] = []
        for r in all_rects:
            gap = (cap.y0 - r.y1) if above else (r.y0 - cap.y1)
            if -10 <= gap < 450:
                band.append(r)
        if band:
            u = _union(band) & page_rect
            if u.height > 50 and u.width > page_rect.width * 0.22:
                return u, "page_region"

    # Table fallback: the table body is typeset text, not drawings.
    if caption.caption_kind == "table":
        band_blocks = [
            b for b in blocks
            if b.kind == "text" and not b.is_caption
            and cap.y0 - 500 < b.bbox[3] <= cap.y0
        ]
        if len(band_blocks) >= 3:
            x0 = min(b.bbox[0] for b in band_blocks)
            x1 = max(b.bbox[2] for b in band_blocks)
            y0 = min(b.bbox[1] for b in band_blocks)
            if cap.y0 - y0 > 80 and x1 - x0 > page_rect.width * 0.3:
                return pymupdf.Rect(x0 - 4, y0 - 4, x1 + 4, cap.y0 - 2), "page_region"
    return None, "none"


def _save_region(page: pymupdf.Page, rect: pymupdf.Rect, out_path: Path) -> bool:
    try:
        rect = pymupdf.Rect(rect) & page.rect
        if rect.width < MIN_FIGURE_PIXELS or rect.height < MIN_FIGURE_PIXELS:
            return False
        # Small padding so axis labels / captions-in-image are not clipped.
        rect = pymupdf.Rect(rect.x0 - 2, rect.y0 - 2, rect.x1 + 2, rect.y1 + 2) & page.rect
        pix = page.get_pixmap(clip=rect, dpi=150, alpha=False)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_path))
        return True
    except Exception:
        return False


# -------------------------------------------------------------------- metadata
def _guess_title(page1: list[Block], meta: dict) -> str:
    meta_title = (meta.get("title") or "").strip()
    if 12 < len(meta_title) < 300 and "untitled" not in meta_title.lower() and "@" not in meta_title:
        return normalize(meta_title)
    candidates = [b for b in page1 if b.kind == "text" and 15 < len(b.text) < 320 and b.size > 0]
    if not candidates:
        return meta_title or "Untitled paper"
    biggest = max(candidates, key=lambda b: b.size)
    top = [b for b in candidates if b.bbox[1] <= biggest.bbox[3] + 5]
    text = " ".join(b.text for b in sorted(top, key=lambda b: b.bbox[1]))
    return normalize(text)[:300]


def _guess_authors(page1: list[Block], title: str, meta: dict) -> list[str]:
    meta_author = (meta.get("author") or "").strip()
    if meta_author and len(meta_author) < 300:
        parts = re.split(r"[;,]", meta_author)
        names = [re.sub(r"\s+", " ", p).strip() for p in parts if len(p.strip()) > 2]
        if names:
            return names[:12]
    # Heuristic: the line(s) directly below the title, before the abstract.
    below = [b for b in page1 if b.kind == "text" and b.bbox[1] > 0 and title[:20].lower() in b.text.lower()]
    start_y = below[0].bbox[3] if below else 0
    candidates = [
        b.text for b in page1
        if b.kind == "text" and b.bbox[1] > start_y and b.bbox[1] < start_y + 220
        and len(b.text) < 300 and not b.text.lower().startswith("abstract")
        and "@" not in b.text and not re.search(r"university|institute|laborator|department|school", b.text, re.I)
    ]
    if not candidates:
        return []
    raw = candidates[0]
    parts = [p.strip() for p in re.split(r",| and ", raw) if 2 < len(p.strip()) < 60]
    return parts[:12]


def _extract_abstract(pages: list[ParsedPage]) -> str:
    for page in pages[:3]:
        for i, b in enumerate(page.blocks):
            if re.fullmatch(r"abstract", b.text.strip(), re.I) or b.text.strip().lower().startswith("abstract—"):
                collected: list[str] = []
                inline = re.sub(r"^abstract[\s—:-]*", "", b.text.strip(), flags=re.I)
                if len(inline) > 40:
                    collected.append(inline)
                for nb in page.blocks[i + 1 : i + 4]:
                    if _looks_like_heading(nb, 10) or nb.is_caption:
                        break
                    collected.append(nb.text)
                    if sum(word_count(t) for t in collected) > 60:
                        break
                text = normalize(" ".join(collected))
                if len(text) > 80:
                    return text[:2400]
    return ""


# ------------------------------------------------------------------------ main
def parse_pdf(
    path: str | Path,
    *,
    figures_dir: str | Path | None = None,
    paper_id: str | None = None,
) -> ParsedDocument:
    """Parse a PDF into page-anchored text, sections and figure records."""
    path = Path(path)
    pid = paper_id or path.stem
    doc = pymupdf.open(path)
    warnings: list[str] = []
    if doc.needs_pass:
        doc.close()
        raise ValueError("Password-protected PDF")
    meta = dict(doc.metadata or {})

    raw_pages: list[list[Block]] = []
    for page in doc:
        raw_pages.append(extract_blocks(page))

    marginals = _marginal_candidates(doc, raw_pages)

    pages: list[ParsedPage] = []
    running_section = "Front matter"
    for idx, page in enumerate(doc):
        blocks = [b for b in raw_pages[idx] if not (b.kind == "text" and _is_marginal(b, marginals))]
        blocks = order_blocks(blocks, page.rect.width)
        body = _body_font_size([b for b in blocks if b.kind == "text"]) or 10.0
        detect_captions(blocks)
        running_section = _assign_sections(blocks, body, running_section)
        text = clean_text(" ".join(b.text for b in blocks if b.kind == "text" and not b.is_caption))
        if len(text) < 120 and len(page.get_images(full=True)) > 0:
            quality, scanned = "low", True
        elif len(text) < 600:
            quality, scanned = "medium", False
        else:
            quality, scanned = "high", False
        pages.append(
            ParsedPage(
                page_no=idx + 1,
                blocks=blocks,
                text=text,
                n_images=len(page.get_images(full=True)),
                is_scanned=scanned,
                quality=quality,
            )
        )
        if scanned:
            warnings.append(f"Page {idx + 1} has little extractable text (possible scan); flagged for OCR.")

    # ---- figures -----------------------------------------------------------
    figure_records: list[dict] = []
    seen_labels: set[str] = set()
    fig_dir = Path(figures_dir) / pid if figures_dir else None
    for idx, page in enumerate(doc):
        blocks = pages[idx].blocks
        for bi, block in enumerate(blocks):
            if not block.is_caption:
                continue
            label = block.caption_label
            if label in seen_labels:
                label = f"{label} (p{idx + 1})"
            seen_labels.add(label)
            caption_text = normalize(block.text)
            prev_text = ""
            next_text = ""
            for j in range(bi - 1, max(-1, bi - 3), -1):
                if blocks[j].kind == "text" and not blocks[j].is_caption:
                    prev_text = blocks[j].text[-400:]
                    break
            for j in range(bi + 1, min(len(blocks), bi + 3)):
                if blocks[j].kind == "text" and not blocks[j].is_caption:
                    next_text = blocks[j].text[:300]
                    break
            linked = normalize(f"{prev_text} {next_text}")
            rect, source = _figure_region(page, block, blocks)
            image_path = None
            if rect is not None and fig_dir is not None:
                slug = re.sub(r"[^a-z0-9]+", "", label.lower())
                out = fig_dir / f"p{idx + 1}_{slug}.png"
                if _save_region(page, rect, out):
                    image_path = str(out)
                else:
                    source = "none"
            figure_records.append(
                {
                    "figure_id": f"{pid}:{re.sub(r'[^a-z0-9]+', '', label.lower())}",
                    "paper_id": pid,
                    "page_no": idx + 1,
                    "kind": block.caption_kind,
                    "label": label,
                    "caption": caption_text,
                    "section": block.section or "",
                    "image_path": image_path,
                    "bbox": tuple(rect) if rect is not None else None,
                    "image_source": source,
                    "ocr_text": "",
                    "linked_text": linked[:1200],
                    "vlm_description": "",
                    "vlm_model": "",
                }
            )

    page1_blocks = pages[0].blocks if pages else []
    title = _guess_title(page1_blocks, meta)
    authors = _guess_authors(page1_blocks, title, meta)
    abstract = _extract_abstract(pages)
    if not any(p.quality == "high" for p in pages):
        warnings.append("No page produced high-quality text; results may be unreliable.")
    if not figure_records:
        warnings.append("No figure or table captions were detected in this PDF.")

    doc.close()
    return ParsedDocument(
        title=title,
        authors=authors,
        abstract=abstract,
        pages=pages,
        figures=figure_records,
        warnings=warnings,
        metadata={
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "file_size": path.stat().st_size,
            "format": meta.get("format", ""),
            "creator": meta.get("creator", ""),
        },
        n_pages=len(pages),
    )
