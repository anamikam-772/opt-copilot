"""Turn official documents into retrievable chunks.

Each chunk carries the metadata the critic needs: which document, which paragraph or
page, and whether the rule is in effect, final but not yet effective, or only proposed.
"""

import re
from dataclasses import asdict, dataclass, field
from datetime import date

from bs4 import BeautifulSoup

TARGET_WORDS = 300
OVERLAP_WORDS = 50


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    url: str
    authority: str
    status: str                      # in_effect | final_not_yet_effective | proposed | guidance
    section: str                     # e.g. "8 CFR 214.2(f)(10)(ii)(E)" or "91 FR 64570" or a page heading
    text: str
    published: str | None = None
    effective: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _window(words: list[str], target=TARGET_WORDS, overlap=OVERLAP_WORDS):
    if len(words) <= target:
        yield 0, words
        return
    step = target - overlap
    for i in range(0, len(words), step):
        yield i, words[i:i + target]
        if i + target >= len(words):
            break


# ---------------------------------------------------------------------------
# eCFR: paragraph-level paths like 214.2(f)(10)(ii)(E)
# ---------------------------------------------------------------------------

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50}


def _roman_value(s: str) -> int | None:
    if not s or any(c not in _ROMAN for c in s):
        return None
    total, prev = 0, 0
    for c in reversed(s):
        v = _ROMAN[c]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


def _letter_value(s: str) -> int | None:
    # a..z, then aa, bb, ... as CFR does
    if s.isalpha() and len(set(s)) == 1:
        return (ord(s[0].lower()) - 96) + 26 * (len(s) - 1)
    return None


# CFR levels: 0 a, 1 1, 2 i, 3 A, 4 (italic) 1, 5 (italic) i
def _value_at_level(marker: str, level: int) -> int | None:
    if level in (0,):
        return _letter_value(marker) if marker.islower() else None
    if level in (1, 4):
        return int(marker) if marker.isdigit() else None
    if level in (2, 5):
        return _roman_value(marker) if marker.islower() else None
    if level == 3:
        return _letter_value(marker) if marker.isupper() else None
    return None


class ParagraphTracker:
    """Tracks the current CFR paragraph path from a flat sequence of markers.

    For an ambiguous marker such as "(i)" (letter or roman numeral), prefer a first
    child one level deeper, then a sibling at the deepest matching level.
    """

    def __init__(self):
        self.path: list[tuple[str, int]] = []   # (marker, value) per level

    def push(self, marker: str) -> bool:
        """Place a marker; returns False if it could not be placed (path unchanged)."""
        depth = len(self.path)
        # 0. the first top-level paragraph of the section (e.g. starting the walk at "(a)" or "(e)")
        if depth == 0:
            v = _value_at_level(marker, 0)
            if v is not None:
                self.path = [(marker, v)]
                return True
            return False
        # 1. first child one level down
        if depth <= 5 and _value_at_level(marker, depth) == 1:
            self.path.append((marker, 1))
            return True
        # 2. next sibling at some existing level, deepest first
        for level in range(depth - 1, -1, -1):
            v = _value_at_level(marker, level)
            if v is not None and v == self.path[level][1] + 1:
                self.path = self.path[:level] + [(marker, v)]
                return True
        # 3. second child one level down: the first child was inline in its parent's
        #    text (e.g. "(7) Training Plan ... (i) ..." in one paragraph)
        if depth <= 5 and _value_at_level(marker, depth) == 2:
            self.path.append((marker, 2))
            return True
        # 4. can't place it: keep the current path rather than jumping to the top level,
        #    which would drop everything after it from the kept paragraphs
        return False

    def label(self) -> str:
        return "".join(f"({m})" for m, _ in self.path)


_LEADING_MARKERS = re.compile(r"^\s*((?:\(\s*[A-Za-z0-9]{1,4}\s*\))+)")
# heading then an em dash then a child marker; headings can contain parentheses
_DASH_MARKER = re.compile(r"^.{0,300}?(?:—|--)\s*\(\s*([A-Za-z0-9]{1,4})\s*\)", re.S)


def _markers(text: str) -> list[str]:
    m = _LEADING_MARKERS.match(text)
    if not m:
        return []
    found = re.findall(r"\(\s*([A-Za-z0-9]{1,4})\s*\)", m.group(1))
    rest = text[m.end():]
    # "(f) Students in colleges ...—(1) Admission." starts a child in the same <P>
    while (dm := _DASH_MARKER.match(rest)):
        found.append(dm.group(1))
        rest = rest[dm.end():]
    return found


def chunk_ecfr_xml(xml: str, *, doc_id: str, section: str, title_num: int, keep_paragraphs: list[str],
                   authority: str = "regulation", fetched_on: str | None = None) -> list[Chunk]:
    soup = BeautifulSoup(xml, "lxml-xml")
    head = soup.find("HEAD")
    doc_title = head.get_text(" ", strip=True) if head else f"{title_num} CFR {section}"
    tracker = ParagraphTracker()
    paras: list[tuple[str, str]] = []  # (path, text)
    for p in soup.find_all(["P", "FP"]):
        text = " ".join(p.get_text(" ", strip=True).split())
        if not text:
            continue
        for m in _markers(text):
            tracker.push(m)
        path = tracker.label()
        if keep_paragraphs and not any(path.startswith(f"({k})") for k in keep_paragraphs):
            continue
        paras.append((path, text))

    # merge consecutive paragraphs under the same 4-level parent until ~TARGET_WORDS
    chunks: list[Chunk] = []
    buf: list[tuple[str, str]] = []

    def parent(path: str) -> str:
        return "".join(re.findall(r"\([^)]+\)", path)[:4])

    def flush():
        if not buf:
            return
        first = buf[0][0]
        body = "\n".join(t for _, t in buf)
        cite = f"{title_num} CFR {section}{first}"
        anchor = f"p-{section}{first}"
        chunks.append(Chunk(
            id=f"{doc_id}#{first or 'intro'}#{len(chunks)}", doc_id=doc_id, doc_title=doc_title,
            url=f"https://www.ecfr.gov/current/title-{title_num}/section-{section}#{anchor}",
            authority=authority, status="in_effect", section=cite,
            text=f"{cite}\n{body}", extra={"fetched_on": fetched_on}))
        buf.clear()

    for path, text in paras:
        words_in_buf = sum(len(t.split()) for _, t in buf)
        if buf and (parent(path) != parent(buf[0][0]) or words_in_buf + len(text.split()) > TARGET_WORDS):
            flush()
        if len(text.split()) > TARGET_WORDS:
            for _, words in _window(text.split()):
                buf.append((path, " ".join(words)))
                flush()
        else:
            buf.append((path, text))
    flush()
    return chunks


# ---------------------------------------------------------------------------
# Federal Register: plain text with [[Page N]] markers
# ---------------------------------------------------------------------------

_PAGE = re.compile(r"\[\[Page (\d+)\]\]")
_HEADING = re.compile(r"^(?:[IVX]+\.|[A-Z]\.|\d+\.)\s+\S.{0,120}$")


def fr_status(fr_type: str, effective_on: str | None, today: date | None = None) -> str:
    today = today or date.today()
    t = (fr_type or "").lower()
    if "proposed" in t:
        return "proposed"
    if t == "rule":
        if effective_on and date.fromisoformat(effective_on) > today:
            return "final_not_yet_effective"
        return "in_effect"
    return "guidance"  # notices and other documents


def chunk_federal_register(raw_text: str, meta: dict, *, doc_id: str, authority: str = "federal_register",
                           today: date | None = None) -> list[Chunk]:
    if raw_text.lstrip().startswith("<"):
        raw_text = BeautifulSoup(raw_text, "lxml").get_text("\n")
    volume = (meta.get("citation") or "").split(" FR ")[0].strip() or "?"
    status = fr_status(meta.get("type", ""), meta.get("effective_on"), today)
    page = meta.get("start_page")
    heading = ""
    # (page, heading, word) stream
    stream: list[tuple[int | None, str, str]] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        pm = _PAGE.search(line)
        if pm:
            page = int(pm.group(1))
            line = _PAGE.sub("", line).strip()
            if not line:
                continue
        if _HEADING.match(line) and len(line.split()) <= 15:
            heading = line
        for w in line.split():
            stream.append((page, heading, w))

    chunks: list[Chunk] = []
    words = [w for _, _, w in stream]
    label = {"proposed": "PROPOSED RULE (not in effect)",
             "final_not_yet_effective": "FINAL RULE (not yet effective)",
             "in_effect": "FINAL RULE", "guidance": "NOTICE"}[status]
    for start, win in _window(words):
        pg, hd, _ = stream[start]
        cite = f"{volume} FR {pg}" if pg else meta.get("citation", doc_id)
        header = f"{label}: {meta.get('title', '')} ({cite})" + (f" - {hd}" if hd else "")
        chunks.append(Chunk(
            id=f"{doc_id}#p{pg}#{len(chunks)}", doc_id=doc_id, doc_title=meta.get("title", doc_id),
            url=meta.get("html_url", ""), authority=authority, status=status, section=cite,
            text=header + "\n" + " ".join(win), published=meta.get("publication_date"),
            effective=meta.get("effective_on"),
            extra={"fr_type": meta.get("type"), "document_number": meta.get("document_number"),
                   "comments_close_on": meta.get("comments_close_on")}))
    return chunks


# ---------------------------------------------------------------------------
# Pages captured from a browser as markdown (sites that block scripts)
# ---------------------------------------------------------------------------

def chunk_markdown(md: str, *, doc_id: str, url: str, authority: str) -> list[Chunk]:
    """`---` front matter (source/title/captured), then `## Heading` sections."""
    meta: dict[str, str] = {}
    body = md
    if md.startswith("---"):
        _, front, body = md.split("---", 2)
        for line in front.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    title = meta.get("title", doc_id)
    url = meta.get("source", url)
    sections: list[tuple[str, list[str]]] = [(title, [])]
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.strip():
            sections[-1][1].append(line.strip())

    chunks: list[Chunk] = []
    for heading, parts in sections:
        words = " ".join(parts).split()
        if not words:
            continue
        for _, win in _window(words):
            chunks.append(Chunk(
                id=f"{doc_id}#{len(chunks)}", doc_id=doc_id, doc_title=title, url=url,
                authority=authority, status="guidance", section=heading,
                text=f"{title} - {heading}\n" + " ".join(win),
                extra={"captured": meta.get("captured")}))
    return chunks


# ---------------------------------------------------------------------------
# Generic HTML guidance pages
# ---------------------------------------------------------------------------

def chunk_html(html: str, *, doc_id: str, url: str, authority: str) -> list[Chunk]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form", "aside"]):
        tag.decompose()
    title = (soup.title.get_text(strip=True) if soup.title else doc_id)
    root = soup.find("main") or soup.find("article") or soup.body or soup
    sections: list[tuple[str, list[str]]] = [(title, [])]
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td"]):
        text = " ".join(el.get_text(" ", strip=True).split())
        if not text:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            sections.append((text, []))
        elif el.find_parent(["li", "td"]) is None or el.name in ("li", "td"):
            sections[-1][1].append(text)

    chunks: list[Chunk] = []
    for heading, parts in sections:
        words = " ".join(parts).split()
        if not words:
            continue
        for _, win in _window(words):
            chunks.append(Chunk(
                id=f"{doc_id}#{len(chunks)}", doc_id=doc_id, doc_title=title, url=url,
                authority=authority, status="guidance", section=heading,
                text=f"{title} - {heading}\n" + " ".join(win)))
    return chunks
