"""Fetchers for the official sources. Run on your own machine (or in Cloud Build);
the corpus they produce is committed under data/corpus so Cloud Run never fetches
at request time."""

from datetime import date
from pathlib import Path

import httpx

ECFR = "https://www.ecfr.gov/api/versioner/v1"
FR = "https://www.federalregister.gov/api/v1"
UA = "opt-copilot/0.1 (student project; contact via GitHub)"
FR_FIELDS = ["title", "type", "abstract", "document_number", "publication_date", "effective_on",
             "comments_close_on", "html_url", "raw_text_url", "citation", "start_page", "agencies"]


def _client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": UA}, timeout=60, follow_redirects=True)


def ecfr_latest_date(title: int) -> str:
    with _client() as c:
        titles = c.get(f"{ECFR}/titles.json").json()["titles"]
    t = next(t for t in titles if t["number"] == title)
    return t.get("up_to_date_as_of") or t["latest_issue_date"]


def fetch_ecfr_section(title: int, part: int, section: str, on: str | None = None) -> tuple[str, str]:
    on = on or ecfr_latest_date(title)
    with _client() as c:
        r = c.get(f"{ECFR}/full/{on}/title-{title}.xml", params={"part": part, "section": section})
        r.raise_for_status()
    return check_not_blocked(r.text, str(r.url)), on


class BlockedPage(RuntimeError):
    """The site served an access-wall page instead of the document."""


def check_not_blocked(text: str, url: str) -> str:
    head = text[:3000].lower()
    if "request access" in head and ("automated" in head or "scraping" in head):
        raise BlockedPage(f"{url} returned an access-wall page, not the document")
    return text


def govinfo_fr_url(publication_date: str, document_number: str) -> str:
    """GPO's official copy of a Federal Register document (plain text with [[Page N]] markers)."""
    return f"https://www.govinfo.gov/content/pkg/FR-{publication_date}/html/{document_number}.htm"


def fetch_fr_document(document_number: str) -> tuple[dict, str]:
    # Metadata (type, effective date, citation) from the Federal Register API; full text
    # from govinfo.gov, because federalregister.gov's raw-text pages refuse scripts.
    with _client() as c:
        meta = c.get(f"{FR}/documents/{document_number}.json",
                     params=[("fields[]", f) for f in FR_FIELDS]).raise_for_status().json()
        url = govinfo_fr_url(meta["publication_date"], document_number)
        raw = check_not_blocked(c.get(url).raise_for_status().text, url)
    meta["text_url"] = url
    return meta, raw


def search_federal_register(term: str, since: date, per_page: int = 20) -> list[dict]:
    """Used by the policy scout: newest documents mentioning `term` since a date."""
    params = [("conditions[term]", term),
              ("conditions[publication_date][gte]", since.isoformat()),
              ("order", "newest"), ("per_page", str(per_page))]
    params += [("fields[]", f) for f in FR_FIELDS]
    with _client() as c:
        return c.get(f"{FR}/documents.json", params=params).raise_for_status().json().get("results", [])


def fetch_html(url: str, file: str | None, repo_root: Path) -> tuple[str, str]:
    """Prefer a browser-saved copy if present (some .gov sites block scripts)."""
    if file and (repo_root / file).exists():
        return (repo_root / file).read_text(encoding="utf-8", errors="replace"), "file"
    with _client() as c:
        r = c.get(url)
        r.raise_for_status()
        return check_not_blocked(r.text, url), "web"
