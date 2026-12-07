"""Build the corpus: uv run python -m opt_copilot.ingest.run

Writes data/corpus/chunks.jsonl and data/corpus/manifest.json. A source that fails
is reported and skipped; the rest still build.
"""

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from . import fetch
from .chunk import chunk_ecfr_xml, chunk_federal_register, chunk_html, chunk_markdown

ROOT = Path(__file__).resolve().parents[2]
SOURCES = Path(__file__).with_name("sources.yaml")
OUT = ROOT / "data" / "corpus"


class IncompleteSource(RuntimeError):
    pass


def check_expectations(src: dict, chunks: list) -> None:
    """Fail a source that parsed but is missing what we rely on (e.g. a dropped paragraph)."""
    if len(chunks) < src.get("min_chunks", 1):
        raise IncompleteSource(f"only {len(chunks)} chunks, expected at least {src['min_chunks']}")
    sections = [c.section for c in chunks]
    missing = [s for s in src.get("expect_sections", []) if not any(s in sec for sec in sections)]
    if missing:
        raise IncompleteSource(f"missing sections: {', '.join(missing)}")


def build_source(src: dict) -> tuple[list, dict]:
    chunks, info = _build(src)
    check_expectations(src, chunks)
    return chunks, info


def _build(src: dict) -> tuple[list, dict]:
    kind = src["kind"]
    if kind == "ecfr":
        xml, on = fetch.fetch_ecfr_section(src["title"], src["part"], src["section"])
        chunks = chunk_ecfr_xml(xml, doc_id=src["id"], section=src["section"], title_num=src["title"],
                                keep_paragraphs=src.get("keep_paragraphs", []),
                                authority=src["authority"], fetched_on=on)
        return chunks, {"version_date": on}
    if kind == "federal_register":
        meta, raw = fetch.fetch_fr_document(src["document_number"])
        chunks = chunk_federal_register(raw, meta, doc_id=src["id"], authority=src["authority"])
        return chunks, {k: meta.get(k) for k in ("title", "type", "publication_date", "effective_on",
                                                  "comments_close_on", "citation", "html_url")}
    if kind == "page":
        # captured from a browser because the site blocks scripts
        md = (ROOT / src["file"]).read_text(encoding="utf-8")
        chunks = chunk_markdown(md, doc_id=src["id"], url=src["url"], authority=src["authority"])
        return chunks, {"via": "browser capture"}
    if kind == "html":
        html, via = fetch.fetch_html(src["url"], src.get("file"), ROOT)
        chunks = chunk_html(html, doc_id=src["id"], url=src["url"], authority=src["authority"])
        return chunks, {"via": via}
    raise ValueError(f"unknown kind {kind}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="source ids to rebuild")
    args = ap.parse_args()

    sources = yaml.safe_load(SOURCES.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    chunks_path = OUT / "chunks.jsonl"
    existing = []
    if chunks_path.exists():
        existing = [json.loads(line) for line in chunks_path.read_text().splitlines() if line.strip()]

    todo = [s for s in sources if not args.only or s["id"] in args.only]
    rebuilt = {s["id"] for s in todo}
    keep = [c for c in existing if c["doc_id"] not in rebuilt]
    new_chunks, failures = [], []
    for src in todo:
        try:
            chunks, info = build_source(src)
            new_chunks += [c.to_dict() for c in chunks]
            statuses = sorted({c.status for c in chunks})
            manifest[src["id"]] = {**info, "chunks": len(chunks), "statuses": statuses,
                                   "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            print(f"ok    {src['id']:28s} {len(chunks):4d} chunks  {statuses}")
        except Exception as e:  # noqa: BLE001 - report and continue
            failures.append(src["id"])
            print(f"FAIL  {src['id']:28s} {type(e).__name__}: {e}", file=sys.stderr)

    all_chunks = keep + new_chunks
    chunks_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in all_chunks))
    manifest["_built_on"] = date.today().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n{len(all_chunks)} chunks -> {chunks_path.relative_to(ROOT)}")
    if failures:
        print("Failed: " + ", ".join(failures) + ". For html sources, save the page from your browser to "
              "its `file:` path in sources.yaml and rerun with --only <id>.", file=sys.stderr)
    return 1 if failures and not new_chunks else 0


if __name__ == "__main__":
    raise SystemExit(main())
