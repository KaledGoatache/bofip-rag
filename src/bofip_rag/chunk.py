"""Structure-aware chunking on BOFiP's numbered paragraphs.

BOFiP doctrine is written as numbered paragraphs (10, 20, 30...) under headings
(I. A. 1. ...). Practitioners cite "BOI-TVA-... § 120", so a paragraph is the
natural citation unit. We:
  1. split each document into (paragraph number, heading, text) units;
  2. greedily merge consecutive units up to TARGET_TOKENS, never crossing a
     top-level heading change;
  3. split any single unit above MAX_TOKENS on sentence boundaries with overlap;
  4. prefix the indexed text with title + heading so short paragraphs keep context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import settings

TARGET_TOKENS = 400
MAX_TOKENS = 600
MIN_TOKENS = 60  # below this, a chunk may absorb the next unit even across a heading
OVERLAP_SENTENCES = 1

PARA_NUM_RE = re.compile(r"^(\d{1,4})$")
# "I. Champ", "A. Principe", "1. ...", "a. ...", "1°", with short length
HEADING_RE = re.compile(r"^(?:[IVX]{1,5}|[A-H]|\d{1,2}|[a-h])[\.°]\s+\S")
SENT_RE = re.compile(r"(?<=[\.;:!?])\s+(?=[A-ZÀ-ÖØ-Ý«(\d])")


def approx_tokens(text: str) -> int:
    # French with a BPE tokenizer: ~1 token per 4 characters is close enough for sizing.
    return max(1, len(text) // 4)


@dataclass
class Unit:
    para: str
    heading: str
    top_heading: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    para_start: str
    para_end: str
    heading: str
    text: str
    index_text: str
    n_tokens: int
    meta: dict = field(default_factory=dict)


def split_units(text: str) -> list[Unit]:
    units: list[Unit] = []
    para = "0"  # text before the first numbered paragraph (summary / intro)
    heading = ""
    top = ""
    buf: list[str] = []

    def flush():
        if buf:
            units.append(Unit(para, heading, top, " ".join(buf)))
            buf.clear()

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = PARA_NUM_RE.match(line)
        if m:
            flush()
            para = m.group(1)
            continue
        is_heading = line.startswith("## ") or (len(line) < 140 and HEADING_RE.match(line) and not line.endswith("."))
        if is_heading:
            flush()
            h = line.removeprefix("## ").strip()
            if re.match(r"^[IVX]{1,5}[\.°]", h) or line.startswith("## "):
                top = h
            heading = h
            continue
        buf.append(line)
    flush()
    return units


def _pack(pieces: list[str], overlap: int) -> list[str]:
    out, cur = [], []
    for p in pieces:
        cur.append(p)
        if approx_tokens(" ".join(cur)) >= TARGET_TOKENS:
            out.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
    if cur and (not out or len(cur) > overlap):
        out.append(" ".join(cur))
    return out


def _split_long(text: str) -> list[str]:
    """Sentence split first. BOFiP lists ("; - ...") and case-law citations often have no
    capitalised sentence starts, so fall back to ';' boundaries, then to word windows."""
    pieces = _pack(SENT_RE.split(text), OVERLAP_SENTENCES)
    out = []
    for p in pieces:
        if approx_tokens(p) <= MAX_TOKENS:
            out.append(p)
            continue
        sub = _pack(re.split(r"(?<=[;:])\s+", p), 1)
        for q in sub:
            if approx_tokens(q) <= MAX_TOKENS:
                out.append(q)
            else:  # hard word windows, ~300 words with 30 words overlap
                w = q.split()
                out += [" ".join(w[i : i + 300]) for i in range(0, max(1, len(w) - 30), 270)]
    return out or [text]


def chunk_document(doc: dict) -> list[Chunk]:
    units = split_units(doc["text"])
    chunks: list[Chunk] = []
    group: list[Unit] = []

    def emit(us: list[Unit], text: str | None = None, suffix: str = ""):
        body = text if text is not None else "\n".join(u.text for u in us)
        start, end = us[0].para, us[-1].para
        heading = next((x.heading for x in us if x.heading and x.heading != doc["title"]), "")
        cid = f"{doc['doc_id']}#{start}" + (f"-{end}" if end != start else "") + suffix
        prefix = f"{doc['title']}\n{heading}\n" if heading else f"{doc['title']}\n"
        chunks.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc["doc_id"],
                para_start=start,
                para_end=end,
                heading=heading,
                text=body,
                index_text=prefix + body,
                n_tokens=approx_tokens(body),
            )
        )

    def flush_group():
        if group:
            emit(list(group))
            group.clear()

    for u in units:
        t = approx_tokens(u.text)
        if t > MAX_TOKENS:
            flush_group()
            for i, piece in enumerate(_split_long(u.text)):
                emit([u], piece, suffix=f".{i + 1}")
            continue
        size = sum(approx_tokens(g.text) for g in group)
        crosses_top = group and u.top_heading != group[-1].top_heading and size >= MIN_TOKENS
        tiny = t < 30 and size + t <= MAX_TOKENS  # one-liners ("(20)", cross-refs) stay with the previous paragraph
        if group and not tiny and (size + t > TARGET_TOKENS or crosses_top):
            flush_group()
        group.append(u)
    flush_group()

    # make ids unique if paragraph numbers repeat (it happens in annex tables)
    seen: dict[str, int] = {}
    for c in chunks:
        if c.chunk_id in seen:
            seen[c.chunk_id] += 1
            c.chunk_id = f"{c.chunk_id}~{seen[c.chunk_id]}"
        else:
            seen[c.chunk_id] = 0
    return chunks


def build_chunks(docs_path: Path | None = None, out: Path | None = None) -> pd.DataFrame:
    docs = pd.read_parquet(docs_path or settings.docs_path)
    rows = []
    for doc in docs.to_dict("records"):
        for c in chunk_document(doc):
            rows.append(
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "boi_id": doc["boi_id"],
                    "serie": doc["serie"],
                    "division": doc["division"],
                    "valid_from": doc["valid_from"],
                    "title": doc["title"],
                    "url": doc["url"],
                    "para_start": c.para_start,
                    "para_end": c.para_end,
                    "heading": c.heading,
                    "text": c.text,
                    "index_text": c.index_text,
                    "n_tokens": c.n_tokens,
                }
            )
    df = pd.DataFrame(rows)
    out = out or settings.chunks_path
    df.to_parquet(out, index=False)
    print(f"Wrote {len(df)} chunks from {len(docs)} docs -> {out}")
    print(df["n_tokens"].describe().round(0).to_string())
    return df
