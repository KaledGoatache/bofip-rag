"""Download, normalise, filter and clean the BOFiP-Impôts corpus.

Source: "BOFiP Impôts - publications en vigueur" (DGFiP), listed on data.gouv.fr and
served by data.economie.gouv.fr (Opendatasoft). We do not hard-code the column names:
the export schema has changed over time, so columns are detected from their content
and the mapping is printed so you can check it once.

Output: data/docs.parquet, one row per document in force, columns:
    doc_id        stable id without the date suffix, e.g. BOI-TVA-CHAMP-10-10-10  (use in gold_docs)
    boi_id        full legal id with date, e.g. BOI-TVA-CHAMP-10-10-10-20230301
    serie, division, valid_from (YYYY-MM-DD), title, url, text
"""
from __future__ import annotations

import re
from pathlib import Path

import httpx
import pandas as pd
from bs4 import BeautifulSoup

from .config import settings

ODS_BASE = "https://data.economie.gouv.fr/api/explore/v2.1/catalog/datasets/bofip-vigueur/exports"

BOI_RE = re.compile(r"\bBOI-[A-Z]+(?:-[A-Z0-9]+)*\b")
DATE_SUFFIX_RE = re.compile(r"-(\d{8})$")


# ---------------------------------------------------------------- download
def download(fmt: str = "parquet", out_dir: Path | None = None) -> Path:
    """Download the full export (all series). Filtering happens locally."""
    out_dir = out_dir or settings.raw_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"bofip-vigueur.{fmt}"
    url = f"{ODS_BASE}/{fmt}"
    print(f"Downloading {url} -> {out}")
    with httpx.stream("GET", url, timeout=600, follow_redirects=True) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    print(f"Saved {out.stat().st_size / 1e6:.1f} MB")
    return out


def read_raw(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".csv":
        return pd.read_csv(path, sep=None, engine="python")
    raise ValueError(f"Unsupported file type: {path}")


# ---------------------------------------------------------------- schema detection
def _str_sample(s: pd.Series, n: int = 300) -> pd.Series:
    return s.dropna().astype(str).head(n)


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    cols = list(df.columns)
    lower = {c: c.lower() for c in cols}

    def by_name(*keys: str) -> str | None:
        for k in keys:
            for c in cols:
                if k in lower[c]:
                    return c
        return None

    # id column: highest share of values that look like BOI ids
    id_col, best = None, 0.0
    for c in cols:
        s = _str_sample(df[c])
        if s.empty:
            continue
        share = s.str.match(r"^\s*BOI-").mean()
        if share > best:
            id_col, best = c, share
    if best < 0.3:
        id_col = by_name("identifiant_juridique", "identifiant", "id")

    # text columns: longest average string length
    lengths = {}
    for c in cols:
        if c == id_col:
            continue
        s = _str_sample(df[c], 100)
        if not s.empty:
            lengths[c] = s.str.len().mean()
    long_cols = sorted(lengths, key=lengths.get, reverse=True)
    html_col = next((c for c in long_cols[:4] if _str_sample(df[c], 50).str.contains(r"<p|<div|<h\d", regex=True).mean() > 0.5), None)
    text_col = next((c for c in long_cols[:4] if c != html_col and lengths[c] > 300), None)

    return {
        "id": id_col,
        "title": by_name("titre", "title", "intitule"),
        "date": by_name("debut_de_validite", "date_de_debut", "debut", "date_publication", "date"),
        "url": by_name("permalien", "url", "lien", "link"),
        "serie": by_name("serie"),
        "division": by_name("division"),
        "type": by_name("type"),
        "html": html_col,
        "text": text_col,
    }


# ---------------------------------------------------------------- id parsing
def parse_boi_id(boi_id: str) -> dict[str, str | None]:
    """BOI-TVA-CHAMP-10-10-20120912 -> serie TVA, division CHAMP, date 2012-09-12."""
    boi_id = boi_id.strip()
    m = DATE_SUFFIX_RE.search(boi_id)
    date = None
    base = boi_id
    if m:
        d = m.group(1)
        date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
        base = boi_id[: m.start()]
    parts = base.split("-")
    serie = parts[1] if len(parts) > 1 else None
    division = parts[2] if len(parts) > 2 and not parts[2].isdigit() else None
    return {"doc_id": base, "serie": serie, "division": division, "date": date}


# ---------------------------------------------------------------- cleaning
_WS = re.compile(r"[ \t  ]+")
_BOILERPLATE = [
    re.compile(r"^Bulletin Officiel des Finances Publiques-Imp[oô]ts$", re.I),
    re.compile(r"^Export[ée] le\s*:", re.I),
    re.compile(r"^Page \d+/\d+", re.I),
    re.compile(r"^https?://bofip\.impots\.gouv\.fr\S*$", re.I),
    re.compile(r"^Identifiant juridique\s*:", re.I),
    re.compile(r"^Date de publication\s*:", re.I),
]


def _norm(s: str) -> str:
    s = s.replace("­", "")  # soft hyphen
    return _WS.sub(" ", s).strip()


def html_to_lines(html: str) -> list[str]:
    """HTML -> list of lines. Paragraph numbers become standalone digit lines,
    headings are prefixed with '## ', table rows are joined with ' | '."""
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    lines: list[str] = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "blockquote"]):
        # skip nested duplicates: text inside a table row or list item is emitted by the parent
        if el.name != "tr" and el.find_parent("tr"):
            continue
        if el.name == "p" and el.find_parent("li"):
            continue
        cls = " ".join(el.get("class", [])).lower()
        if el.name == "tr":
            cells = [_norm(td.get_text(" ")) for td in el.find_all(["td", "th"])]
            txt = " | ".join(c for c in cells if c)
        else:
            txt = _norm(el.get_text(" "))
        if not txt:
            continue
        if "numero-de-paragraphe" in cls or "numero_de_paragraphe" in cls:
            lines.append(re.sub(r"\D", "", txt) or txt)
        elif el.name.startswith("h") or "titre" in cls:
            lines.append("## " + txt)
        else:
            lines.append(txt)
    if not lines:  # html without block structure
        lines = [_norm(x) for x in soup.get_text("\n").splitlines()]
    return [l for l in lines if l]


def clean_lines(lines: list[str]) -> list[str]:
    out = []
    for l in lines:
        l = _norm(l)
        if not l or any(p.search(l) for p in _BOILERPLATE):
            continue
        out.append(l)
    return out


def doc_text(row: pd.Series, cols: dict[str, str | None]) -> str:
    html = row.get(cols["html"]) if cols["html"] else None
    if isinstance(html, str) and html.strip():
        lines = html_to_lines(html)
    else:
        raw = row.get(cols["text"]) if cols["text"] else ""
        lines = str(raw or "").splitlines()
    return "\n".join(clean_lines(lines))


# ---------------------------------------------------------------- main step
def build_docs(
    raw_path: Path,
    serie: str = "TVA",
    divisions: list[str] | None = None,
    max_docs: int | None = 500,
    out: Path | None = None,
    must_include: set[str] | None = None,
) -> pd.DataFrame:
    out = out or settings.docs_path
    df = read_raw(raw_path)
    cols = detect_columns(df)
    print(f"Raw rows: {len(df):,}  columns: {list(df.columns)}")
    print("Detected column mapping (check once!):")
    for k, v in cols.items():
        print(f"  {k:9s} -> {v}")
    if not cols["id"]:
        raise SystemExit("Could not find the BOI id column. Pass a different file or fix detect_columns().")

    df = df[df[cols["id"]].astype(str).str.match(r"^\s*BOI-")].copy()
    # prefix raw columns so parsed fields (serie, division...) never collide
    df.columns = [f"raw__{c}" for c in df.columns]
    cols = {k: (f"raw__{v}" if v else None) for k, v in cols.items()}
    parsed = df[cols["id"]].astype(str).map(parse_boi_id).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), parsed.reset_index(drop=True)], axis=1)

    if cols["date"]:
        d = pd.to_datetime(df[cols["date"]], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
        df["valid_from"] = d.fillna(df["date"])
    else:
        df["valid_from"] = df["date"]

    n_all = len(df)
    df = df[df["serie"] == serie]
    print(f"BOI docs: {n_all:,}; serie {serie}: {len(df):,}")
    print("Docs per division:\n" + df["division"].value_counts().to_string())
    if divisions:
        df = df[df["division"].isin(divisions)]
        print(f"After division filter {divisions}: {len(df):,}")

    # one row per doc_id: keep the latest version
    df = df.sort_values("valid_from").drop_duplicates("doc_id", keep="last")

    if max_docs and len(df) > max_docs:
        # stratified cap: keep each division's share, deterministic order; golden docs always kept
        must = df[df["doc_id"].isin(must_include or set())]
        rest = df[~df["doc_id"].isin(must["doc_id"])]
        frac = max(0, max_docs - len(must)) / max(1, len(rest))
        kept = (
            rest.sort_values("doc_id")
            .groupby("division", group_keys=False, dropna=False)[rest.columns.tolist()]
            .apply(lambda g: g.head(max(1, round(len(g) * frac))))
        )
        df = pd.concat([must, kept])
        print(f"Capped to {len(df)} docs (stratified by division, {len(must)} golden docs forced in). "
              "Prefer --divisions for a coherent subset.")

    df["text"] = df.apply(lambda r: doc_text(r, cols), axis=1)
    df["title"] = df[cols["title"]].astype(str) if cols["title"] else df["doc_id"]
    df["boi_id"] = df[cols["id"]].astype(str).str.strip()
    if cols["url"]:
        df["url"] = df[cols["url"]].astype(str)
    else:
        df["url"] = "https://bofip.impots.gouv.fr/rechercher?search=" + df["boi_id"]

    before = len(df)
    df = df[df["text"].str.len() > 200]
    if before - len(df):
        print(f"Dropped {before - len(df)} near-empty docs (<200 chars)")

    docs = df[["doc_id", "boi_id", "serie", "division", "valid_from", "title", "url", "text"]].reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    docs.to_parquet(out, index=False)
    print(f"Wrote {len(docs)} docs -> {out}")
    return docs
