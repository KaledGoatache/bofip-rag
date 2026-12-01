# Data card: BOFiP-Impôts, série TVA (490-document snapshot)

## Source
- Dataset: [BOFiP Impôts - publications en vigueur](https://www.data.gouv.fr/datasets/bofip-impots-publications-en-vigueur),
  published by DGFiP and served by data.economie.gouv.fr (`bofip-vigueur`).
- Content: administrative tax doctrine in force, one row per document, HTML body.
- Shared snapshot: `data/docs.parquet` (490 documents, 3.2 MB), downloaded on 29 November 2026.
  Both benchmark runs and the retrieval comparison use this exact file.
- Licence: Licence Ouverte / Open Licence 2.0 (Etalab).

## Selection
- Kept documents whose legal id starts with `BOI-TVA-` (série TVA): one coherent tax, a narrow use case
  (VAT doctrine assistant for accountants), and many answers are short checkable facts (rate, threshold,
  deadline, formality).
- One row per `doc_id` (legal id without the date suffix), latest version kept. Golden-set documents are
  always kept (`--must-include`), the rest capped at ~500 with a stratified sample by division.
- Excluded: other series (IR, IS, BIC...), news items (ACTU-*), near-empty documents (<200 characters).

## Quick analysis
| | |
|---|---|
| Documents | 490 |
| Divisions | CHAMP 121, SECT 106, DECLA 85, DED 49, LIQ 41, BASE 32, IMM 31, AU 13, GEO 10, PROCD 1 |
| Document length (approx. tokens, 1 token ≈ 4 chars) | median 2,646, p25 529, p75 5,639, max 19,959 |
| Validity dates (`valid_from`) | 2012 to 2026; 126 docs unchanged since the BOFiP launch (12 Sept 2012), 123 updated since 2024, 57 in 2026 |
| Documents with numbered paragraphs | 94% |

The corpus is long-tailed: a quarter of documents are short (<530 tokens, often division summaries),
while sector and scope documents run to 20k tokens. Fixed-size chunking would cut the long ones
mid-argument, which is why we chunk on BOFiP's own paragraph structure.

## Cleaning
- HTML to text; paragraph numbers kept as standalone markers; headings kept (`## I. ...`); table rows
  joined with " | " (tables are rare: a handful of documents).
- Removed export boilerplate (headers, "Exporté le", page numbers, permalink lines), soft hyphens,
  non-breaking spaces.

What we saw reading 20 random documents and 20 random chunks (`bofip stats --sample 20`):
- Text is clean and well structured: headings (I., A., 1., a.) give meaningful section labels to chunks.
- Many recently updated documents open with an "Actualité liée : JJ/MM/AAAA : ..." line. We keep it: it
  dates the last change, which helps "latest / since" questions, but it lands in the intro chunk.
- Paragraphs embed rescrits (RES N°...) and Conseil d'État citations, so some paragraphs are long lists
  with no capitalised sentence starts.
- Dense cross-references ("cf. III § 110 du BOI-TVA-SECT-80-30-50-20"): an answer often lives in another
  document. The agent's `get_document` tool exists for this.
- Leftovers kept as-is: placeholders like "(40)" marking a renumbered paragraph, "PDF (523 Ko)" link labels.

## Chunking
- Unit: the BOFiP numbered paragraph (§ 10, 20, 30...), the unit practitioners cite.
- Merge consecutive paragraphs up to ~400 tokens, never across a top-level heading (I., II.) unless the
  running chunk is under 60 tokens; one-liners (<30 tokens) always stay with the previous paragraph.
- Paragraphs over 600 tokens split on sentences, then on ";" (list items), then on 300-word windows,
  with overlap. The first version only split on sentences and left 31 chunks above 600 tokens (up to
  1,900): case-law lists have no sentence breaks. It also produced 7 one-line chunks ("(20)", lone
  cross-references). Both fixed.
- Indexed text = title + heading + body. Chunk id = `doc_id#start-end` (e.g. `BOI-TVA-LIQ-30-20-50#40-60`).

| | |
|---|---|
| Chunks | 6,665 |
| Chunks per document | median 11, max 62 |
| Chunk length (approx. tokens) | median 243, p25 146, p75 357, min 22, max 596 |

## Known issues / risks
- `valid_from` is the date of the current version, not the date a rule took effect: "since 2024" means
  "doctrine updated since 2024".
- Cross-document answers depend on the agent following references; plain RAG will miss some.
- Snapshot ages: doctrine changes after the download date are not reflected.
