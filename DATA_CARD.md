# Data card: BOFiP-Impôts, série TVA (subset)

Fill the TODO numbers from `data/stats.json` (`uv run bofip stats --sample 20`).

## Source
- Dataset: "BOFiP Impôts - publications en vigueur", producer DGFiP, listed on data.gouv.fr, served by
  data.economie.gouv.fr (`bofip-vigueur`).
- Content: administrative doctrine in force (commentaires des dispositions fiscales), one row per document.
- Download date: TODO. Licence: Licence Ouverte / Etalab (check on the dataset page).

## Selection
- Kept documents whose legal id starts with `BOI-TVA-` (série TVA). Why: one coherent tax, the use case
  ("assistant for accountants on VAT doctrine") is narrow enough to evaluate, and answers are often
  short facts (rate, threshold, deadline) that a golden set can check.
- One row per `doc_id` (legal id without the date suffix), latest version kept.
- Size: TODO docs of TODO in the TVA series. If capped at ~500: stratified by division, with all golden
  documents forced in (`--must-include`). Divisions kept: TODO.
- Excluded: other series (IR, IS, BIC...), actualités (ACTU-*), near-empty documents (<200 characters).

## Quick analysis (TODO from stats.json)
- Docs per division: TODO (CHAMP, BASE, LIQ, DED, DECLA, SECT, ...)
- Document length (approx tokens): median TODO, p75 TODO, max TODO
- Validity dates: from TODO to TODO; docs updated since 2024: TODO
- Share of documents with numbered paragraphs: TODO

## Cleaning
- HTML to text; paragraph numbers kept as standalone markers; headings kept; table rows joined with " | ".
- Removed export boilerplate (headers, "Exporté le", page numbers, permalink lines), soft hyphens,
  non-breaking spaces.
- What we saw when reading 20 random docs: TODO (e.g. long rate tables, cross-references "cf. BOI-...").

## Chunking
- Unit: BOFiP numbered paragraph (§ 10, 20, 30...), the unit practitioners cite.
- Merge consecutive paragraphs up to ~400 tokens, never across a top-level heading (I., II.) unless the
  chunk is under 60 tokens; paragraphs over 600 tokens split on sentences with 1-sentence overlap.
- Indexed text = title + heading + body. Chunk id = `doc_id#start-end`.
- Result: TODO chunks, median TODO tokens.

## Known issues
- TODO after reading 20 random chunks.
