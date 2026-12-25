# Changelog

## 0.1.0 - 2026-12-25

First version.

- Analyzer: Unicode tokenizer, NFKC and case folding, Lucene's English stop
  words, Porter stemmer written from the paper.
- Index: immutable segment files with a front-coded term dictionary,
  variable-byte postings in blocks of 128 with a skip table, positions,
  stored documents, per-section checksums; deletes by side file; segment
  merging with a size-tiered policy; atomic commits.
- Search: BM25, AND / OR / NOT, phrases (with stop-word gaps), prefixes,
  fields and boosts; three execution modes (tree, exhaustive, MaxScore)
  that return identical results.
- Spelling suggestions (edit distance over the dictionary) and highlighted
  snippets.
- Commands: `index`, `search`, `suggest`, `delete`, `merge`, `stats`,
  `verify`, `eval`, `bench`, `difftest`.
- Verification: differential tests against a brute-force reference, eight
  planted bugs that the tests must catch, property tests for the codec.
