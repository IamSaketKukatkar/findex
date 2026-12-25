# findex walkthrough

This file explains every source file and the key functions in plain English.
Read it top to bottom once and you can explain the whole project in an
interview. The order follows the data: text comes in, becomes terms, the
terms go into an index on disk, and a query reads them back.

## The big picture in six sentences

1. A search engine cannot look at every document for every query, so it
   builds an **inverted index**: for each word, the sorted list of documents
   that contain it (a "postings list").
2. Words are first normalized by an **analyzer** (lower-case, stop words
   removed, endings cut off), so "Running" in a query finds "runs" in a
   document.
3. Postings lists are **compressed** (small gaps between document numbers,
   stored in as few bytes as possible) and cut into **blocks with a skip
   table**, so a reader can jump over the parts it does not need.
4. The index on disk is a set of **immutable segments**. Adding documents
   writes a new segment; **merging** combines small segments into a big one.
5. A query is parsed into a small tree, and each document that matches gets a
   **BM25** score: rare words count more, repeated words count less and less,
   long documents are not favoured.
6. To return the best ten results you do not need to score everything:
   **MaxScore** skips documents that provably cannot reach the top ten, and
   the tests check that it returns exactly what scoring everything returns.

## File by file

### `findex/codec.py` — variable-byte integers

Everything in a segment (document gaps, counts, positions, lengths,
dictionary fields) is a list of non-negative integers written in
variable-byte form: seven bits per byte, the top bit says "more bytes
follow". The number 5 is one byte, 300 is two.

- `encode_varint`, `encode_varints`: writing. If every value is below 128
  the result is simply `bytes(values)`.
- `decode_varint`, `decode_varints`: reading, with a clear `CodecError` when
  the data ends early or a number runs on for more than nine bytes.
- `decode_run(buf, count)`: decode a buffer that holds exactly `count`
  values. If the buffer is exactly `count` bytes long, every value must be a
  single byte, so `list(buf)` is the answer. This shortcut is why pure Python
  is fast enough here: most gaps and counts are small.
- `skip_varints`: find where the next `count` values end without decoding
  them (used when merging has to drop some documents' positions).

### `findex/stemmer.py` — the Porter stemmer

Written from Porter's 1980 paper. The paper defines the *measure* m of a
word (how many vowel-consonant groups it has) and five steps of suffix
rules, each allowed only if the remaining stem is long enough. `_measure`,
`_has_vowel`, `_ends_double_consonant` and `_ends_cvc` are the paper's
conditions; `_step1` to `_step5` are its steps. One subtle point: within a
step, the first suffix that matches is the only one tried, even if its
condition then fails. The stemmer is checked against all 23,531 words of
Porter's own test vocabulary.

### `findex/analysis.py` — text to terms

`Analyzer` has two switches (`stem`, `stopwords`) and three views of the
same pipeline:

- `terms(text)`: `(term, position)` pairs. Used for queries and by the
  reference engine.
- `tokens(text)`: the same plus character offsets, used for highlighting.
- `positions_by_term(text)`: what the indexer wants: for each term the list
  of positions, plus the number of kept tokens (the field length).

The tokenizer is a regular expression. For pure ASCII text it is
`[A-Za-z0-9]+`. For anything else it is a character class built once from
the Unicode database: every letter, number and combining mark. Marks are
included because in scripts such as Devanagari the vowels are marks, and
Python's own `\w` would cut those words apart. Each raw token is normalized
(NFKC plus case folding) and the result is cached, so a word is stemmed once
no matter how often it occurs.

A removed stop word still uses up a position. That is how the phrase
`"state of the art"` knows there must be two words between "state" and
"art".

### `findex/segment.py` — the file format

One segment is one file with eight sections and a JSON footer that records
where each section is and its CRC32.

Writing:

- `SegmentFile`: writes sections one after another, keeps offsets and
  checksums, and `finish` writes the footer and calls `fsync`.
- `TermsWriter.add_term(key, docs, tfs, pos)`: writes one term. Its postings
  are cut into blocks of 128. Each block holds the document gaps and then
  the term counts as two separate runs. A list longer than one block gets a
  **skip table** in front: for each block its last document number and its
  byte sizes. The term's dictionary entry is front-coded (only the part
  that differs from the previous key is stored) and dictionary entries are
  grouped in blocks of 32; the first key of each block goes into a small
  index that is kept in memory.
- `impact_frontier`: for each term, the few (term count, field length)
  pairs that could produce the term's highest BM25 score. MaxScore needs an
  upper bound on each term's score. Storing one number would tie the index
  to one set of BM25 parameters; storing this short list gives the exact
  maximum for any parameters.
- `StoredWriter`, `write_stored`, `write_ids`, `write_lens`: the original
  documents (JSON, zlib, in chunks of about 16 KB), the external ids, and
  the field lengths (4 bytes per document per field).
- `write_deletes` / `read_deletes`: the side file listing deleted document
  numbers, with its own checksum.

Reading:

- `SegmentReader`: memory-maps the file, checks the magic bytes and the
  footer checksum, loads the dictionary index and length tables.
  `lookup(key)` binary-searches the in-memory index and decodes one
  dictionary block. `iter_terms(prefix)` walks the dictionary in order
  (prefix queries, suggestions, merging). `verify()` recomputes every
  section checksum.
- `Postings`: a cursor over one term's postings. `next()` steps,
  `advance(target)` jumps: inside the current block it is a binary search;
  otherwise it binary-searches the skip table for the first block whose
  last document is >= target and decodes only that block. `tf()` decodes
  counts only when asked, `positions()` decodes positions only when asked.
- `BlockReader`: hands out postings in whole slices up to a document
  number, for the bulk part of MaxScore.

### `findex/index.py` — the index folder

- `IndexWriter.add`: analyzes each field and appends to an in-memory buffer:
  per term three growing arrays (documents, counts, already-encoded
  positions). It first calls `delete(id)`, so adding an existing id is an
  update.
- `IndexWriter.commit`: sorts the buffer's keys, writes a segment to a
  temporary file, renames it, writes any changed delete files, then writes
  a new `manifest.json` to a temporary file and renames it over the old
  one. That last rename is the commit point.
- `IndexWriter.delete`: looks the id up in the hidden `_id` field of every
  segment (the same inverted index answers "which document has this id")
  and marks the document in that segment's bitmap.
- `IndexWriter.merge` and `_merge_segments`: computes new document numbers
  (old number plus an offset, or a remap table when a segment has deletes),
  copies stored documents, concatenates length tables, and runs a k-way
  merge (`heapq.merge`) over the sorted dictionaries. Postings of the same
  term from different segments are concatenated in segment order, so they
  stay sorted.
- `IndexWriter.maybe_merge`: the policy. A segment's level is
  `floor(log_mergefactor(live documents))`; whenever `merge_factor` adjacent
  segments share a level they are merged.
- `IndexReader`: opens the segments named in the manifest and adds up the
  collection statistics (documents and tokens per field) that BM25 needs.

### `findex/query.py` — the query language

A hand-written recursive-descent parser. `_TOKEN` is the lexer. The grammar
functions are `sequence` (words next to each other), `or_expr`, `and_expr`,
`not_expr` and `primary`. The result is a tree of six node types: `Term`,
`Phrase`, `Prefix`, `And`, `Or`, `Not`. `parse_plain` skips the grammar and
treats the text as a bag of words, which is what test collections need.
`query_terms` collects the terms for highlighting.

### `findex/search.py` — scoring and top-k

`Searcher.search` parses, flattens nested ORs, and picks one of three modes.

- **tree**: `_scorer` builds one cursor object per query node per segment:
  `TermScorer`, `PhraseScorer` (intersects the terms' documents, then checks
  positions), `ListScorer` (a prefix expanded to a document list),
  `AndScorer` (leapfrog: the rarest child leads, the others `advance` to its
  document), `OrScorer`, `NotScorer`, `AllScorer`. All have the same four
  members: `doc`, `next()`, `advance()`, `score()`.
- **exhaustive** (`_run_exhaustive`): for a flat list of terms, one pass
  over each postings list adding into a dictionary of scores.
- **maxscore** (`_run_maxscore`): described below.

`_keep` is the top-k heap: a min-heap of `(score, -document)` whose root is
the worst hit kept. A new document only replaces the root if its score is
strictly higher, and documents arrive in increasing order, so on a tie the
older document stays.

#### MaxScore step by step

1. For each query term compute its upper bound in this segment from the
   stored impact frontier. Sort the terms by bound, smallest first, and
   compute prefix sums.
2. Let θ be the k-th best score so far. Terms whose prefix sum is <= θ are
   **non-essential**: a document containing only those cannot beat θ.
3. Take a window of document numbers. Add up the **essential** terms'
   postings for that window into a dictionary (fast bulk work).
4. For each document in the dictionary: if its partial score plus the
   non-essential bounds cannot beat θ, drop it. Otherwise probe the
   non-essential lists one by one with `advance` (this is where the skip
   table pays off), dropping the document as soon as it cannot make it.
5. A survivor gets its final score computed by adding the terms in query
   order, which makes the floating-point result bit-identical to the other
   modes, and goes into the heap. θ rises, more terms become non-essential.

### `findex/reference.py` — the slow, obviously correct engine

Keeps every document as a list of `(term, position)` and answers a query by
visiting every document with the textbook definition of each node type. No
index, no skipping, about 130 lines. It exists only so the tests have
something trustworthy to compare with.

### `findex/difftest.py` — the differential harness

`run_seed(seed)` builds a random index through a random history (adds,
replacements, deletes, commits, partial merges, policy merges, full merges)
while `_Model` tracks what the index should contain. At checkpoints `_check`
generates random queries as a small spec tree, renders the spec to query
text for the engine (`render`) and, separately and without the parser, to
query nodes for the reference (`expected`). `compare_with_reference`
checks documents, order and scores. `faults.py` holds eight planted bugs;
each must make this harness fail.

### `findex/suggest.py` — spelling suggestions

`suggest` walks the sorted dictionary of unstemmed words. `_scan` keeps a
stack of distance-table rows, one per character of the current word. Since
neighbouring words in a sorted list share beginnings, only the rows after
the shared part are recomputed, and when a beginning is already hopeless
all words under it are skipped. `edit_distance` is the plain version the
tests compare it with.

### `findex/highlight.py` — snippets

`find_matches` re-analyzes the stored text with offsets and keeps tokens
whose term is in the query. `snippet` slides a window over the matches,
prefers the window with the most different query words, widens it to the
requested width and avoids cutting words in half.

### `findex/evaluate.py` and `findex/bench.py`

`evaluate` reads a BEIR-format collection, runs each judged query and
computes nDCG@10, Recall@100/1000 and MRR@10 (`ndcg_at`, `recall_at`,
`mrr_at`). `run_bench` times each query in MaxScore and exhaustive mode and
reports percentiles and whether any answer differed.

### `findex/cli.py`

`build_parser` defines the ten subcommands. Every numeric flag has a
validating type function, so bad values end as a one-line usage error with
exit code 2. `main` maps exceptions to exit codes: usage and input errors 2,
damaged index 1, Ctrl-C 130.

### `scripts/`

`wiki_to_jsonl.py` converts a Wikipedia dump to JSON Lines,
`sample_titles.py` draws benchmark queries, `check_stemmer.py` compares the
stemmer with Porter's vocabulary, `reproduce.sh` reruns every measurement
in the README.

## Five likely interview questions

**1. Why is an inverted index fast, and what does a query like `apple AND
pie` actually do?**

The dictionary lookup for each word is a binary search over an in-memory
index plus one small block decode. That gives two sorted lists of document
numbers. AND is an intersection of sorted lists: take the shorter list's
next document, ask the longer list to `advance` to it. If the longer list
lands on the same number it is a match; if it lands further on, the shorter
list advances to that number. With the skip table, the longer list jumps
over whole blocks instead of decoding them. The cost is driven by the
shorter list, not by the size of the collection.

**2. How do you know MaxScore returns the right answer?**

Three layers. First the argument: a document is only skipped when its
partial score plus the upper bounds of everything not yet looked at cannot
beat the current k-th score, and the bounds are exact maxima taken from the
impact frontier. Second, the floating-point detail: bounds are compared
with a tiny slack (1e-9 relative), and final scores are recomputed in query
order, so the scores are bit-for-bit those of exhaustive scoring. Third,
the evidence: the differential harness and the real-data runs compare
MaxScore with exhaustive scoring on every query and demand identical lists;
and a planted bug that lowers the bounds by 20% is caught immediately. I
would not claim it is proven, only that it is argued and heavily tested.

**3. Why immutable segments instead of updating the index in place?**

Updating in place means inserting into the middle of compressed, sorted
lists, which is slow and leaves a broken index if the process dies
half-way. With immutable segments a write only ever creates new files, and
one atomic rename of the manifest makes them visible. Readers need no
locks. The price is that deletes are only marks until a merge, searches
have to look in several segments, and merging rewrites data several times
(write amplification). This is the design of Lucene, and the same trade as
an LSM tree.

**4. What is BM25 doing, in words?**

Three ideas multiplied together. Rare words matter more: the idf part is
large when few documents contain the word. Repetition has diminishing
returns: the second occurrence adds less than the first and the score
approaches a ceiling, controlled by k1. Long documents are not favoured:
the term count is judged relative to the document's length compared with
the average, controlled by b. A document's score is the sum over the query
words it contains.

**5. Where does this fall short of Lucene, and what would you do next?**

Speed first: it is pure Python, so it is far slower than Lucene per
posting (I did not measure Lucene, so I will not quote a ratio). The
compression is variable-byte; Lucene packs blocks with bit-packing. The score bounds are per term per
segment; Lucene keeps them per block, which prunes much more (Block-Max
WAND / MaxScore). There is one writer and no background merging, no
near-real-time reader, no concurrency inside a query. Commits are atomic
but I have not crash-tested them the way a storage engine should be. The
tokenizer does not segment Chinese or Japanese. Next steps in order of
value: block-level bounds, a compact binary term dictionary (an FST), and a
crash-injection test for commit and merge.
