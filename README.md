# findex

**A full-text search engine written from scratch, the core of Lucene and
Elasticsearch in about 5,300 lines of Python with no dependencies, whose
ranking matches the published BM25 baselines on two public test collections
and whose fast top-k path is checked to return exactly what brute force
returns.**

[![CI](https://github.com/IamSaketKukatkar/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/IamSaketKukatkar/findex/actions/workflows/ci.yml)

findex builds an inverted index with positions, compresses the postings with
variable-byte coding and skip pointers, stores them in immutable on-disk
segments that it merges, ranks with BM25, and answers boolean, phrase,
prefix and fielded queries. It finds the top k with MaxScore, an
early-termination method, and also offers typo-tolerant suggestions and
highlighted snippets. Standard library only.

## Why this exists

"Search" looks like a solved problem until you have to explain why a query
takes 2 ms instead of 2 seconds, or why document A ranks above document B.
The real engines (Lucene, and Elasticsearch and Solr on top of it) are
hundreds of thousands of lines, so the ideas are hard to see. This project
rebuilds the ideas at a size that can be read in an afternoon:

- how text becomes terms (tokenizer, normalization, stop words, stemming);
- how an inverted index is laid out on disk so it is small and can be
  skipped through;
- why the index is a set of immutable segments that get merged;
- how BM25 turns "which documents contain these words" into a ranking;
- how the top 10 can be found without scoring every matching document.

A search engine has a nasty property: when it is wrong it still returns
results, just not the right ones, and nobody notices. So half the project
is about proof. Every kind of query is compared against a slow engine that
is too simple to be wrong, on thousands of random indexes; eight deliberate
bugs are planted to show the comparison catches them; and search quality is
measured on public test collections with human relevance judgements, next
to the numbers other people published for the same data.

## Headline results

All numbers are from runs on 2026-12-25 on an Apple M5 laptop (10 cores,
16 GB RAM, macOS 26.6, CPython 3.12.16), plugged in, Low Power Mode off.
**The laptop was busy with other CPU-heavy jobs during every run** (the load
figures are given with each timing below), so the timings are noisy and
pessimistic. Counts, quality scores and "0 mismatches" do not depend on
load. Raw output is in [`docs/results/`](docs/results/);
`scripts/reproduce.sh` regenerates all of it.

| What | Result |
|---|---|
| Search quality, BEIR SciFact (5,183 documents, 300 judged queries) | **nDCG@10 0.6759**, Recall@100 0.9287. Anserini (Lucene) BM25 with the same settings: 0.6789 and 0.9253 |
| Search quality, BEIR NFCorpus (3,633 documents, 323 judged queries) | **nDCG@10 0.3206**, Recall@100 0.2459. Anserini BM25: 0.3218 and 0.2457 |
| MaxScore against exhaustive scoring on real data | 23,514 query runs over three corpora at k = 10, 100 and 1000 (16,038 on Wikipedia, 7,476 on the BEIR collections): **identical documents and bit-identical scores every time, 0 mismatches**, while scoring about a fifth of the postings on Wikipedia at k = 10 (19% to 21% for the three query sets) |
| Differential test against a brute-force reference | 2,000 random indexes (591,884 documents), 320,600 random queries of every type, 1,193,752 comparisons: **0 mismatches** |
| Planted bugs | 8 of 8 caught by the same harness ([table](#planted-bugs)) |
| Porter stemmer | all **23,531** words of Porter's own test vocabulary give his expected stem |
| Simple English Wikipedia (286,868 articles, 338 MB of text) | indexed in 275 s (1,044 articles/s); index 259 MB, of which the inverted index is 128 MB and the compressed stored articles 126 MB |
| Query latency on that index, top 10, one thread | 1,000 article-title queries: p50 **1.4 ms**, p99 14 ms. 1,109 sentence-long SciFact claims: p50 **7.2 ms**, p99 34 ms with MaxScore against 16.8 ms and 89 ms scoring everything. At k = 1000 MaxScore is slower than scoring everything ([details](#speed-and-size)) |

## Quick start

```bash
pip install -e .            # Python 3.11+, no dependencies

findex index ./idx ./my-notes              # a folder of text files
findex index ./idx articles.jsonl          # or one JSON object per line
findex search ./idx 'apple pie'
findex search ./idx '"apple pie" AND title:recipe -rhubarb'
findex search ./idx 'app*' -k 5 --json
findex suggest ./idx aple
findex delete ./idx some-document-id
findex merge ./idx                         # one segment, deleted documents dropped
findex stats ./idx
findex verify ./idx                        # re-check every checksum

findex eval ./scifact --check              # nDCG@10 and recall on a BEIR dataset
findex bench ./idx queries.txt             # latency: MaxScore vs exhaustive
findex difftest --seeds 500 --workers 4    # engine vs brute-force reference
```

As a library:

```python
from findex.index import IndexReader, IndexWriter
from findex.search import Searcher

with IndexWriter("./idx") as writer:
    writer.add("doc-1", {"title": "Apple pie", "text": "Peel the apples ..."})
    writer.add("doc-1", {"title": "Apple pie", "text": "A better recipe"})  # replaces
    writer.delete("doc-7")

with IndexReader("./idx") as reader:
    searcher = Searcher(reader, field_boosts={"title": 2.0})
    for hit in searcher.search('apple AND "better recipe"', k=10).hits:
        print(hit.id, hit.score)
```

### Query syntax

| Query | Meaning |
|---|---|
| `apple pie` | either word; documents with both rank higher |
| `apple AND pie`, `apple OR pie` | boolean operators (upper case) |
| `apple NOT pie`, `apple -pie` | apple, without pie |
| `"apple pie"` | the exact phrase |
| `"state of the art"` | stop words inside a phrase keep their place |
| `app*` | any word starting with "app" |
| `title:apple`, `title:(apple pie)` | only in one field |
| `apple^3 pie` | "apple" counts three times as much |
| `(a OR b) AND c` | brackets; NOT binds tightest, then AND, then OR |

`--plain` treats the whole query as plain words, `--and` makes words next to
each other all required, `--boost title=2` weights a field.

## A real example run

Real data: the complete Simple English Wikipedia dump of 2026-12-02
(`simplewiki-latest-pages-articles.xml.bz2`, 362 MB, downloaded from
dumps.wikimedia.org on 2026-12-25), converted to 286,868 plain-text articles
by `scripts/wiki_to_jsonl.py`. Output pasted as printed; only folder names
shortened and long result lists cut. Document ids are Wikipedia page ids.

```
$ findex index wiki-index simplewiki.jsonl
indexed 286,868 documents in 274.90 s (1,044 docs/s); the index now holds 286,868 documents in 13 segment(s), 280,315,532 bytes

$ findex merge wiki-index
merged 13 segment(s) into 1

$ findex stats wiki-index
index: wiki-index
documents: 286,868 live, 0 deleted and waiting for a merge
size: 258,953,903 bytes in 1 segment(s)
analyzer: stemming on, stop words removed

field              documents        tokens  avg length
text                 286,868    37,880,429      132.05
title                286,844       667,392        2.33

segment           docs  deleted      terms         bytes
seg_000014     286,868        0  1,931,499   258,953,903

bytes by part: stored 126,124,801, doc 55,689,357, pos 51,674,999, dict 19,228,506, ids 2,900,054, lens 2,294,944, dictidx 992,579, storedidx 48,111

$ findex search wiki-index "who invented the telephone" -k 3 --width 110
 1. 24.4713   6222
      text: ... Using a **telephone**, two people **who** are in different places can talk to each other. Early **telephones** needed to ...
      title: **Telephone**
 2. 23.0354   7714
      text: ... **inventions** are patented. Ideas are also called **inventions**. Writers can **invent** characters, and then **invent** a ...
      title: **Invention**
 3. 21.0572   12541
      text: A **telephone** book or phone book or **telephone** directory is a book that has lists of **telephone** numbers of people ...
      title: **Telephone** book
(top 3, 3.2 ms, mode maxscore)

$ findex search wiki-index '"speed of light" AND einstein' -k 2 --width 110
 1. 33.0011   4322
      text: ... the **speed** of **light** as . Tom, a passenger on the train, measures the **speed** of the **light** beam. What **speed** does ...
      title: **Speed** of **light**
 2. 28.8048   288996
      text: ... the gravitational constant, π is pi, c is the **speed** of **light**, and Tμv is called the stress-energy tensor. A ...
      title: **Einstein** field equations
(42 matching documents, 6.6 ms, mode tree)

$ findex search wiki-index "mitocondria energy" -k 1 --width 110
 1. 20.0393   4115
      text: ... **energy** Sound **energy** Renewable **energy** Solar **energy** Nuclear **energy** Elastic **energy** Gravitational potential **energy** ...
      title: **Energy**
did you mean: mitochondria energy
(top 1, 0.7 ms, mode maxscore)

$ findex suggest wiki-index enviroment -n 3
environment	1 edit(s)	in 2,290 documents
envioroment	1 edit(s)	in 1 documents
environments	2 edit(s)	in 466 documents

$ findex search wiki-index "東京 OR हिन्दी" -k 2 --width 80
 1. 17.9686   1189225
      text: ... Tokyo. 屋嘉宗克 琉球文学 琉歌の民俗学的研究 1995 近代文芸社 **東京** Nihon Shodō Bijutukan, Ryuka, the ...
      title: Onna Nabe
 2. 15.7496   236864
      text: ... (Keyhole-shaped kofun), 上田宏範, 学生社, **東京**, 1969. 前方後円墳と古代日朝関係 (Keyhole-shaped ...
      title: Kofun
(top 2, 1.0 ms, mode maxscore)

$ findex verify wiki-index
checked 8 sections in 1 segment(s), 258,953,903 bytes
OK: every checksum matches
```

How to read it: "who invented the telephone" has no operators, so it ran in
MaxScore mode. "who" is not in the stop list, "invented" was stemmed to
"invent" and matched "inventions". The phrase query needed positions and an
AND, so it ran in tree mode and reports the exact number of matches. The
second "environment" suggestion is a typo that someone made in a real
article: suggestions come from the corpus, so they inherit its mistakes,
which is why the more common word is ranked first.

The index build ran while the 1-minute load average was 10.2 and the merge
at 17.7 (other jobs on the machine), peak memory 244 MB and 412 MB.

## Search quality on public test collections

A test collection has documents, queries, and human judgements of which
documents are relevant to which query. Two collections from the BEIR
benchmark were downloaded on 2026-12-25 from the BEIR authors' server
(`public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/`): **SciFact**
(scientific claims against paper abstracts) and **NFCorpus** (nutrition
questions against medical abstracts). `findex eval` runs every judged test
query as plain words and computes the metrics the way `trec_eval` defines
them.

Two published baselines for exactly these collections:

- **Anserini** (the Lucene toolkit most IR papers use for BM25) publishes
  regression numbers for BEIR in two layouts: "flat" (title and text glued
  into one field) and "multifield" (two fields). Its default BM25 settings
  are k1 = 0.9, b = 0.4.
- The **BEIR paper** (Thakur et al., 2021), Table 2, reports BM25 nDCG@10
  from Anserini with title and text as separate fields.

| Collection | Layout | System | nDCG@10 | Recall@100 | Recall@1000 |
|---|---|---|---|---|---|
| SciFact | flat | **findex** k1=0.9 b=0.4 | **0.6759** | 0.9287 | 0.9767 |
| SciFact | flat | Anserini BM25 (published) | 0.6789 | 0.9253 | 0.9767 |
| SciFact | two fields | **findex** k1=0.9 b=0.4 | **0.6637** | 0.9076 | 0.9800 |
| SciFact | two fields | Anserini BM25 (published) | 0.6647 | 0.9076 | 0.9800 |
| SciFact | two fields | BEIR paper, Table 2 | 0.665 | | |
| NFCorpus | flat | **findex** k1=0.9 b=0.4 | **0.3206** | 0.2459 | 0.3717 |
| NFCorpus | flat | Anserini BM25 (published) | 0.3218 | 0.2457 | 0.3704 |
| NFCorpus | two fields | **findex** k1=0.9 b=0.4 | **0.3247** | 0.2493 | 0.3727 |
| NFCorpus | two fields | Anserini BM25 (published) | 0.3254 | 0.2500 | 0.3718 |
| NFCorpus | two fields | BEIR paper, Table 2 | 0.325 | | |

With findex's own defaults (k1 = 1.2, b = 0.75, the textbook values) the
flat numbers are nDCG@10 0.6827 on SciFact and 0.3223 on NFCorpus.

Reading this honestly:

- findex is within 0.003 nDCG@10 of Anserini on every row, a little below
  on nDCG@10 and level or a little above on recall. It does not beat
  Lucene and was not expected to: it is the same model.
- The small differences have known causes. Lucene stores document lengths
  rounded into one byte, findex stores them exactly. Lucene's standard
  tokenizer follows the Unicode word-break rules, which (as far as I know)
  keep "3.5" and "don't" together where findex splits at every character
  that is not a letter, digit or mark. Ties are broken differently. I did
  not track down which cause accounts for how much.
- These are BM25 numbers. Neural rerankers and dense retrievers score far
  higher on these collections; that is a different kind of system.
- Each `eval` run also compared MaxScore with exhaustive scoring for every
  query at k = 10, 100 and 1000: 7,476 comparisons over the eight runs in
  [`docs/results/eval.txt`](docs/results/eval.txt), 0 mismatches.

## Speed and size

Corpus: the 286,868 Simple English Wikipedia articles above (338,487,493
bytes of JSON Lines, 38.5 million indexed tokens).

**Size.** The merged index is 258,953,903 bytes: 77% of the input. Almost
half of that (126 MB) is the compressed original text kept for snippets.
The search structures are 128 MB: document lists and counts 55.7 MB (2.5
bytes per posting for 22.2 million postings, skip tables included),
positions 51.7 MB (1.3 bytes per token), and 20.2 MB for a dictionary of
1.93 million entries (816,086 text terms, 145,949 title terms, 682,596
unstemmed words for suggestions and one entry per document id).

**Indexing.** 275 s for the build (1,044 articles/s, about 140,000 tokens/s)
and 38 s to merge 13 segments into one.

**Query latency.** `findex bench` runs every query through MaxScore and
through exhaustive scoring, checks the answers are identical, and times
both (median of 3 runs per query after a warm-up pass, one thread, time
includes parsing and fetching ids). Three real query sets against the
merged Wikipedia index, two fields searched, top 10:

| Query set | k | Mode | p50 ms | p90 ms | p99 ms | mean ms | postings scored |
|---|---|---|---|---|---|---|---|
| 1,000 random article titles (avg 2 to 3 words) | 10 | MaxScore | 1.41 | 5.60 | 14.35 | 2.24 | 2,516,213 |
| | 10 | exhaustive | 1.28 | 15.49 | 49.88 | 5.25 | 11,733,873 |
| 1,109 SciFact claims (full sentences) | 10 | MaxScore | 7.22 | 17.65 | 33.87 | 9.09 | 12,074,712 |
| | 10 | exhaustive | 16.81 | 51.81 | 89.27 | 23.03 | 64,887,205 |
| 3,237 NFCorpus queries (mostly short) | 10 | MaxScore | 1.16 | 5.78 | 13.10 | 2.19 | 9,563,977 |
| | 10 | exhaustive | 1.89 | 21.25 | 55.67 | 6.81 | 51,584,997 |
| SciFact claims | 100 | MaxScore | 10.93 | 24.91 | 45.09 | 13.22 | 21,206,970 |
| | 100 | exhaustive | 15.87 | 48.51 | 79.94 | 21.00 | 64,887,205 |
| SciFact claims | 1000 | MaxScore | 21.66 | 46.39 | 73.38 | 25.22 | 36,768,355 |
| | 1000 | exhaustive | 15.57 | 42.72 | 68.97 | 19.86 | 64,887,205 |

Queries where the two modes disagreed, in all nine runs: 0. The k = 10 rows
are the median of 3 timings per query; the k = 100 and k = 1000 rows are
single timings. All nine tables are in
[`docs/results/wiki-bench.txt`](docs/results/wiki-bench.txt).

What this says:

- **At k = 10 MaxScore pays off.** It reads about a fifth of the postings.
  For sentence-long queries it is 2.3 times faster at the median and 2.6
  times at p99. For short queries the median is about the same (there is
  little to skip) but the slow tail is cut by 3 to 4 times.
- **At k = 100 it is mixed.** Long queries are still faster; for the two
  short query sets the median is slower (2.5 ms against 1.6 ms on titles)
  and only the tail and the mean are better.
- **At k = 1000 MaxScore loses.** It still reads fewer postings (57% on the
  SciFact claims) but is slower on the mean for all three sets, for example
  25.2 ms against 19.9 ms. The 1000th-best score is a weak bar, so little
  is skipped, and the per-document bookkeeping and the recomputation of
  each surviving score cost more than a plain pass over the lists. A
  production engine would choose the method by k; findex does not, it
  always uses MaxScore for plain word queries.
- "Postings scored" is the honest measure of the algorithm; the
  milliseconds are that plus Python overhead.

Conditions: 2026-12-25 06:41 to 06:52 IST, charging, Low Power Mode off.
The 1-minute load average fell from 11.1 to 4.6 during the runs (the
15-minute figure was still 33 at the start), because other jobs were
running on the laptop. An earlier run of the first two tables at a load of
7 to 23 gave p50 1.55 ms and 14.67 ms for MaxScore, so on the long queries
the timings moved by a factor of two with load. Treat every millisecond
figure here as "this order of magnitude", not as a precise measurement.

Suggestions are the slow part: `findex suggest` scans the whole dictionary
of unstemmed words and took about 1.1 s on this index.

## How it works

1. **Analyze.** Text is cut into tokens (runs of Unicode letters, digits
   and combining marks), normalized (NFKC, case-folded), stop words are
   dropped but keep their position, and ASCII words are stemmed with the
   Porter algorithm. "The Runners' running" becomes `runner`(1), `run`(2).
2. **Buffer.** The writer keeps, for every (field, term), three growing
   arrays: document numbers, counts, and already-encoded positions.
3. **Write a segment.** On commit the terms are sorted and written to one
   file. Each term's postings are cut into blocks of 128 documents; a block
   stores the gaps between document numbers and then the counts, both as
   variable-byte integers. Lists longer than a block get a skip table: the
   last document number and byte size of every block. Positions go to a
   separate section. The term dictionary is sorted and front-coded in
   blocks of 32 with a small in-memory index, so a lookup is one binary
   search plus one block.
4. **Commit.** The segment is written under a temporary name, synced and
   renamed; then a new `manifest.json` listing all live segments replaces
   the old one in a single rename. Readers see the old index or the new
   one, never a mixture.
5. **Delete and update.** Segments are never edited. The document's id is
   looked up in a hidden `_id` field and its number is recorded in a small
   side file. Adding an existing id deletes the old document first.
6. **Merge.** When eight neighbouring segments are of similar size they are
   merged: a k-way merge of the sorted dictionaries, concatenating each
   term's postings with renumbered documents and leaving deleted ones out.
7. **Parse the query** into a tree of term, phrase, prefix, AND, OR, NOT.
8. **Score with BM25.** For each term: `idf * (k1+1) * tf / (tf + k1 * (1 -
   b + b * length / average length))`. Statistics are summed over all
   segments, so results do not depend on how the index happens to be split.
9. **Find the top k.** General queries walk a tree of cursors that leapfrog
   each other with `advance()`. Plain word lists use MaxScore: every term
   has an upper bound on its contribution, and once the k-th best score is
   known, the terms that together cannot reach it are no longer read, only
   probed through their skip tables for documents the other terms found.
10. **Return** ids and scores, with snippets cut around the matches and a
    "did you mean" line if a query word is not in the index.

[`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) goes through every file and
function.

## How it is verified

### Differential testing

`findex/reference.py` is a second search engine of about 130 lines. It
keeps each document as a list of words and answers a query by checking
every document against the textbook definition. It shares the analyzer and
the query node classes with the real engine and nothing else.

`findex difftest` builds a random index through a random history (add,
replace, delete, commit, merge some segments, merge all), and at
checkpoints asks both engines random queries of every type. For each query
it checks:

- same matching documents, same order, same scores as the reference (to 9
  significant digits; the reference adds its numbers in textbook order);
- for plain word lists: MaxScore, exhaustive and tree mode agree bit for
  bit;
- the top k equals the start of the complete ranking (tie-breaking);
- the match count, the stored documents and every file checksum.

The corpora are synthetic on purpose: tiny vocabularies force equal scores,
long postings lists, repeated words and stop-word gaps far more often than
real text. Result of the run in
[`docs/results/difftest.txt`](docs/results/difftest.txt):

```
$ findex difftest --seeds 2000 --workers 4
2,000 seeds, 591,884 documents indexed, 13,943 index operations, 320,600 queries, 1,193,752 comparisons in 289.1 s
OK: 0 mismatches
```

One thing this run taught me: the first 2,000-seed run reported 8 failing
seeds. All 8 were a bug in the harness itself (its model lost track of
segments when the merge policy did two merges in a row), not in the engine.
A checker is code too and needs the same suspicion.

### Planted bugs

A harness that always prints "OK" proves nothing. `findex/faults.py` holds
eight realistic mistakes that can be switched on by name. Each was run for
100 seeds (`findex difftest --seeds 100 --bug NAME`); the harness must fail.

| Planted bug | What it breaks | Seeds that caught it (of 100) |
|---|---|---|
| `varint_boundary` | codec: the value 128 (and 16,384, ...) loses a byte | 36 |
| `skip_off_by_one` | the skip table lands one block too far when the target is a block's last document | 10 |
| `maxscore_prune` | MaxScore's upper bounds are 20% too low, so real results are pruned | 79 |
| `tie_break` | a later document with an equal score pushes out an earlier one | 100 |
| `phrase_gap` | a phrase ignores the gap left by a removed stop word | 85 |
| `merge_remap` | a merge does not renumber documents after dropping deleted ones | 52 |
| `local_avgdl` | BM25 takes the average length from one segment instead of the whole index | 69 |
| `prefix_first_block` | a prefix query reads only the first dictionary block of its range | 87 |

The skip-table bug is the hardest to see because it only bites when a query
jumps to exactly the last document of a block of a long list; it still
fails 10 seeds in 100, and a dedicated unit test catches it directly. Raw
output: [`docs/results/planted-bugs.txt`](docs/results/planted-bugs.txt).

### Other tests

`pytest` runs 291 tests: property tests for the codec (round trips of
random lists, the one-byte shortcut against the general path, truncated and
overlong input), `advance()` against a linear scan, the impact bound against
the true maximum, suggestions against brute-force edit distance over every
word, the stemmer against a sample of Porter's vocabulary and the examples
in his paper, corrupted and truncated files, Unicode, CRLF, empty and huge
input, and every CLI error path.

## Design decisions and trade-offs

- **Immutable segments, not an updatable file.** Writes only create files;
  one rename commits. Readers need no locks. The price: deletes are marks
  until a merge, a search visits every segment, and merging rewrites data.
- **Variable-byte coding, not bit-packing.** Lucene packs blocks of gaps
  into fixed bit widths. In Python the fastest
  decoder is the one that hands the work to C, and a block whose values
  all fit in one byte decodes with `list(bytes)`. Bit-packing would be
  smaller and, here, slower.
- **Counts and positions apart from document numbers.** An AND or a skip
  never decodes counts; ranking never decodes positions.
- **Upper bounds stored as a short list, not one number.** MaxScore needs
  each term's best possible score. That depends on k1, b and the average
  length, which change at query time and as segments are added. The index
  stores, per term, the few (count, length) pairs that no other posting
  beats on both. The exact maximum for any settings is then a handful of
  multiplications.
- **MaxScore for every k.** As the table above shows, this is the wrong
  choice at k = 1000. I left it, and documented it, rather than tune a
  switch-over point on one noisy laptop.
- **MaxScore, not WAND.** MaxScore does its bookkeeping per window rather
  than per document, which suits an interpreter. The windowed form follows
  Lucene's current `MaxScoreBulkScorer`.
- **Exactness over speed in the fast path.** A document that reaches the
  heap has its score recomputed in query order, so MaxScore and exhaustive
  scoring agree to the last bit and can be compared with `==`.
- **Statistics include deleted documents until a merge**, as in Lucene.
  Keeping exact counts would mean touching every term of a deleted
  document.
- **Prefix queries score a constant.** Every match gets the boost as its
  score, like Lucene's constant-score rewrite.
- **No dependencies.** `zlib`, `mmap`, `heapq`, `bisect`, `array` and
  `unicodedata` from the standard library are enough.

## Where it falls short of Lucene

- **Speed.** Pure Python. A few milliseconds per query on 287,000 short
  articles is usable, but Lucene is compiled, heavily tuned code and is far
  faster at both indexing and search. I did not run Lucene, so I give no
  ratio.
- **Pruning.** Bounds are per term per segment. Lucene keeps them per block
  of postings (block-max indexes), which lets it skip far more. On long
  lists with one early high-scoring document, findex's bound stays loose.
- **Compression.** Variable-byte only. No bit-packing, no delta-of-delta,
  no dictionary compression beyond front coding (Lucene uses an FST).
- **Concurrency.** One writer, merges run inside `commit`, a query runs on
  one thread, and a reader is a fixed snapshot (reopen to see new data).
- **Crash safety is by design, not by test.** Commits use
  write-temp/fsync/rename, but there is no fault-injection test that kills
  the process mid-commit, and directories are not fsynced.
- **Language support.** English stemming and stop words only. Chinese and
  Japanese text is not segmented (a run of characters is one token), no
  accent folding, no synonyms.
- **Features left out.** No wildcard except a trailing `*`, no fuzzy or
  proximity ("slop") queries, no range queries, no sorting by a field, no
  facets, no per-field analyzers, no scoring explanation.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success (`search`: at least one result) |
| 1 | `search`/`suggest`/`delete` found nothing; `verify` found corruption; `difftest`, `bench` or `eval --check` found a mismatch; the index is damaged |
| 2 | wrong usage, a query that cannot be parsed, or input that cannot be read |
| 130 | interrupted with Ctrl-C |

Errors are one plain line on standard error, never a traceback.

## Limitations

- The whole term buffer lives in memory until a commit (default: a segment
  every 3 million tokens, about 250 MB peak on the Wikipedia run).
- A merge holds one term's complete postings in memory at a time and the
  whole document-list section before writing it.
- Every `add` checks every segment for an existing document with that id
  (there is no Bloom filter on ids), which slows bulk loads as segments
  pile up.
- Suggestion counts are summed at merges and are not reduced when
  documents are deleted.
- A stale `write.lock` left by a killed process must be removed by hand.
- Document ids, field names and text must be valid Unicode; field names
  are ASCII identifiers. One segment holds at most 2^31 - 2 documents.
- The Wikipedia converter in `scripts/` cleans wiki markup with regular
  expressions and leaves some debris in the text.
- Benchmarks were taken on a busy laptop and are single runs, not averages
  over days.

## Sources

Read while building this (all opened on 2026-12-25 unless noted):

- M.F. Porter, "An algorithm for suffix stripping" (1980), the text at
  <https://tartarus.org/martin/PorterStemmer/def.txt>, and the notes on
  differences between the paper and his reference code, with the test
  vocabulary, at <https://tartarus.org/martin/PorterStemmer/>.
- Lucene's BM25 (the idf form and the tf normalization used here):
  <https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java>
- Lucene's English stop words:
  <https://github.com/apache/lucene/blob/main/lucene/analysis/common/src/java/org/apache/lucene/analysis/en/EnglishAnalyzer.java>
- Lucene's windowed MaxScore, whose structure the fast path follows:
  <https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/MaxScoreBulkScorer.java>
- Anserini's published BEIR numbers, quoted in the quality table:
  <https://github.com/castorini/anserini/blob/master/docs/reproduce/from-document-collection/beir-v1.0.0-scifact.flat.md>,
  `...scifact.multifield.md`, `...nfcorpus.flat.md` and
  `...nfcorpus.multifield.md` in the same folder; and its default
  k1 = 0.9, b = 0.4 in
  <https://github.com/castorini/anserini/blob/master/src/main/java/io/anserini/search/SearchCollection.java>.
- N. Thakur et al., "BEIR: A Heterogenous Benchmark for Zero-shot
  Evaluation of Information Retrieval Models" (2021),
  <https://arxiv.org/abs/2104.08663>. Table 2 was read in the HTML copy at
  <https://ar5iv.labs.arxiv.org/html/2104.08663>.

Not read, and so not relied on: H. Turtle and J. Flood, "Query evaluation:
strategies and optimizations" (1995), the paper that introduced MaxScore
(<https://doi.org/10.1016/0306-4573(95)00020-H>, behind a paywall); and
S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25
and Beyond" (2009), whose PDF downloaded but could not be converted to text
on this machine. The MaxScore here is built from the idea as Lucene's
source comments describe it, and the BM25 formula is taken from Lucene's
code.

## Project layout

```
findex/
  analysis.py    tokenizer, normalization, stop words
  stemmer.py     Porter stemmer
  codec.py       variable-byte integers
  segment.py     the segment file: dictionary, postings, skip tables, stored docs
  index.py       IndexWriter (commit, delete, merge), IndexReader
  query.py       query language parser
  search.py      BM25, scorers, exhaustive and MaxScore top-k
  suggest.py     edit-distance suggestions
  highlight.py   snippets
  reference.py   brute-force engine used by the tests
  difftest.py    differential test harness
  faults.py      planted bugs
  evaluate.py    nDCG, recall, BEIR loader
  bench.py       latency benchmark
  cli.py         command line
scripts/         Wikipedia converter, stemmer check, reproduce.sh
tests/           291 tests
docs/            WALKTHROUGH.md, results/ (raw output of the runs above)
```

## Running the tests

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/pytest -q
.venv/bin/findex difftest --seeds 300 --workers 2
.venv/bin/pip-audit && .venv/bin/bandit -r findex -ll
```

## License

MIT. See [LICENSE](LICENSE).
