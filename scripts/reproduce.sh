#!/usr/bin/env bash
# Re-run every measurement quoted in the README and save the output in docs/results/.
#
#   scripts/reproduce.sh /path/to/scratch-folder
#
# Downloads about 370 MB (Simple English Wikipedia dump, BEIR SciFact and
# NFCorpus, Porter's vocabulary) into the scratch folder and takes roughly
# 20 minutes on a 2025 laptop. Needs curl, unzip and an installed findex
# (pip install -e .).
set -euo pipefail

DATA="${1:?usage: scripts/reproduce.sh SCRATCH_FOLDER}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HERE/docs/results"
UA="findex/0.1.0"
mkdir -p "$DATA" "$OUT"

fetch() { [ -s "$2" ] || curl -fsSL --max-time 3000 -A "$UA" -o "$2" "$1"; }

fetch https://tartarus.org/martin/PorterStemmer/voc.txt "$DATA/voc.txt"
fetch https://tartarus.org/martin/PorterStemmer/output.txt "$DATA/output.txt"
for name in scifact nfcorpus; do
  fetch "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$name.zip" "$DATA/$name.zip"
  [ -d "$DATA/$name" ] || unzip -q "$DATA/$name.zip" -d "$DATA"
done
fetch https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2 "$DATA/simplewiki.xml.bz2"

python "$HERE/scripts/check_stemmer.py" "$DATA/voc.txt" "$DATA/output.txt" | tee "$OUT/stemmer.txt"

findex difftest --seeds 2000 --workers 4 | tee "$OUT/difftest.txt"
: > "$OUT/planted-bugs.txt"
for bug in varint_boundary skip_off_by_one maxscore_prune tie_break phrase_gap merge_remap local_avgdl prefix_first_block; do
  findex difftest --seeds 100 --workers 4 --bug "$bug" >> "$OUT/planted-bugs.txt" || true
done

: > "$OUT/eval.txt"
for name in scifact nfcorpus; do
  for layout in flat fields; do
    rm -rf "$DATA/$name/findex-$layout"
    findex eval "$DATA/$name" --layout "$layout" --k1 0.9 --b 0.4 --check >> "$OUT/eval.txt"
    findex eval "$DATA/$name" --layout "$layout" --check >> "$OUT/eval.txt"
    echo >> "$OUT/eval.txt"
  done
done

[ -s "$DATA/simplewiki.jsonl" ] || python "$HERE/scripts/wiki_to_jsonl.py" "$DATA/simplewiki.xml.bz2" "$DATA/simplewiki.jsonl"
python "$HERE/scripts/sample_titles.py" "$DATA/simplewiki.jsonl" 1000 > "$DATA/title-queries.txt"
rm -rf "$DATA/wiki-index"
{
  findex index "$DATA/wiki-index" "$DATA/simplewiki.jsonl"
  findex merge "$DATA/wiki-index"
  findex stats "$DATA/wiki-index"
  findex verify "$DATA/wiki-index"
} | tee "$OUT/wiki-index.txt"
{
  for k in 10 100 1000; do
    repeats=3
    [ "$k" = 10 ] || repeats=1
    for queries in "$DATA/title-queries.txt" "$DATA/scifact/queries.jsonl" "$DATA/nfcorpus/queries.jsonl"; do
      echo "## load: $(uptime | sed 's/.*load average[s]*: //') | bench $(basename "$(dirname "$queries")")/$(basename "$queries") -k $k --repeats $repeats"
      findex bench "$DATA/wiki-index" "$queries" -k "$k" --repeats "$repeats"
    done
  done
} | tee "$OUT/wiki-bench.txt"
