"""Pick random document titles from a JSON Lines file to use as benchmark queries.

    python scripts/sample_titles.py wiki.jsonl 1000 > title-queries.txt

Titles are real text that people search for by name ("known-item" queries).
The sample is seeded, so the same file always gives the same queries.
"""

from __future__ import annotations

import json
import random
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 3 or not argv[2].isdigit() or int(argv[2]) < 1:
        print("usage: sample_titles.py FILE.jsonl COUNT", file=sys.stderr)
        return 2
    count = int(argv[2])
    rng = random.Random(20261225)
    sample: list[str] = []
    try:
        with open(argv[1], encoding="utf-8") as handle:
            for seen, line in enumerate(handle):
                title = str(json.loads(line).get("title") or "").strip()
                # Reservoir sampling: every line ends up in the sample with equal chance.
                if len(sample) < count:
                    sample.append(title)
                else:
                    slot = rng.randrange(seen + 1)
                    if slot < count:
                        sample[slot] = title
    except (OSError, ValueError) as exc:
        print(f"sample_titles: cannot read {argv[1]}: {exc}", file=sys.stderr)
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    for title in sample:
        if title:
            print(title)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
