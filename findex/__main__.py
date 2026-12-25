"""Lets ``python -m findex`` behave like the ``findex`` command."""

import sys

from findex.cli import main

if __name__ == "__main__":
    sys.exit(main())
