"""Entry point for `python -m wave64_audit`."""

import sys

from wave64_audit.cli import main

if __name__ == "__main__":
    sys.exit(main())
