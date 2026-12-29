"""``python -m crashmetrics.report``: the same as ``crashmetrics-report``."""

import sys

from crashmetrics.report.command import main

if __name__ == "__main__":
    sys.exit(main())
