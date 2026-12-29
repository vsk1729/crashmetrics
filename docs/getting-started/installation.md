# Installation

## Requirements

- Python 3.10 or later
- NumPy 1.24 or later (installed automatically)

crashmetrics has no other required dependencies. It runs on Windows,
Linux and macOS.

## Install from PyPI

```bash
python -m pip install crashmetrics
```

Check the installed version:

```bash
python -c "import crashmetrics; print(crashmetrics.__version__)"
```

Upgrade to the newest release:

```bash
python -m pip install --upgrade crashmetrics
```

## Install in a virtual environment (recommended)

Keeping each project in its own environment avoids version clashes with
other tools.

=== "Windows"

    ```bat
    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install crashmetrics
    ```

=== "Linux / macOS"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install crashmetrics
    ```

## Behind a company proxy

If `pip` cannot reach PyPI, pass your proxy, or ask IT for the internal
package mirror:

```bash
python -m pip install --proxy http://user:password@proxy.company.com:8080 crashmetrics
python -m pip install --index-url https://your-mirror/simple crashmetrics
```

## See it work

One command writes made-up crash runs and their [HTML
report](../guides/html-report.md), and shows it in your browser:

```bash
crashmetrics-report --demo crash-demo --open
```

If your computer does not find the command, write
`python -m crashmetrics.report` instead of `crashmetrics-report`.

## With the MCP server for AI assistants

!!! danger "DATA LABEL: DATA GOES TO AI SERVER"
    The answers of the MCP server go to your AI app and from there to the
    server of its AI company. Install it only if you want that; crashmetrics
    without it sends nothing. [What is sent](../guides/mcp-server.md#7-your-data-what-is-sent-and-how-to-see-it)

```bash
python -m pip install "crashmetrics[mcp]"
crashmetrics-mcp --demo crash-demo
```

The extra adds the official `mcp` package. Next steps: [Ask an AI about
your runs](../guides/mcp-server.md).

## Latest development version

To try changes that are merged but not yet released:

```bash
python -m pip install "git+https://github.com/vsk1729/crashmetrics.git"
```

## Optional tools for the guides

The guides use only NumPy. For tables and plots, these are handy:

```bash
python -m pip install pandas matplotlib openpyxl
```

## Run the examples

The repository has thirty-nine runnable examples, with synthetic data except
the five LS-DYNA examples (9, 18, 35, 36 and 38), which read real output
files, binout, d3plot and keyword decks:

```bash
git clone https://github.com/vsk1729/crashmetrics.git
cd crashmetrics
python examples/01_signals_hic.py
```

Next: [your first calculation](first-calculation.md).
