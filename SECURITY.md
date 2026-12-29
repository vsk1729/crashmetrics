# Security policy

## Supported versions

Fixes go into the latest release on PyPI; please update before
reporting (`pip install -U crashmetrics`).

| Version | Supported |
| --- | --- |
| Latest minor release | Yes |
| Older releases | No |

## Reporting a problem

Please **do not open a public issue** for a security problem. Report it
privately through GitHub:
[Security → Report a vulnerability](https://github.com/vsk1729/crashmetrics/security/advisories/new).

Include the version, what you found, and a minimal way to show it. You
can expect a first answer within a week; once a fix is released, the
advisory is published with credit to you if you wish.

## What counts

crashmetrics reads files people receive from others: LS-DYNA keyword
decks, binout and ASCII output, ISO-MME data, CSV and Excel files.
Problems such as a crafted file that makes a reader run code, write
outside its output folder, or use unbounded memory or time are security
problems. The package never runs code from the files it reads (keyword
parameter expressions are evaluated without `eval`).

**The HTML report** (`crashmetrics-report`) is a page with titles from your
files that you may send to others. A title that runs code in the page, or
anything in the page that opens a connection, is a security problem.

**The MCP server** (`crashmetrics-mcp`) answers an AI app, and the app
sends the answers to the server of its AI company. That is its purpose and
is labelled everywhere: DATA GOES TO AI SERVER. These are security
problems: a tool that reads a file outside the folders given with
`--share-with-ai` (also through a link or an `*INCLUDE`), writes, changes or
deletes a file (except the log the user asks for), looks up a network path
named in a deck, or sends something without the label.

A wrong engineering result is not a security problem; please report it
as a bug or a protocol correction. And remember that crashmetrics is an
engineering aid: results must be checked before they are used for design
or certification decisions (see the disclaimer).
