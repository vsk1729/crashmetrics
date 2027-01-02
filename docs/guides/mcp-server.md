# Ask an AI about your runs (MCP server)

Module: `crashmetrics.mcp_server` (extra package `mcp`). Command:
`crashmetrics-mcp`.

--8<-- "includes/mcp-data-label.md"

![Your computer holds the shared folder, crashmetrics and the AI app. The answers cross to the AI server: names, IDs, numbers and curves](../assets/mcp-data-label.png)

An AI assistant can explain a crash result well, but it should not
calculate one: it would guess. This server gives it the calculations.
You ask in plain words, the assistant picks a tool, **crashmetrics
calculates**, and the assistant explains the numbers it got:

> *Can I submit `decks/tube.k` tonight?*
>
> *Compare loop 2 with loop 1. Which parts cause the change?*
>
> *HIC and 3 ms clip of the driver's head in loop 1?*

MCP (Model Context Protocol) is the open standard for this. Claude
Desktop, Claude Code, VS Code, Cursor and other AI apps support it.

## 1. What you need

- Your own computer with Python 3.10 or later (Windows, macOS or Linux).
- An AI app that supports MCP.
- No LS-DYNA licence, no paid server and no API key for crashmetrics.

## 2. Install

```bash
python -m pip install "crashmetrics[mcp]"
```

The part in brackets adds the official MCP package. Without it
crashmetrics needs only NumPy and has no server.

## 3. Try it with made-up data first

```bash
crashmetrics-mcp --demo crash-demo
```

This writes four runs, a deck and a dummy test into the new folder
`crash-demo`. Nothing in it is confidential, and it has faults for the
AI to find:

| Where | What is wrong |
| --- | --- |
| `decks/tube.k` | Part 2 uses a material that is not defined and is in no contact; `matsum` is not written |
| `runs/loop2` | The flange welds of the left front rail are too weak and unzip; the thicker toe board reduces the intrusion |
| `runs/loop3` | A poor model: added mass, hourglass energy, negative contact energy |
| `runs/failed1` | Stops at 42 ms: the left front rail becomes unstable |

## 4. Connect your AI app

Let the command print the settings, with the right paths for your
computer:

```bash
crashmetrics-mcp --share-with-ai crash-demo --print-config
```

`--share-with-ai` names a folder the AI may ask about. **Its results go
to the server of the AI company**, which is why the option has this name.
Give it several times for several folders. The server reads nothing
else.

=== "Claude Desktop"

    1. Open **Settings → Developer → Edit Config**. This opens the file
       `claude_desktop_config.json`.
    2. Paste the first block that `--print-config` printed. If the file
       already has `mcpServers`, add only the `"crashmetrics"` entry to it.
    3. Save, **quit Claude Desktop fully** (closing the window is not
       enough) and start it again.

    On Windows the block looks like this:

    ```json
    {
      "mcpServers": {
        "crashmetrics": {
          "command": "C:\\Users\\you\\AppData\\Local\\Programs\\Python\\Python313\\python.exe",
          "args": [
            "-m",
            "crashmetrics.mcp_server",
            "--share-with-ai",
            "C:\\crash-demo"
          ]
        }
      }
    }
    ```

=== "Claude Code"

    Run the last line that `--print-config` printed, once:

    ```bash
    claude mcp add crashmetrics -- /path/to/python -m crashmetrics.mcp_server --share-with-ai /path/to/crash-demo
    ```

    `claude mcp list` shows whether it is connected; `/mcp` shows the
    tools in a session.

=== "VS Code"

    Put the second block that `--print-config` printed into
    `.vscode/mcp.json` in your project, or run **MCP: Add Server** from the
    Command Palette and choose **Command (stdio)**. Then use the chat in
    agent mode.

=== "Cursor"

    Put the first block that `--print-config` printed into
    `.cursor/mcp.json` in your project.

=== "Other apps"

    Any app that starts MCP servers over stdio works. The command is

    ```bash
    python -m crashmetrics.mcp_server --share-with-ai FOLDER
    ```

    Use full paths for Python and for the folder: apps start servers from
    a folder of their own.

## 5. Ask

Start with *"Which runs and decks do I have in crashmetrics?"* The app
asks you before it uses a tool, unless you told it to always allow it.
The question shows the title of the tool, with the label.

| You ask | The AI uses |
| --- | --- |
| Can I submit this deck tonight? Show me the cards to correct. | `check_deck`, `deck_cards` |
| Is any part of this deck loose? | `find_loose_parts` |
| Can this deck be converted to mm-s-t, and what is left to do by hand? | `check_unit_conversion` |
| What will this deck run, and does it write what I need afterwards? | `deck_load_case` |
| Can I trust loop 3? | `check_run` |
| Where does the energy go, and what changed in loop 2? | `load_paths`, `compare_runs` |
| Which spot welds fail first? | `spot_welds` |
| HIC and 3 ms clip of node 1001? | `head_injury` |
| Neck of the driver in the test: Nij, tension, UN R94? | `neck_injury` |
| Chest deflection and VC from this spring, and the 3 ms clip? | `list_channels`, `chest_injury` |
| Femur force and tibia index of the right leg? | `leg_injury` |
| NIC and Nkm of the whiplash run? | `whiplash_injury` |
| Is the anchorage load held long enough for UN R14? | `check_un_r14_09_anchorages` |
| Why did my run fail, and which part do I look at? | `why_run_failed` |
| OLC and delta-V at the B-pillar? | `crash_pulse` |
| How far does the toe board move into the car, relative to the rear floor? | `intrusion` |
| What force goes through the left front rail at x = -600? There is no section there. | `section_force` |
| How near does the engine come to the toe board, and when? | `part_gap` |
| How well does the CAE pulse match the test? | `list_channels`, `compare_channels` |
| Chest compression is 32 mm. How many Bharat NCAP points do I win with 28 mm? | `bharat_ncap_2023_score` |
| How many Euro NCAP points and which colour does the driver get in the pole test? | `euroncap_2026_test_score` |
| 68, 76, 83 and 85 points in 2026: how many stars, and what about 2027? | `euroncap_2026_star_rating` |
| What data did you send? | `what_is_sent` |

Four questions are ready-made (in Claude Desktop in the **+** menu, in
Claude Code as `/mcp__crashmetrics__...`): check a deck before the run,
review a finished run, explain a change between two runs, and "What data
did you send?".

## 6. All tools

Every tool only reads. Its title carries the label, and so does every
answer.

| Tool | What it does | What its answer sends |
| --- | --- | --- |
| `what_is_sent` | What this server sends | the names of shared folders |
| `list_files` | List runs, decks and tests | file and folder names |
| `deck_summary` | Parts, mass and centre of gravity of a deck | deck title, part names, masses, thicknesses, material names |
| `check_deck` | Check a deck before the run | IDs and names with a problem, file names, the smallest time step |
| `find_loose_parts` | Parts of a deck that are joined to nothing | part names and IDs, masses, positions, names of tied contacts |
| `check_unit_conversion` | What changing the units of a deck would change, and what it cannot | keyword names and counts, file names and lines, values not converted, mass, centre of gravity, time step, speed |
| `deck_load_case` | Load case and outputs of a deck | end time, velocities, walls, contact names, output settings |
| `deck_time_step` | Time step and mass scaling of a deck | part names, element IDs, time steps, added mass |
| `deck_cards` | Show cards of a deck | the lines of the cards asked for, as they are in the deck |
| `check_material_cards` | Check *MAT_024 and GISSMO cards of a deck | material names, elastic data, points of the hardening curves |
| `check_run` | Check the quality of a finished run | solver version, input file name, warnings, mass, energies, time step |
| `why_run_failed` | Why a run failed, and the part to look at | messages of LS-DYNA, element and node IDs, part and contact names, energies, time step, added mass |
| `load_paths` | Energy of the parts and section forces of a run | part and section names, energies, forces |
| `spot_welds` | Failed spot welds of a run | weld IDs, forces, times |
| `compare_runs` | Compare runs with a baseline | part, section and weld names, energies, forces, run quality |
| `list_channels` | List the channels of a run or test | output, channel and entity names |
| `channel_values` | Peak and curve of a channel | the peak and up to 200 points of the curve |
| `compare_channels` | Compare two curves (test and CAE) | ratings, peaks and times |
| `head_injury` | HIC, 3 ms clip and peak of a head | the injury values |
| `neck_injury` | Neck forces, moments and Nij of a dummy | channel names, the injury values, pass or fail per limit |
| `chest_injury` | Chest deflection, VC, 3 ms clip and CTI of a dummy | channel names, the injury values, pass or fail per limit |
| `leg_injury` | Femur, tibia and knee of a dummy | channel names, the injury values, pass or fail per limit |
| `whiplash_injury` | NIC and Nkm of a rear impact | channel names, the injury values |
| `crash_pulse` | OLC, delta-V and crush of a vehicle pulse | the pulse values |
| `d3plot_parts` | Strain, failure and energy per part (d3plot) | part names, strains, failed elements, displacements |
| `strain_hot_spots` | Places with high plastic strain (d3plot) | part names, element IDs, positions, strains |
| `intrusion` | Intrusion of a panel (d3plot) | part names, node IDs, intrusion values |
| `section_force` | Force through a plane, cut after the run (d3plot) | part names, forces and moments over time |
| `part_gap` | Closest distance between parts over time (d3plot) | part names, element IDs, distances, positions |
| `compare_d3plots` | Compare two runs part by part (d3plot) | part names, strains, failed elements, displacements |
| `bharat_ncap_2023_score` | Bharat NCAP (AIS-197, 2023) points and stars from values | the scores of the values given |
| `bharat_ncap_2023_frontal_test` | Bharat NCAP (AIS-197, 2023) frontal points from an ISO-MME test | the injury values and scores |
| `euroncap_2026_test_score` | Euro NCAP 2026 points of a frontal or side test from values | the scores and colours of the values given |
| `euroncap_2026_star_rating` | Euro NCAP stars (2026 scheme) from the four stages | the stars, and the scores given |
| `check_un_r94_occupant` | UN R94 / AIS-098 frontal limits | pass or fail per limit |
| `check_un_r95_occupant` | UN R95 / AIS-099 side limits | pass or fail per limit |
| `check_un_r135_01_occupant` | UN R135 (01 series) pole side impact limits | pass or fail per limit |
| `check_un_r14_09_anchorages` | UN R14 (09 series) seat belt anchorage test | channel names, forces and times, pass or fail per limit |
| `check_un_r17_08_seat` | UN R17 (08 series) seat and head restraint strength | channel names, the values, pass or fail per limit |
| `check_ais_100_flexpli` | AIS-100 Flex-PLI limits | pass or fail per limit |
| `check_ais_100_rev1_headform` | AIS-100 Rev.1 pedestrian headform limits | pass or fail per limit |

Tools that belong to a protocol carry its edition in their name, as the
functions do.

**Unit systems.** Decks tell their unit system or it is found from the
materials. Runs do not, so they are read as mm-ms-kg unless you say
otherwise ("the runs are in mm, s, tonne"). An end time that does not fit
the unit system gives a line `CHECK THE UNITS`.

**Channels** of a run are written `<output> <channel> <ID>`, for example
`nodout x_acceleration 1001` or `secforc x_force 13`; of an ISO-MME test
by their code. The AI finds them with `list_channels`. Text files and
binout files both work.

**Dummy injuries.** In an ISO-MME test the Hybrid III channels are found by
their code: say which seat and leg. In a run you have to say which section,
spring or node is which: "the upper neck is section 1, the chest spring is
deforc 27". Two things to check in every answer:

- **Signs.** Each answer says which signs it assumed (SAE J211: tension
  and flexion positive, femur and tibia compression negative, chest
  compression positive). A cross section may be the other way round. Say
  "reverse the neck force", and the AI puts `-` before the channel.
- **Local axes.** Forces and moments must be in the axes of the dummy
  part. Give the section or joint a local coordinate system in the deck;
  the tools do not turn them.

**Seats and belts.** The UN R14 and R17 tools check curves against the
required loads. Whether a part broke is not in the curves: the AI has to
ask you.

## 7. Your data: what is sent, and how to see it

**The files are not sent. The answers are.** An answer is the text you
see when you open the tool call in your AI app. It can hold more than you
expect: part names, project names in a title, masses, thicknesses,
material curves, and in `deck_cards` the lines of the deck.

**Keep a copy of everything that was sent:**

```bash
crashmetrics-mcp --share-with-ai FOLDER --log sent.txt --print-config
```

The file then gets every answer, word for word, with the time, the tool
and the question of the AI. It stays on your computer.

**Before you share a folder, ask yourself:**

1. Is it my data, or data I may show to another company?
2. Has my company approved this AI service, and for this kind of data?
3. What does the AI company do with chats? Its privacy settings tell you
   (training, storage).

If one answer is no, use the demo data, public models or an AI model on
your own computer. **Everything else in crashmetrics works offline**: the
same checks are in Python and in the commands `crashmetrics-deck`,
`crashmetrics-energy`, `crashmetrics-ascii`, `crashmetrics-binout` and
`crashmetrics-d3plot`.

**To stop**, remove `crashmetrics` from the settings of the app and
restart it (Claude Code: `claude mcp remove crashmetrics`).

## 8. What protects your computer

- **Only the shared folders are read**, whatever the AI asks for. `..`,
  full paths and network paths to other places are refused, and links that
  lead out of the folder are refused too.
- **`*INCLUDE` files outside are not read.** A deck can name any file of
  your computer; here such a file is listed as not found.
- **Nothing is written, changed or deleted**, except the log you ask for.
- **A whole drive or your home folder is refused.** Share the folder with
  the runs.
- **Answers name files from the shared folder on** (`runs/loop1/d3hsp`),
  so they do not show where the folder is or your user name.
- **Text in decks is data.** A title or comment written by someone else
  could try to give the AI instructions; the server tells the AI not to
  follow them. Still, look at what the AI does with files you got from
  others.

The AI can misread a result or draw a wrong conclusion. Open the tool
call and compare. As always, crashmetrics is an engineering aid and does
not certify anything.

## 9. If it does not work

| What you see | What to do |
| --- | --- |
| `crashmetrics-mcp` is not recognised | Write `python -m crashmetrics.mcp_server` instead; it is the same command |
| The app does not list crashmetrics | Quit the app fully and start it again. Check the commas and brackets of the settings file |
| "Server disconnected" or it cannot start | Run the command from the settings in a terminal. If it waits silently after `Waiting for the AI app`, it is fine (Ctrl+C stops it); otherwise it says what is wrong |
| `the MCP server needs one more package` | `python -m pip install "crashmetrics[mcp]"` with the same Python as in the settings |
| `is not in the shared folders` | Share that folder too with another `--share-with-ai` |
| The numbers look wrong by a factor of 1000 | Tell the AI the unit system of the run |
| The answer is cut | Ask for fewer rows or parts |
| A question about the d3plot of a large model takes too long | Ask for certain parts, or for "every fifth state" |
| Claude Desktop: other errors | The log is `mcp-server-crashmetrics.log` in `%APPDATA%\Claude\logs` (Windows) or `~/Library/Logs/Claude` (macOS) |

## 10. From Python

The tools are plain methods, without any AI:

```python
from crashmetrics.mcp_server import CrashTools, SharedFolders

tools = CrashTools(SharedFolders(["crash-demo"]))
print(tools.check_run("crash-demo/runs/loop3"))
print(tools.crash_pulse("crash-demo/runs/loop1", node="2001"))
```

`create_server(["crash-demo"])` gives the server itself, for tests or to
serve it in another way.

Complete example
([`examples/39_mcp_server.py`](https://github.com/vsk1729/crashmetrics/blob/main/examples/39_mcp_server.py)),
where the script takes the place of the AI app:

```python
--8<-- "examples/39_mcp_server.py"
```

Output:

```text
--8<-- "examples/expected/39_mcp_server.txt"
```

## Tested with

- **The protocol:** every tool is called through the official MCP Python
  package, in memory and as a separate process started with the settings
  that `--print-config` prints, on Windows, macOS and Linux, with
  versions 2.0, 2.3 and 2.4 of the package.
- **Other programs, once by hand:** Claude Code connects to it, and the
  MCP Inspector lists and calls the tools. The settings for Claude Desktop,
  VS Code and Cursor follow the documentation of these apps.
- **The label:** the tests fail if a tool, an answer, an error message or
  a page of this documentation loses it.
- **The limits:** paths, links and include files that lead out of the
  shared folder, and a file that cannot be read.
- **The numbers** are those of the functions the tools call (see
  [Validation](../validation.md)); the tests compare them, also for the
  same runs in mm-ms-kg and mm-s-t.
- **A real run, checked locally:** the public bolted joint of the
  [d3plot guide](d3plot.md#tested-with) (LS-DYNA R12, MPP) with its d3hsp,
  four binout files and 103 d3plot files.
