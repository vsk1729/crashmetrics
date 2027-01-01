"""Example 39: crashmetrics as tools of an AI assistant (MCP server).

DATA LABEL: DATA GOES TO AI SERVER. With a real AI app, every answer below
would be sent to the server of its AI company. Here this script takes the
place of the AI app, so nothing leaves your computer, and the runs, the deck
and the test are made up.

Needs the extra package: python -m pip install "crashmetrics[mcp]"
"""

import asyncio
from pathlib import Path

from mcp import Client

from crashmetrics.mcp_server import create_server, write_demo


async def ask(ai, question, tool, **arguments):
    """The question of a user, and the tool an AI would choose for it."""
    result = await ai.call_tool(tool, arguments)
    print(f"\n>>> {question}\n    [{tool}]\n")
    print(result.content[0].text)


async def main():
    folder = write_demo("crash-demo")                # made-up data to try it with
    server = create_server([folder], log="sent.txt")  # reads only this folder

    async with Client(server) as ai:
        tools = (await ai.list_tools()).tools
        print(f"{len(tools)} tools, for example:")
        for tool in tools[2:5]:
            print(f"  {tool.name}: {tool.title}")

        await ask(ai, "Which runs and decks do I have?", "list_files")
        await ask(ai, "Can I submit this deck tonight?", "check_deck",
                  deck="crash-demo/decks/tube.k")
        await ask(ai, "Show me the part with the problem.", "deck_cards",
                  deck="crash-demo/decks/tube.k", keyword="PART", id=2)
        await ask(ai, "Why did the welds of loop2 fail?", "spot_welds",
                  run="crash-demo/runs/loop2", top=3)
        await ask(ai, "Why did failed1 stop?", "why_run_failed",
                  run="crash-demo/runs/failed1")
        await ask(ai, "Did the thicker toe board help?", "compare_d3plots",
                  baseline="crash-demo/runs/loop1", variant="crash-demo/runs/loop2",
                  reference_parts=["Rear floor"])
        await ask(ai, "How well does the pulse match the test?", "compare_channels",
                  reference="crash-demo/tests/FRONTAL1",
                  reference_channel="10BPILLE0000ACXP",
                  other="crash-demo/runs/loop1",
                  other_channel="nodout x_acceleration 2001",
                  scale=101.97, cfc=60, end_ms=100)
        await ask(ai, "Neck of the passenger in the test?", "neck_injury",
                  source="crash-demo/tests/FRONTAL1", position="3")
        await ask(ai, "And the right leg?", "leg_injury",
                  source="crash-demo/tests/FRONTAL1", position="3", leg="right")
        await ask(ai, "Read a file I did not share.", "deck_summary",
                  deck="../private/new_car.k")

    log = Path("sent.txt").read_text(encoding="utf-8")
    print(f"\nThe log keeps all {log.count('SENT BY')} answers, word for word.")


asyncio.run(main())
