# crashmetrics.mcp_server

!!! danger "DATA LABEL: DATA GOES TO AI SERVER"
    When an AI app uses this server, every answer goes to the app and from
    there to the server of its AI company. How to use it and what is sent:
    [the guide](../guides/mcp-server.md), with the
    [list of all tools](../guides/mcp-server.md#6-all-tools) (`TOOLS`).

::: crashmetrics.mcp_server
    options:
      members:
        - main
        - write_demo
        - SharedFolders
        - NotShared
        - ToolInfo
        - LABEL
        - RESULT_LABEL
        - NOTICE

## crashmetrics.mcp_server.server

::: crashmetrics.mcp_server.server
    options:
      members:
        - create_server
        - INSTRUCTIONS
        - MAX_TEXT

## crashmetrics.mcp_server.tools

::: crashmetrics.mcp_server.tools
    options:
      members:
        - CrashTools

## crashmetrics.mcp_server.injuries

::: crashmetrics.mcp_server.injuries
    options:
      members:
        - InjuryTools
