# pesti-mcp-server

MCP server exposing PESTI's structural code-analysis tools (AST tokenization,
span folding, budget-aware collapsing) plus a crabjar-sandbox proxy, for
consumption by MCP-capable agents.

Speaks the Model Context Protocol over stdio; point your agent's MCP config at
the built binary.

Part of the [PESTI workspace](https://github.com/CromboJambo/pesti). AGPL-3.0-or-later.