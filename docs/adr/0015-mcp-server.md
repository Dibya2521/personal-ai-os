# 0015. The MCP server: three read-only tools, what each host sees set by the person

Status: accepted.

## Context

People already work inside other agents: Claude Code, Claude Desktop, Codex.
Each of them can start a Model Context Protocol (MCP) server as a child process
and call its tools over standard input and output. SYNTHIA holds what those
agents lack, the person's earlier conversations and an index of their folders,
so serving them over MCP lets the person use SYNTHIA from inside the agent they
already have open.

Three facts shaped the design:

- What a tool returns to a host becomes part of the host's conversation, which
  the host sends to its own model provider. Whatever SYNTHIA returns should be
  taken as leaving the machine.
- The host's model writes the calls. Its text can be steered by anything it
  read, so a call is a request, not a permission, exactly as for SYNTHIA's own
  model ([0010](0010-tool-calling-and-permissions.md)).
- Nobody sits at SYNTHIA's terminal while a host calls it. A question SYNTHIA
  asked would reach the person only through the host, where the host's model
  could answer it.

## Options

1. **Serve every SYNTHIA tool.** The most useful, but the host would reach
   tools that change files or reach outside, and their approvals would go
   through the host.
2. **An HTTP server on a local port.** Any agent could connect, but it needs a
   port, a token and its own guard against web pages, and the agents named
   above start stdio servers themselves.
3. **A stdio server with a few read-only tools, and a per-host list the person
   writes.**

## Decision

Option 3.

- **`synthia mcp serve --host <name>`**, JSON-RPC 2.0 over stdio, one message
  per line, protocol 2025-06-18. The host starts it; nothing listens on a
  port.
- **Three tools, all local and read-only:** `knowledge_search`,
  `memory_search` and `chat`. No tool that reaches outside or changes anything
  is offered, so no call a host makes can need an approval.
- **The person decides what each host sees**, in `SYNTHIA_HOME/mcp_hosts.toml`:
  the knowledge collections by name, and whether memory. A host with no table
  sees nothing. Both files are read at every call.
- **Private text needs a yes given on SYNTHIA's own terminal**,
  `synthia consent grant --host <name> --private`, kept in the same consent
  file as provider decisions. It is never asked through the host.
- **`chat` is a closed room.** Each message gets a fresh conversation that
  reads only the clock, the calculator and what the host may search, runs on
  the local model only, is never remembered or traced, and stops after 300
  seconds. One chat runs at a time, apart from the searches, so a long answer
  never holds a search up.
- **Every input is bounded.** A request line is at most 1,048,576 bytes, a
  result at most 20,000 characters, quoted as untrusted data. Searches run 4
  at a time with 16 at most in flight, chats 1 with 2. Bad input is answered
  with an error and the server keeps serving.
- **The daemon runs the calls**, since it already owns the index and the
  memory; the server starts it at the first call.
- **`synthia install --for claude-code|claude-desktop|codex`** adds the server
  to the agent's config: it shows the change, asks, backs up the old file,
  keeps every other server, and changes nothing on a second run. It starts the
  server through the running Python (`-m synthia mcp serve`), whose path is
  known under `uv run`, pipx and uvx alike, where the `synthia` script's path
  differs. Installing grants nothing.

## Consequences

- A person who installs SYNTHIA into an agent and lists nothing has exposed
  nothing. Each collection shared is a deliberate line in a file.
- The host name chooses the rules; it does not prove who is asking. Any
  program the person runs could start the server under any name, and could
  read `SYNTHIA_HOME` itself, so the list protects against a host seeing more
  than intended, not against the person's own programs.
- `chat` answers from the local model, so it is as strong as that model. A
  host that wants a stronger answer uses its own model on the passages the
  searches return.
- No Claude Code plugin manifest is built. `synthia install --for
  claude-code` is the one way to add SYNTHIA to Claude Code.
