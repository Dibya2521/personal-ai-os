# SYNTHIA as an MCP server

Another agent, such as Claude Code, Claude Desktop or Codex, can search what
SYNTHIA holds and ask it questions, through the Model Context Protocol (MCP).
The agent starts `synthia mcp serve` itself and talks to it over standard input
and output. SYNTHIA offers three tools, all of which only read, all on this
machine, and each host sees only what the person has listed for it. This
document describes the tools, what a host may see, the limits on every call,
and how `synthia install` adds SYNTHIA to an agent. Why it is shaped this way
is in [decision record 0015](adr/0015-mcp-server.md).

## Add SYNTHIA to an agent

From the clone, with SYNTHIA's environment installed (`uv sync`):

```bash
uv run synthia install --for codex             # or claude-code, claude-desktop
```

The command shows the change, asks `make this change? [y/N]`, and only then
writes. `--yes` skips the question and `--uninstall` removes SYNTHIA again.
Then it prints the next steps, because installing shares nothing:

```text
Codex can start SYNTHIA now, and sees nothing until you say what:
1. add to SYNTHIA_HOME/mcp_hosts.toml (collections: names from synthia knowledge list):
   [hosts.codex]
   collections = []
   memory = false
2. only if it may also receive private passages: synthia consent grant --host codex --private
3. restart Codex
```

| Agent | What `synthia install` changes |
| --- | --- |
| `claude-desktop` | `claude_desktop_config.json` in `%APPDATA%\Claude` on Windows, `~/Library/Application Support/Claude` on macOS and `~/.config/Claude` on Linux: the `synthia` entry under `mcpServers` |
| `codex` | `$CODEX_HOME/config.toml`, by default `~/.codex/config.toml`: an `[mcp_servers.synthia]` table between the lines `# >>> synthia install >>>` and `# <<< synthia install <<<` |
| `claude-code` | runs Claude Code's own `claude mcp add --scope user synthia -- <command> <args>`, after reading `.claude.json` in `$CLAUDE_CONFIG_DIR`, by default the home folder, to see what is there |

In each, the server is started as the Python running `synthia install`, with
the arguments `-m synthia mcp serve --host <agent>`. The interpreter is used
rather than the `synthia` script, whose path differs between `uv run`, pipx and
uvx. The safety rules hold for every agent:

- **Every other server is kept.** Claude Desktop's file is read as JSON and
  written back with 2-space indents, every other key and value unchanged. In
  Codex's file only the text between the two marker lines is ever changed.
- **The old file is kept.** Before a write, the old config is saved next to it
  as `<name>.<UTC yyyymmddTHHMMSSZ>.synthia.bak`, never over another file.
  The new one replaces it in one step.
- **A second run changes nothing.** It reports that the agent already starts
  SYNTHIA this way, and writes and backs up nothing.
- **A config it cannot read safely is left as it is.** A file that is not
  valid JSON or TOML, is not UTF-8, repeats a JSON key, is larger than 16 MiB,
  holds `mcpServers` that is not an object, or (for Codex) already has an
  `[mcp_servers.synthia]` table outside the markers is refused, and the command
  exits with 2. A file that changed between the preview and the yes is refused
  too.
- **Other servers' secrets stay off the screen.** The preview shows only the
  changed lines. For Claude Desktop every value outside `mcpServers`, and
  every value under an `env` or `headers` key, is shown as `***`.
- **Claude Code's command runs with no shell**, with a 60-second limit and
  without any `SYNTHIA_*` variable. Without `claude` on `PATH`, or when it is a
  `.cmd` or `.bat` file that `cmd.exe` would parse again, nothing changes and
  the exact command is printed for the person to run.

Any other agent that starts MCP servers over standard input and output can run
SYNTHIA with the same command and arguments: the Python of SYNTHIA's
environment (`.venv/bin/python`, or `.venv\Scripts\python.exe` on Windows) and
`-m synthia mcp serve --host <name>`, with a name of 1 to 32 lowercase letters,
digits and hyphens.

## What a host may see

A host sees nothing until the person lists it in `SYNTHIA_HOME/mcp_hosts.toml`:

```toml
[hosts.claude-code]
collections = ["notes", "code"]   # knowledge sources, by their names in synthia knowledge list
memory = true                     # earlier conversations too; default false
```

- `collections` names the knowledge sources the host may search, up to 256
  names. With none, `knowledge_search` answers that no collection is shared and
  says which setting to change.
- `memory` lets the host search earlier conversations. Without it,
  `memory_search` answers the same way.
- Private passages, and turns of chats that read private text, also need the
  host's private grant, given on SYNTHIA's own terminal with
  `synthia consent grant --host <name> --private` and taken back with
  `synthia consent revoke --host <name>` ([Consent](consent.md)). It is never
  asked through the host, so the host's model cannot answer it. Without the
  grant, a search leaves them out and says how many, and how to allow them.

Both files are read again at every call, so a change counts from the next one.
A `mcp_hosts.toml` that is damaged, larger than 65,536 bytes or not TOML shows
every host nothing, and the problem is logged; a damaged `consent.json` counts
as no private grant. `synthia consent list` shows what each host sees.

The host's name is the one it was installed under, written in its config as
`--host <name>`. It chooses the rules above. It is not proof of who is asking:
any program of the person's could start `synthia mcp serve` with any name, and
could read `SYNTHIA_HOME` itself.

## The tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `knowledge_search` | `query`, 1 to 2,000 characters; `limit`, 1 to 20, default 6 | passages from the host's collections, best first, each under its citation in square brackets, each body cut to 2,400 characters |
| `memory_search` | `query`, up to 2,000 characters, empty for the newest turns; `since` and `until`, days as `YYYY-MM-DD` | up to 8 earlier turns, each with its day and time, and the question and answer cut to 300 characters |
| `chat` | `message`, 1 to 8,000 characters | SYNTHIA's answer, then the files it cited under `sources:` |

`chat` is answered in a conversation of its own, opened for the message and
closed once answered. That conversation:

- reads only the clock, the calculator, the host's collections and, with
  `memory = true`, earlier conversations, and private text only with the
  host's private grant;
- runs on the local model only, never on a remote provider;
- is never remembered and never traced, and asks the host nothing: no tool
  it has needs a yes;
- stops after 300 seconds, the deadline every unattended agent run has.

No tool that reaches outside this machine or changes anything is offered, so
nothing a host asks can run one: a call naming any other tool, such as
`fetch_url`, is refused as `unknown tool`.

## The protocol and its limits

- **Transport.** JSON-RPC 2.0, one message per line, on standard input and
  output. Standard output carries only MCP messages; the server's log goes to
  `SYNTHIA_HOME/logs/mcp-serve.log`.
- **Version.** `initialize` answers with the version the host asked for when it
  is `2024-11-05`, `2025-03-26` or `2025-06-18`, and with `2025-06-18`
  otherwise. The server names itself `synthia` with SYNTHIA's version, and
  offers tools only, with `listChanged` false.
- **Methods.** `initialize`, `tools/list` and `tools/call`.
- **Bad input is answered, never fatal.** A line longer than 1,048,576 bytes,
  a line that is not JSON or nests too deeply, and a message that is not a
  JSON object each get a JSON-RPC error, and the server keeps serving.
  Arguments that do not fit a tool's schema get error `-32602` naming each
  field; so does an unknown tool.
- **Results are data.** Each result is cut to 20,000 characters and quoted as
  untrusted data, ending only at the end mark its opening tag names, so text
  inside a passage cannot pose as the end of the result. A call that fails,
  for example when the daemon cannot start, comes back as a result with
  `isError` set and the reason.
- **Two lanes.** Searches run at most 4 at a time, with at most 16 waiting or
  running. Chats run one at a time, with at most 2 waiting or running, so a
  chat that takes minutes never holds up a search. A call past either limit is
  refused at once with error `-32000`, to be sent again later.
- **The daemon does the work.** The searches and the chat run in SYNTHIA's
  daemon, which holds the index and the memory. It is started at the first
  call that needs it, and a daemon that stopped is reached again at the next
  call. Nothing the daemon asks of the server is ever approved.
