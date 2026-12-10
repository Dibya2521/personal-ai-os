# personal-ai-os

**SYNTHIA, a personal AI operating system.** One system that listens, sees,
remembers, reasons and acts on the computer it runs on, in the spirit of JARVIS
rather than of a chat window. Built local-first, it runs on any device, even on a
potato device: local models on whatever GPU or CPU the machine has, so it keeps
working with no network, and outside services such as a remote model only when
you ask for them.

The design takes the "LLM OS" idea literally. The language model is the
processor, the context window is working memory, long-term memory and knowledge
are the disk, tools are system calls, the microphone, camera and screen are
peripherals, and a kernel schedules, supervises and guards all of it.

| OS concept | In SYNTHIA |
| --- | --- |
| kernel | typed event bus, service supervisor, settings, logging (`synthia.kernel`) |
| processor | local and remote language models behind one gateway |
| working memory | a context window that is budgeted, not just filled |
| disk | episodic memory, a vector index and knowledge sources with citations |
| system calls | tools with declared capabilities and approval for anything destructive |
| peripherals | voice in and out, camera, screen |
| shell | the `synthia` command first, then a daemon API and a web interface |

## Status

**Phase 5 of 13: knowledge.** SYNTHIA can think and act: `synthia chat` talks
through a model gateway that answers from a local model, and from a free
remote model, under a daily budget, only when asked, and it uses tools, each
call that changes something or leaves the machine asked for first. It is
always there: one daemon holds the models and the tools, and the chat is its
client. It remembers: every chat is kept on the machine, found again by
its words or its meaning, and what the person says about themselves is
learned and carried into the next chat. It now reads the folders the person
adds, notes, code, plain text and PDFs, and answers from them with the file
and lines of each passage listed under the answer. The rest is built
phase by phase, and released when a capability works end to end.
[`docs/architecture.md`](docs/architecture.md) describes the whole design and
the order it is built in.

## Quickstart

Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). Works on Linux and
Windows.

```bash
git clone https://github.com/Dibya2521/personal-ai-os
cd personal-ai-os
uv sync --all-groups
uv run synthia doctor
```

`doctor` checks what the rest of the system plans around: the Python version,
processor cores, memory, whether a CUDA GPU is present, whether the local model
and a llama.cpp build to run it are installed (without them SYNTHIA cannot
answer offline, so that is a failure), free disk against the configured
budget, and whether a remote model key is set (never its value; optional). Each
check reports `ok`, `warn` or `fail`; the command exits with the worst result,
`0`, `1` or `2`, and `--json` prints the same report for a script.

SYNTHIA answers from a model on your own machine. `uv run synthia models
install` shows what it would download for this machine (about 3.2 GB without an
NVIDIA GPU), asks, and installs it. Then:

```bash
uv run synthia chat
```

Every turn stays on the machine, with no key and no network needed. A stronger
free remote model is optional: put an [OpenRouter](https://openrouter.ai/keys)
key in `.env` as `SYNTHIA_OPENROUTER_API_KEY`, and turns go to it only after
`/remote on` in the chat (or `synthia chat --remote`, or every chat with
`SYNTHIA_BRAIN=remote`), and each provider only with your consent. `/help`
lists the chat's commands.

The first chat starts SYNTHIA's daemon in the background, and it keeps the
model loaded for the next one. `uv run synthia status` shows it, and
`uv run synthia stop` stops it. Every chat is remembered on the machine
(`/private on` stops that), and `uv run synthia chat --resume` takes up the
last one.

## Use SYNTHIA your way

**Local only, the default.** With a local model installed and nothing else
set, every request goes to llama.cpp's server on 127.0.0.1, and nothing is
sent to any model provider. No key, no network.

**With your own key.** Any provider that speaks the OpenAI chat API, or
Anthropic's Messages API, can be the remote model. OpenRouter and Anthropic are
built in, and any other is a `[providers.<name>]` table in
`SYNTHIA_HOME/providers.toml`. Keep its key in the system key store and pick
it:

```bash
uv run synthia keys set anthropic          # asked without echo
SYNTHIA_REMOTE=anthropic uv run synthia chat --remote
```

The chat asks before the first turn goes out, naming the provider and its
address, and saves the answer. `SYNTHIA_BRAIN=remote` starts every chat this
way. `uv run synthia consent list` shows every decision, and
`uv run synthia consent revoke anthropic` takes one back from the next
request. A chat that has read a passage from a private folder, or a turn of
a private conversation, stays on the machine unless you also run
`uv run synthia consent grant anthropic --private`.
[`docs/providers.md`](docs/providers.md) covers providers and keys, and
[`docs/consent.md`](docs/consent.md) covers consent and lists, mode by mode,
exactly what leaves the machine and for whom.

**Inside another agent.** Claude Code, Claude Desktop or Codex can search your
memory and files, and ask SYNTHIA, through MCP:

```bash
uv run synthia install --for claude-code   # or claude-desktop, codex
```

It shows the change to the agent's config and asks first. The agent then sees
nothing until you list what it may search in `SYNTHIA_HOME/mcp_hosts.toml`, as
the command prints, and private text only after
`uv run synthia consent grant --host claude-code --private`. What a host
receives goes on to that agent's own model provider.
[`docs/mcp-server.md`](docs/mcp-server.md) describes the tools and their
limits.

## Configuration

Every setting is an environment variable prefixed `SYNTHIA_`, documented in
[`.env.example`](.env.example). Copy it to `.env` and fill in what you need;
`.env` is ignored by git. Settings are validated at start-up, secrets are held
as `SecretStr` and masked in every log line, and a test keeps `.env.example`
identical to the settings class.

## What is built

**Kernel.**

- **Event bus.** Components publish typed events instead of calling each
  other. Each subscriber has its own bounded queue and consumer task, so it sees
  events in publish order and never slows another subscriber down. A full queue
  either applies backpressure or drops the oldest event, chosen per subscriber.
- **Supervisor.** Long-running services restart on failure, one for one, in the
  Erlang/OTP model: permanent, transient and temporary restart modes, restart
  intensity that escalates a fault which is not transient, exponential backoff,
  and a graceful stop with a timeout for a service that ignores it.
- **Settings and logging.** Typed configuration from the environment, one log
  pipeline for the whole process in JSON or console form, correlation ids that
  follow a piece of work into the tasks it starts, and secret redaction applied
  to the fully formatted text.

**Cognition.** How a request is routed, guarded and answered is described
in [`docs/gateway.md`](docs/gateway.md).

- **Model gateway.** One streaming interface for every model, and one adapter
  for the OpenAI-compatible API that both OpenRouter and llama.cpp speak.
  Local first: a request goes to `openrouter/free` only when it asks, and is
  otherwise never sent out, even when the local model cannot serve it. A
  request that asks goes remote first, and to the local model for background
  jobs, for images or tools the remote cannot take, when the remote circuit
  is open, when 10 or fewer of the day's requests are left, or when the rate
  limit would make it wait over 5 seconds. A remote failure before the first
  word falls back to local once.
- **Guards.** Retry with full-jitter backoff, a circuit breaker, a
  sliding-window rate limit (20 in any 60 seconds) and a daily budget (the cap
  OpenRouter reports for the key, 50 on the free tier) claimed before a request
  leaves the machine, so the provider never
  sees a request over the limit. Every call is accounted per model, and
  `synthia budget --check` compares the count with OpenRouter's own.
- **Local model.** Qwen3.5-4B with vision (or the smaller, faster
  LFM3-Omni-2B through `SYNTHIA_LOCAL_MODEL`), run by llama.cpp's server on
  loopback with a fresh port and key per launch. `synthia models` lists,
  installs and removes it and the llama.cpp builds, resumably, verified by
  SHA-256 and within the disk budget. Installed builds are tried in the order
  Metal, CUDA, Vulkan, CPU, and one that fails to start falls back to the
  next.
- **Personas.** SYNTHIA's character is data: five trait sliders rendered to
  fixed sentences, plus principles. Three pure characters: Nova (casual,
  sassy, tactical), Horizon (security and privacy first) and Zenith (formal
  and precise). The default SYNTHIA is mostly Nova, a good share of Horizon
  and some Zenith: a warm, quick-witted companion that guards the person's
  data. Neon, Glacier and Starlight each let one of the three lead with a
  little of the other two. Two more characters stand on their own: Minato, a
  calm mentor with nerves of steel and a kind heart, and Yume, a gentle
  companion for conversation. Warmth is a resting tone the moment can move
  either way. `/persona` switches or adjusts it mid-conversation, and a TOML
  file in `SYNTHIA_HOME/personas` adds or replaces one.
- **Chat.** Streaming answers with a line after each naming the route, the
  model, the tokens and the seconds taken. Ctrl+C stops an answer and keeps the
  chat; only finished exchanges enter the history. Log records go to
  `SYNTHIA_HOME/logs/synthia.log`, not into the conversation.

**Agency.** How SYNTHIA acts through tools is described in
[`docs/agency.md`](docs/agency.md), and why it is shaped this way in
[decision record 0010](docs/adr/0010-tool-calling-and-permissions.md).

- **Agent loop.** The model calls tools, reads their results and answers, for
  at most 8 steps; the last step offers no tools, so it must answer. Calls in
  one answer run at the same time, each stopped after 60 seconds unless the
  tool sets its own limit, and a failing tool returns its error instead of
  ending the turn.
- **Permissions.** Every tool states where its work happens (on this machine
  or outside it) and whether it changes anything. A tool that only reads on
  this machine runs at once; every other call asks first, one yes per call.
  The question shows the arguments whole, with terminal control characters
  escaped. The model's text cannot change any of this.
- **Tools.** The clock, an exact calculator, reading and listing files inside
  the folders named in `SYNTHIA_FILE_ROOTS`, and Python in a separate process
  (30 seconds, 20,000 bytes of output, a fresh empty folder, none of your
  environment variables). On command, a web page fetched as text (2,000,000
  bytes, 20 seconds) and a task handed to Claude Code or Gemini CLI when either
  is installed (10 minutes, the task sent on standard input). Any MCP server
  listed in `SYNTHIA_HOME/mcp.toml` adds its tools. Every process a tool
  starts is ended with it, children included; `docs/agency.md` names the
  two narrow ways a process can still escape.
- **Untrusted output.** Tool results reach the model quoted and marked
  untrusted, with chat control tokens defused; lines shaped like instructions
  are flagged on the call's line.
- **Trace.** Every turn, model step and tool call is written to
  `SYNTHIA_HOME/traces/`, and `synthia trace` shows a session as a tree.
- **Plan and execute.** `/plan <task>` asks the model for a list of steps,
  runs each as its own loop, re-plans once if a step does not finish, and
  writes the answer from the results, showing each step as it begins.

**Daemon.** How it runs and what it speaks is described in
[`docs/daemon.md`](docs/daemon.md), and why in
[decision record 0011](docs/adr/0011-daemon.md).

- **Always there.** `synthia serve` holds the gateway, the local model and
  the MCP servers, started once for every conversation. `synthia chat` starts
  it in the background when it is not running, then talks to it, so the model
  stays loaded between chats. `synthia status` shows it; `synthia stop` stops
  it.
- **Local and guarded.** It listens on 127.0.0.1 only, on a free port written
  with a random token to a file only its owner can read. A conversation needs
  the token, and a request from a web page is refused.
- **One protocol.** JSON-RPC 2.0 over a WebSocket. Each connection is its own
  conversation; a tool call that needs a yes is asked of the client whose turn
  it is, and a client that has gone away is a no.
- **Supervised.** When the local model's server dies it is started again, and
  the daemon's trace records when it went away, why, and when it came back.

**Memory.** How SYNTHIA remembers is described in
[`docs/memory.md`](docs/memory.md), with every number and the command that
measures it, and why in [decision record 0012](docs/adr/0012-memory.md).

- **Every turn, kept.** Each finished turn of every chat, with its tool
  calls, goes into one SQLite file on the machine. `/private on` stops it,
  `/forget` takes back the last turn, and `synthia chat --resume` takes up the
  last conversation.
- **Found by words and meaning.** A `search_memory` tool finds earlier turns
  by a full-text index and, with an embedding model, by the meaning of the
  question, in one score: on a 60-question set the right turn came first for
  95 % of questions naming a rare word and 50 % of questions in other words,
  against 70 % and 2.5 % for words alone. Up to three close turns from other
  chats are put in front of each question as reminders.
- **Facts about the person.** The local model writes down lasting facts from
  each turn in the background, ends a fact when a newer one changes it, and
  merges repeats when the daemon is idle, asking itself in both orders before
  it merges. The facts held go into each chat's system message, so with
  `/remote on` they go to the remote model with the rest of the request, but
  the remote model never writes them. `/facts` lists them, and
  `/forget fact` and `/forget about` forget them, by exact words.
- **A budgeted window.** Requests are counted in tokens at a rate learned
  from what the model reports; the oldest turns leave, whole, with a quarter
  of the window kept free, and the local model folds them into a running
  summary.
- **Own index, measured.** SYNTHIA's own HNSW index finds 0.9995 of the true
  ten nearest neighbours among 50,000 vectors, weighing 40 candidates a query.
  Exact search over 50,000 took 6.1 ms, about what embedding a text costs,
  and is always right, so memory searches exactly.

**Knowledge.** How SYNTHIA reads the person's files is described in
[`docs/knowledge.md`](docs/knowledge.md), with every number and the command
that measures it, and why in
[decision record 0013](docs/adr/0013-knowledge.md).

- **Folders, kept in step.** `synthia knowledge add <folder>` adds a folder
  or an Obsidian vault, private or not, with folders inside it left out.
  Markdown, Python, plain text and PDF files are read; files that look like
  they hold a secret are held back. After 10 minutes without a turn, at most
  once an hour, the daemon reads again only what changed, and it keeps what
  it read from a folder it cannot list.
- **Found with citations.** Every passage is exactly a file's lines, cited
  as `name/path:start-end`. Search fuses words and meaning over 40-line
  windows, the best of 18 rankings measured on 61 questions about this
  repository (nDCG@10 0.461, against 0.390 for the first design).
- **In the chat.** A `search_knowledge` tool finds passages, and the chat
  lists the sources under the answer. `/deep` first has the local model
  rewrite the question and draft an answer to search for too, about 35 s on
  a laptop CPU, so only when asked.
- **Private stays local.** A passage from a private folder is shown only to
  a chat that can keep it. A chat with a local model that takes tools can,
  and then stays on the machine until `/reset`, whatever `/remote` says. A
  chat whose remote provider has the person's
  `synthia consent grant <provider> --private` can too, and may then go
  remote.
- **Measured before it is the default.** Following links between notes, a
  cross-encoder reranker and deep search were each built and measured on the
  same questions; none ranked reliably better, so none is the default.

**Repository.** Every commit passes ruff with every rule enabled, pyright in
strict mode, an import check that keeps each package from importing the ones
above it, and the test suite, which fails below 90 percent branch coverage of
the package (CI measured 99 percent on Linux and on Windows in October 2026),
enforced by pre-commit and again by CI on Linux and Windows. Secret scanning and
a file-size limit guard the public history. Tests replay recorded model
responses and never reach the network, so CI spends no budget.

## Development

```bash
uv run pre-commit install
uv run pytest
```

[`CONTRIBUTING.md`](CONTRIBUTING.md) has the conventions and
[`docs/adr/`](docs/adr/README.md) records why the project is built the way it
is.

## Licence

[Apache-2.0](LICENSE).
