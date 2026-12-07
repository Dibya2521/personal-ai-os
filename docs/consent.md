# Consent

Nothing SYNTHIA holds leaves this machine for a model provider, or reaches
another agent as private text, until the person has said yes to that receiver
for that kind of text. Each yes or no is kept, can be changed at any time, and
is read again before every request, so a change takes effect on the next one.
This document describes what a decision is, how it is asked and given, where it
is kept, and, mode by mode, exactly what leaves the machine and for whom.

## A decision

A decision names a receiver, a scope, yes or no, when it was made, and where:
in a chat (`chat`) or with `synthia consent` (`cli`).

| Receiver | Who it is | Scopes |
| --- | --- | --- |
| a provider | a remote model provider, by its name and its `base_url` together | `chat`, `private`, `screen` |
| a host | another agent that runs SYNTHIA as its MCP server, by the name it was installed under | `private` |

| Scope | What it lets go |
| --- | --- |
| `chat` | the chat's requests to the provider: everything a request holds, listed under [What leaves the machine](#what-leaves-the-machine) |
| `private` | private text as well: passages from folders added with `synthia knowledge add <folder> --private`, and turns remembered from chats that read private text |
| `screen` | images of the screen as well, marked as such where SYNTHIA captured them; an image the person attached themself needs only `chat` |

No decision means no. A provider's yes is for its name and its address
together, so editing `base_url` in `providers.toml` asks again instead of
sending the chat to the new address under the old yes. A provider and a host
of the same name are different receivers.

## Asking a provider

The chat asks the first time remote is turned on for a provider with no yes
saved, by `/remote on`, `synthia chat --remote` or `SYNTHIA_BRAIN=remote`:

```text
send what you type in chats to openai at https://api.openai.com/v1? The answer is saved; synthia consent revoke openai takes it back. [y/N]
```

Only `y` or `yes` is a yes. The answer is saved either way. After a no,
remote stays off and every turn stays on this machine. `/remote on` and
`synthia chat --remote` ask again; `SYNTHIA_BRAIN=remote` does not, and the
chat starts local and says why:

```text
remote: stays off, you said no to chats going to openai; /remote on asks again, synthia consent grant openai allows it
```

A client of the daemon that cannot ask (one written before consent existed)
gets `remote: stays off, <provider> has no consent and this client cannot
ask; run synthia consent grant <provider>`.

The question is asked only at that switch, never in the middle of a turn.
Every request is checked again on its way out: a request that asks for the
remote model while its provider has no `chat` yes goes to the local model
instead, before any rule about the remote's health, budget or rate, and the
chat notes once
`this turn stayed on this machine: the remote provider has no consent;
/remote on asks again`. With no local model to take it, the request fails with
that reason. It is never sent out. A chat that has held an image of the
screen needs the `screen` yes too, for that turn and every later one until
`/reset`, since an answer about the screen stays in the history after the
image is trimmed away. Without it each request goes local the same way,
and the chat notes once until `/reset`
`this chat saw the screen, so it stays on this machine until /reset; synthia consent grant <provider> --screen lets it go`;
with no local model it fails and names
`synthia consent grant <provider> --screen`. `synthia look` and
`synthia watch` are what send such an image, and say when the screen
stayed on this machine. Such a chat
is also offered no tools until `/reset`, not even ones that run without a
yes, since text on the screen is nobody's instruction; a screen chat that
`search_memory` recalls partway through a turn takes them away from the
next step. The turns of such a chat are remembered as a private chat's are,
and marked as the screen's: no fact is learned from them, a later chat that
recalls or resumes one is held by both rules, the `private` yes and the
`screen` yes ([Private text in a chat](#private-text-in-a-chat)), and another agent
never sees one, since a host is never granted the screen.

## Deciding from the terminal

```text
$ synthia consent grant openai
granted: chats may go to openai at https://api.openai.com/v1 once remote is on; a running chat follows it from its next request

$ synthia consent grant openai --private
granted: chats may go to openai at https://api.openai.com/v1 once remote is on, with private memory and file passages; a running chat follows it from its next request

$ synthia consent grant openai --screen
granted: chats may go to openai at https://api.openai.com/v1 once remote is on, with images of the screen; a running chat follows it from its next request

$ synthia consent revoke openai --private
revoked: no private text goes to openai; a running chat follows it from its next request

$ synthia consent revoke openai --screen
revoked: no image of the screen goes to openai; a running chat follows it from its next request

$ synthia consent revoke openai
revoked: nothing goes to openai; a running chat follows it from its next request
```

- `grant <provider>` lets chats go to the provider at its current address once
  remote is on. It refuses a name `synthia providers` does not list.
- `grant <provider> --private` grants the chat as well, since private text
  only ever travels inside a chat. `--screen` does the same for images of the
  screen, and the two may be given together.
- `revoke <provider>` refuses the chat, private text and screen images, and
  does so for
  every address the name was ever granted for, so a grant left behind by an
  older `base_url` is refused too. It works even when `providers.toml` is
  broken.
- `revoke <provider> --private` refuses only the private text, and
  `--screen` only the screen images. Chats still go.
- `grant --host <name> --private` lets private passages and turns go to that
  host, within what `mcp_hosts.toml` shares with it
  ([the MCP server](mcp-server.md#what-a-host-may-see)). A host is decided only
  for private text, so `--private` is required and `--screen` is refused;
  otherwise the command exits with 2 and says so.
- `revoke --host <name>` keeps private text from the host from its next call.

Naming both a provider and `--host` is refused. Each command exits with 2 when
the provider is unknown or the consent file cannot be read or written.

`synthia consent list` prints one line per provider and scope, then each host
with what it sees. With the `providers.toml` from
[Remote providers](providers.md#adding-a-provider) and a `[hosts.claude-code]`
table that lists the collection `notes`:

```text
$ synthia consent list
openrouter (https://openrouter.ai/api/v1) chat: not decided, stays on this machine
openrouter (https://openrouter.ai/api/v1) private: not decided, stays on this machine
openrouter (https://openrouter.ai/api/v1) screen: not decided, stays on this machine
anthropic (https://api.anthropic.com) chat: not decided, stays on this machine
anthropic (https://api.anthropic.com) private: not decided, stays on this machine
anthropic (https://api.anthropic.com) screen: not decided, stays on this machine
openai (https://api.openai.com/v1) chat: granted 2026-11-26 17:43 (cli)
openai (https://api.openai.com/v1) private: refused 2026-11-26 17:35 (cli)
openai (https://api.openai.com/v1) screen: not decided, stays on this machine
my-local (http://127.0.0.1:8080/v1) chat: not decided, stays on this machine
my-local (http://127.0.0.1:8080/v1) private: not decided, stays on this machine
my-local (http://127.0.0.1:8080/v1) screen: not decided, stays on this machine
host claude-code sees: collections notes; memory no
host claude-code private: refused 2026-11-26 17:37 (cli)
```

Times are this machine's local time.

A decision for an address no longer configured still gets its line, so it can
be seen and revoked.

## Private text in a chat

A chat that reads private text, through a search of a private folder or a
recalled turn of a private chat, closes a latch. From then on every request
of that chat, the later steps of the same turn included, goes to the local
model, whatever `/remote` says, until `/reset` starts the chat again. The
router checks the latch on every request, because the agent copies the first
request's remote switch into each later step.

With both the `chat` and the `private` yes for the selected provider, the
latch no longer keeps the chat local, and `/remote on` says
`remote: on, turns may leave this machine, private text too`. Without them,
private passages are shown only to a chat that has a local model that takes
tools, since that chat could not go on otherwise, and a search run anywhere
else leaves them out.

## The file

Decisions are kept in `SYNTHIA_HOME/consent.json`, the newest decision for a
receiver and scope replacing the one before:

```json
{
  "version": 1,
  "consents": [
    {
      "receiver": {
        "kind": "provider",
        "name": "openai",
        "url": "https://api.openai.com/v1"
      },
      "scope": "chat",
      "granted": true,
      "decided_at": "2026-11-26T12:05:31.204118Z",
      "by": "cli"
    },
    {
      "receiver": {
        "kind": "host",
        "name": "claude-code"
      },
      "scope": "private",
      "granted": false,
      "decided_at": "2026-11-26T12:07:18.179083Z",
      "by": "cli"
    }
  ]
}
```

- **Written whole, in one step.** Every rewrite replaces the file atomically,
  so a crash leaves the old file or the new one, never half of each.
- **Locked.** The chat, the daemon and `synthia consent` run in different
  processes, so every read and every rewrite holds `SYNTHIA_HOME/consent.lock`,
  waiting at most 5 seconds for it. A revoke is never undone by a decision
  read before it.
- **Strict.** Every field must have its JSON type: a `"true"` or a `1` written
  by hand is damage, never a yes. An unknown field, a second decision for one
  receiver and scope, more than 1,024 decisions or a file over 262,144 bytes
  is damage too.
- **Damage means no.** A damaged file lets nothing leave. The router logs the
  problem and keeps requests local; `/remote on` and `synthia consent` report
  `<path> is damaged, so nothing may leave this machine; delete it and decide
  again with synthia consent grant <provider>`.

JSON rather than TOML, because Python's standard library reads TOML
(`tomllib`) but cannot write it.

## What leaves the machine

Each mode below lists what is sent, to whom, and what has to be true first.
"This machine" means 127.0.0.1: the local model's server and the daemon listen
there only.

### Local only (the default)

| What | Where it goes | When |
| --- | --- | --- |
| every model request: the system message, the conversation, images, tool definitions and results | llama.cpp's server on 127.0.0.1, on a fresh port with a fresh 32-byte key per launch | always; no key, no network needed |
| a chat turn, its tool calls and the facts learned from it | `SYNTHIA_HOME`, on this disk | unless `/private on` |
| a download of a model file or a llama.cpp build | Hugging Face and GitHub | only from `synthia models install`, after the person says yes to the list it shows |
| a tool call that reaches outside (`fetch_url`, a task for Claude Code or Gemini CLI, a tool from a server in `mcp.toml`) | that service, with the call's arguments | only after a yes for that one call, which shows the arguments whole; an `mcp.toml` server counts as reaching outside unless the person's own `mcp.toml` says otherwise |

No model provider receives anything, and no provider key is read.

### With your own key

With a key set, remote on and a `chat` yes for the provider at its address,
each request that the router sends remote goes to `base_url` over https (or
plain http only to localhost, 127.0.0.1 or [::1]) and holds:

- the system message: the persona, and the facts SYNTHIA has learned about
  the person (learned only from turns of chats that held no private text);
- up to three close turns from other conversations, put before the question
  as reminders;
- the conversation: the person's messages, images, and SYNTHIA's answers;
- the tool definitions, and every tool result of the turn: files read from
  `SYNTHIA_FILE_ROOTS`, passages from folders that are not private, recalled
  turns of chats that held no private text, fetched pages and outside tool
  output the person approved;
- the key, in `Authorization: Bearer` or, for the Messages API, `x-api-key`;
  OpenRouter also gets `HTTP-Referer` and `X-Title`.

Never sent without the `private` yes as well: passages from private folders,
turns of chats that read private text (as a reminder or a recalled turn), and
any later request of a chat that read either. Never sent at all: the key to any address but its own
provider's, another provider's key, anything along a redirect, and the
requests that learn facts, fold old turns into a summary or write the
rewrites of `/deep`, which always go to the local model.

OpenRouter alone is also asked for the key's daily cap (`GET /key`, with the
key), after the first `/remote on` of a chat and by `synthia budget --check`.
A request the router keeps local (a background job, an image or tool the
remote model cannot take, an open circuit, the last 10 of the day's requests,
a rate-limit wait over 5 seconds) never reaches the provider.

### Inside another agent

`synthia mcp serve --host <name>` answers the agent that started it over
standard input and output, on this machine:

| The host calls | It receives | Only when |
| --- | --- | --- |
| `knowledge_search` | passages, with their citations, from the collections listed for it | `collections` lists them in `mcp_hosts.toml` |
| `memory_search` | up to 8 earlier turns, each question and answer cut to 300 characters, with their days | `memory = true` |
| `chat` | SYNTHIA's answer and the files it cited, from a conversation that reads only what the two searches above would show this host | always; with nothing listed it reads only the clock and the calculator |

Private passages and turns of private chats are left out unless the host has
the `private` yes, and a search says how many it left out. A host with no table in
`mcp_hosts.toml` sees nothing at all.

What SYNTHIA returns to a host is in that host's hands. An agent such as
Claude Code, Claude Desktop or Codex sends tool results to its own model
provider as part of its conversation, under its own terms and its own key, so
every passage, turn and answer a host receives should be taken as leaving the
machine. That is why a host sees nothing until the person lists what it may
see, and private text needs a yes given on SYNTHIA's own terminal, never asked
through the host.

The host's requests never reach SYNTHIA's remote provider. `chat` runs on the
local model only, and no tool `synthia mcp serve` offers reaches outside or
changes anything. `synthia install` itself sends
nothing anywhere: it edits the host's config file on this disk, or runs the
host's own `claude mcp add` command.

### What consent does not cover

- **Programs of the person's own.** The host name is the name a host was
  installed under, not proof of who is asking. Any program the person runs
  could start `synthia mcp serve --host claude-code`, and could read
  `SYNTHIA_HOME` directly.
- **A provider's handling.** Once a request reaches a provider, what it keeps
  and for how long is set by that provider's terms for the key.
