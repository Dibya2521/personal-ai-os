# Remote providers

SYNTHIA answers from a model on this machine. A remote provider is optional: a
stronger model at a vendor, reached with the person's own key, used only when
the person turns remote on and has said yes to that provider. This document
describes which providers there are, how to add one, where its key lives, and
what has to happen before a single turn goes to it. What each mode sends, and
to whom, is in [Consent](consent.md#what-leaves-the-machine).

## One remote slot

SYNTHIA talks to at most one remote provider at a time, the one
`SYNTHIA_REMOTE` names (default `openrouter`). Every other turn goes to the
local model. Choosing a provider sends nothing by itself: a turn goes to it
only when all three hold.

1. Its key is set. Without a key the gateway has no remote model at all.
2. Remote is on for the chat: `/remote on` in the chat, `synthia chat
   --remote`, or every chat with `SYNTHIA_BRAIN=remote`.
3. The person said yes to that provider at that address
   ([Consent](consent.md)). With no yes recorded, the turn stays on this
   machine and the chat says why.

## Built-in providers

| Name | Address | Model | Window | Limits | API |
| --- | --- | --- | --- | --- | --- |
| `openrouter` | `https://openrouter.ai/api/v1` | `openrouter/free` | 32,768 tokens | 20 requests a minute; 50 a UTC day until OpenRouter reports the key's own cap | OpenAI chat API with OpenRouter's `reasoning` field |
| `anthropic` | `https://api.anthropic.com` | `claude-opus-5-5` | 1,000,000 tokens | 20 requests a minute, 200 a UTC day | Anthropic Messages API |

`openrouter/free` sends each request to a free model chosen at random, so the
window is the smallest among them, 32,768 tokens in OpenRouter's model list on
2026-09-23. OpenRouter alone also receives two attribution headers,
`HTTP-Referer: https://github.com/Dibya2521/personal-ai-os` and
`X-Title: SYNTHIA`, and alone is asked for the key's daily cap (`GET /key`),
first after the first `/remote on` of a chat and again by
`synthia budget --check`. That question is not a model request and costs no
budget.

Anthropic is reached through its own Messages API, not its OpenAI-compatible
endpoint, because that endpoint drops prompt caching, signed thinking blocks
and the cache counts in the usage. A request is `POST <base_url>/v1/messages`
with the key in `x-api-key` and `anthropic-version: 2026-10-21`. The tools, the
system message and the conversation so far are marked for Anthropic's prompt
cache. `temperature` is never sent, because that API version rejects it, and
the log says so. Thinking cannot be turned off on Claude Opus 5.5, so the
thinking level `off` is sent as the effort `low`; `low`, `medium` and `high`
are sent as they are. A request names at most 64,000 output tokens unless it
sets its own limit.

## Adding a provider

Any provider that speaks the OpenAI chat API (OpenAI, Gemini, DeepSeek,
Moonshot, another OpenRouter model, a server on this machine), or another
Anthropic Messages API address, is one `[providers.<name>]` table in
`SYNTHIA_HOME/providers.toml`:

```toml
[providers.openai]
base_url = "https://api.openai.com/v1"
model = "<model id from the vendor>"
context_window = 32768
tools = true

[providers.my-local]
base_url = "http://127.0.0.1:8080/v1"
model = "<model id the server serves>"
context_window = 8192
```

| Field | Default | Meaning |
| --- | --- | --- |
| `base_url` | required | where requests go: `base_url` + `/chat/completions`, or + `/v1/messages` with `dialect = "anthropic"` |
| `model` | required | the model id the vendor expects |
| `context_window` | required | the model's window in tokens; routing needs it to know what fits |
| `tools` | `false` | the model takes tool calls; a request with tools stays local otherwise |
| `vision` | `false` | the model takes images; a request with images stays local otherwise |
| `requests_per_minute` | `20` | at most this many requests in any 60 seconds |
| `daily_cap` | `200` | at most this many requests per UTC day, a ceiling on what one day can cost on a paid key |
| `dialect` | `openai` | `openai` sends only fields of the OpenAI chat API, so the thinking level is not sent; `openrouter` adds OpenRouter's `reasoning` field; `llama.cpp` adds llama.cpp's `chat_template_kwargs`; `anthropic` speaks the Messages API |
| `reports_daily_cap` | `false` | only for a provider that answers OpenRouter's `GET /key` with the key's cap |

The numbers in the example are placeholders: take `context_window` from the
vendor's page for the model, and the limits from the vendor's terms for the
key.

Every rule is checked when the file is read, and a broken file stops SYNTHIA
with an error naming the file, the table and the field, never a value from it,
which could be a key pasted by mistake:

- A name is 1 to 32 lowercase letters, digits and hyphens, starting with a
  letter or a digit. `openrouter` and `anthropic` are built in and cannot be
  redefined.
- `base_url` is `https://`, or `http://` only to this machine with the host
  written exactly as `localhost`, `127.0.0.1` or `[::1]`, so the key never
  crosses a network unencrypted. It carries no user name, password, query,
  fragment, space or control character, and is at most 2,048 characters.
- A plain-http request to those three hosts always goes direct, even when
  `HTTP_PROXY` or `ALL_PROXY` is set, since a proxy would see its key in clear
  text. Every other request keeps the environment's proxy, which for https
  only tunnels the encrypted connection.
- A number or a switch is written as its TOML type: `"20"`, or `1` for
  `true`, is refused, not converted. Every number is 1 to 2,147,483,647. An
  unknown field is refused.
- The file is at most 64 KiB of UTF-8 (a byte order mark is allowed).

`synthia providers` lists every provider, which one is selected and whether
its key is set, never any part of the key. With the file above:

```text
$ synthia providers
openrouter: https://openrouter.ai/api/v1, model openrouter/free, selected, no key
anthropic: https://api.anthropic.com, model claude-opus-5-5, not selected, no key
openai: https://api.openai.com/v1, model <model id from the vendor>, not selected, no key
my-local: http://127.0.0.1:8080/v1, model <model id the server serves>, not selected, no key
```

A `SYNTHIA_REMOTE` that names no provider is refused with the names there are,
and the command exits with 2.

## Keys

Each provider has its own key variable, `SYNTHIA_<NAME>_API_KEY`, NAME being
the provider's name in capitals with `-` as `_`: `SYNTHIA_OPENROUTER_API_KEY`,
`SYNTHIA_ANTHROPIC_API_KEY`, `SYNTHIA_OPENAI_API_KEY` for `[providers.openai]`,
`SYNTHIA_MY_LOCAL_API_KEY` for `[providers.my-local]`. Names have no capitals
and no `_`, so two providers never share a variable, and a provider is only
ever sent its own key: changing `SYNTHIA_REMOTE` never sends one vendor's key
to another.

A key is read from three places, the first that has it winning:

1. **The system key store**: Windows Credential Manager, the macOS Keychain
   or the Secret Service on Linux, under the service `synthia`, one credential
   per variable.
2. **The environment.**
3. **`.env`** in the folder SYNTHIA is started from.

An empty value counts as unset.

```text
$ synthia keys set openai        # asks "openai key", without echo
$ synthia keys list              # where each provider's key comes from
$ synthia keys remove openai     # delete it from the key store
```

`synthia keys set` refuses a provider `synthia providers` does not list, and a
key that is empty, longer than 1,024 characters, or holds a space, a control
character or a character outside ASCII, which no provider key does. The store
cannot list its own credentials, so `SYNTHIA_HOME/keys.json` records which
variables it holds, names only; with no names there, the store is never
opened, so a person who keeps keys in `.env` never touches it. `synthia keys
list` prints one line per provider, `key store`, `.env or environment` or `no
key`, and a stored key no provider uses gets a line of its own so it can be
removed. A running daemon keeps the keys it started with until
`synthia stop`.

Where a key goes:

- only to its provider's `base_url`, in `Authorization: Bearer` for the OpenAI
  chat API and in `x-api-key` for the Messages API;
- never along a redirect: no request SYNTHIA makes to a model follows one;
- never into a log, a trace or an error: every `SYNTHIA_*_API_KEY` value is
  masked in the logs, a provider's error text has the key removed before it is
  cut to 300 characters, and a recorded test exchange stores no request
  headers;
- never to a program SYNTHIA starts: the local model's server, Python run on
  request, an outside agent and `claude` all start without any `SYNTHIA_*`
  variable.

## Making it the brain

| How | What it does |
| --- | --- |
| `/remote on` in the chat | turns go to the remote provider from the next one; asks for consent first when no yes is saved |
| `/remote off` | every turn stays on this machine again |
| `synthia chat --remote` | starts the chat with remote on, as `/remote on`; asks again even after a saved no |
| `SYNTHIA_BRAIN=remote` | starts every chat with remote on; asks only when nothing is saved, and after a saved no starts local and says so |
| `synthia chat --no-remote` | keeps this chat local whatever `SYNTHIA_BRAIN` says |

`SYNTHIA_BRAIN` is `local` by default. With remote on, a request goes to the
remote provider first, and to the local model for background jobs, for images
or tools the remote model cannot take, while the remote circuit is open, at
the last 10 requests of the day, or when the rate limit would hold it over 5
seconds; [the gateway](gateway.md#routing-local-first-the-remote-only-when-asked)
describes each rule. Learning facts, folding old turns into a summary and the
rewrites of `/deep` always run on the local model.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `SYNTHIA_REMOTE` | `openrouter` | the provider in the remote slot: a built-in name or a table in `providers.toml` |
| `SYNTHIA_BRAIN` | `local` | `remote` starts every chat with remote on, still only with consent |
| `SYNTHIA_<NAME>_API_KEY` | unset | provider `<name>`'s key, when it is not in the key store |
