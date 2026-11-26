# 0014. Any provider as the brain, with consent before anything leaves

Status: accepted. Supersedes the option [0009](0009-self-contained.md)
rejected, a setting that turns remote on for every chat: it is now allowed,
because it acts only while a recorded yes for that provider stands.

## Context

The remote model was one fixed slot: OpenRouter's free models, reached with
`SYNTHIA_OPENROUTER_API_KEY`. A person with a key from another vendor (OpenAI,
Gemini, DeepSeek, Moonshot, Anthropic) or a model server of their own could not
use it. Each of those vendors serves the OpenAI chat API, which SYNTHIA's
adapter already speaks, so a provider is a base URL, a model and a few limits,
not new code. Anthropic's version of that API drops prompt caching and signed
thinking, so Anthropic also gets an adapter for its own Messages API.

Three facts shaped the design:

- Sending to a provider is the one step that cannot be undone. Once a turn is
  on the provider's side, what it keeps is set by the provider's terms, not by
  SYNTHIA.
- A name is not an address. The person edits `providers.toml` by hand, so the
  provider called `openai` today can point somewhere else tomorrow.
- One shared key variable leaks. With a single remote key, switching the
  remote slot to another provider would send the first vendor's key to the
  second.

Decision 0009 kept the remote "on command": a chat asked for it with
`/remote on`. It rejected a standing setting because a yes in a file turns "on
command" into "always". It also kept a chat that read private text on the
machine with no way to let it out, even for a person who trusts a provider
with exactly that text.

## Options

1. **One switch** such as `SYNTHIA_ALLOW_REMOTE=true`. Simple, but it is a yes
   to whatever provider is selected now or later, at whatever address.
2. **Consent per provider name.** Better, but an edited `base_url` would send
   the conversation to the new address under the old yes.
3. **Ask in the router, before every remote request.** The most precise, but
   the router runs in the daemon, where nobody may be there to answer, and a
   turn makes several requests, so the person would be asked mid-answer.
4. **Recorded consent per receiver and scope, asked at the switch, checked on
   every request.**

## Decision

Option 4.

- **A provider is a record.** Built in: `openrouter` and `anthropic`. Any
  other is a `[providers.<name>]` table in `SYNTHIA_HOME/providers.toml` with
  `base_url`, `model`, `context_window` and optional limits and `dialect`.
  `SYNTHIA_REMOTE` picks the one in the remote slot. `base_url` is https, or
  http only to `localhost`, `127.0.0.1` or `[::1]`.
- **Each provider has its own key**, `SYNTHIA_<NAME>_API_KEY`, kept in the
  system key store by `synthia keys set <provider>` or in `.env`. A provider
  is only ever sent its own key, so a switch never moves a key.
- **A decision names a receiver and a scope.** The receiver is the provider's
  name and `base_url` together. The scope is `chat` (what a chat's requests
  hold) or `private` (passages from private folders and turns of chats that
  read private text). Decisions live in `SYNTHIA_HOME/consent.json`. No
  decision is no.
- **Asked once, at the switch.** `/remote on`, `synthia chat --remote` or
  `SYNTHIA_BRAIN=remote` asks when no yes is recorded, and the answer is saved
  either way. `synthia consent grant`, `revoke` and `list` decide and show
  from the terminal.
- **Checked on every request.** The router reads the decision before any rule
  about the remote's health, budget or rate. A request whose provider has no `chat` yes goes to the local
  model, or fails with the reason; it is never sent out. A revoke counts from
  the next request.
- **`SYNTHIA_BRAIN=remote` is allowed** and starts every chat with remote on.
  It never answers the question itself: after a saved no the chat starts local
  and says so, and with nothing saved the person is asked.
- **Private text needs its own yes.** With `private` and `chat` granted for
  the selected provider, a chat that read private text may still go remote.
  Without them it stays on the machine until `/reset`, as before.
- **Damage is no.** A damaged consent file lets nothing leave, and is
  reported.

## Consequences

- A fresh install sends nothing to any provider: no key, no decision, remote
  off.
- A new vendor that speaks the OpenAI chat API, or Anthropic's Messages API,
  is a table in a file, not a release.
- Moving a provider to a new address, or renaming the selected one, asks
  again. Revoking a name refuses every address it was ever granted for.
- The yes is per provider, not per conversation: once granted, every chat
  with remote on sends its requests there until the person revokes it. That
  is the trade the standing setting makes, and why the question names the
  provider and the address and says how to take it back.
- Consent governs what SYNTHIA sends. It cannot govern what a provider keeps,
  so the question is asked before the first byte, not after.
