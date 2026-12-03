"""Choose, for each request, between the local model and the remote one.

Local comes first: a request goes to the remote model only when it asks for
it with ``use_remote``, so SYNTHIA keeps working, and keeps conversations on
the machine, whatever happens to the remote service. A request made while its
chat holds private text (:mod:`synthia.gateway.confinement`) goes local unless
the person let private text go to the provider, and one asking for a remote
provider the person has not consented to (:mod:`synthia.kernel.consent`) goes
local too. A request that may not leave
the machine is never sent out, even when no local model can serve it: it fails
with the reason instead.

A request that asks for the remote model gets it first, because the free
remote models are far stronger than a small local one. It goes local instead
when the first of these holds:

1. it is a background job, since the daily remote budget is kept for talking;
2. it needs images or tools the remote model cannot take;
3. the remote circuit is open, so the answer starts at once instead of after
   a timeout;
4. the remote budget is down to the reserve, which is kept for requests only
   the remote can serve;
5. the remote rate limit would hold the request longer than ``max_wait_s``.

Each of these rules sends a request local only if a local model exists, is
ready, and can serve it: a local server still loading its model is treated as
absent. With none, the remote is used while it has any budget at all.

If the remote fails before its first chunk, the request is sent local once.
After output has started nothing can switch, since those words are already on
screen or spoken. Every decision is published as a :class:`RouteDecided`.

A request asking for ``auto`` reasoning gets its level here, after the model
is chosen, so every caller has it decided the same way. A request going
remote also gets its thinking capped in tokens, from the remote's measured
speed, since the remote cannot be told to stop thinking once it has started.
"""

from __future__ import annotations

import logging
from contextlib import aclosing
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from synthia.gateway.circuit import CircuitBreakerModel, CircuitState
from synthia.gateway.confinement import confined, saw_screen
from synthia.gateway.errors import (
    GatewayError,
    LocalUnavailableError,
    RemoteUnavailableError,
)
from synthia.gateway.metered import MeteredModel
from synthia.gateway.providers import REMOTE_KEY_HINT
from synthia.gateway.reasoning import limit, resolve
from synthia.gateway.retry import RetryingModel
from synthia.gateway.types import ModelInfo, Reasoning
from synthia.kernel.bus import Event
from synthia.kernel.consent import Provider, Scope

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from synthia.gateway.budget import BudgetLedger
    from synthia.gateway.circuit import CircuitBreaker
    from synthia.gateway.protocol import ChatModel
    from synthia.gateway.ratelimit import SlidingWindowLimiter
    from synthia.gateway.retry import RetryPolicy
    from synthia.gateway.types import ChatChunk, ChatRequest

logger = logging.getLogger(__name__)

DEFAULT_MAX_WAIT_S = 5.0
# Requests kept back for what only the remote can serve, once chat has gone
# local. A count, not a share of the cap: the demand it covers (images or
# tools the local model cannot take) does not grow when the cap does.
DEFAULT_RESERVE = 10
ROUTER_ID = "auto"
HOLDS_PRIVATE_TEXT = "this chat holds private text, so it cannot leave this machine"
NO_CONSENT = (
    "{provider} has no consent to receive this chat, so it stays on this machine "
    "(/remote on asks, or synthia consent grant {provider})"
)
NO_SCREEN_CONSENT = (
    "this chat holds an image of the screen and {provider} has no consent to "
    "receive one, so it stays on this machine "
    "(synthia consent grant {provider} --screen)"
)


class Route(StrEnum):
    """Where a request is sent."""

    REMOTE = "remote"
    LOCAL = "local"


class RouteReason(StrEnum):
    """Why a request was sent where it was."""

    LOCAL_FIRST = "local first"
    CONFINED = "chat holds private text"
    NO_CONSENT = "remote provider has no consent"
    NO_SCREEN_CONSENT = "remote provider has no consent for screen images"
    REMOTE_ASKED = "remote asked for"
    BACKGROUND = "background job"
    CAPABILITY = "remote cannot serve this request"
    CIRCUIT_OPEN = "remote circuit open"
    LOW_BUDGET = "remote budget at the reserve"
    RATE_LIMITED = "remote rate limit would wait too long"
    NO_LOCAL = "local preferred, but no local model can serve this request"
    FALLBACK = "remote failed before answering"


@dataclass(frozen=True, slots=True, kw_only=True)
class RouteDecided(Event):
    """A request was routed; ``model`` is the id of the model chosen.

    ``reasoning`` is the level sent, never ``AUTO``; ``None`` when the request
    set none.
    """

    route: Route
    reason: RouteReason
    model: str
    reasoning: Reasoning | None = None


@dataclass(frozen=True, slots=True)
class RemoteHealth:
    """The remote provider's guards, read by the router to judge it.

    Raises:
        ValueError: If ``reserve`` or ``max_wait_s`` is negative.
    """

    provider: str
    ledger: BudgetLedger
    limiter: SlidingWindowLimiter
    breaker: CircuitBreaker
    reserve: int = DEFAULT_RESERVE
    max_wait_s: float = DEFAULT_MAX_WAIT_S

    def __post_init__(self) -> None:
        if self.reserve < 0 or self.max_wait_s < 0:
            message = "reserve and max_wait_s cannot be negative"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Remote:
    """The remote model, already guarded, with the guards the router reads.

    ``allows`` says whether the person consents to ``scope`` going to
    ``receiver``, asked again for every request, so a revoke takes effect on
    the next one.
    """

    model: ChatModel
    health: RemoteHealth
    allows: Callable[[Scope], bool]
    receiver: Provider


def guard_remote(
    model: ChatModel, health: RemoteHealth, policy: RetryPolicy | None = None
) -> ChatModel:
    """Wrap a remote adapter in retry, circuit breaker and metering, in that order.

    Metering is innermost so every attempt is counted, and the circuit sits
    inside the retry so every failed attempt is evidence against the provider.
    """
    metered = MeteredModel(model, health.provider, health.ledger, health.limiter)
    return RetryingModel(CircuitBreakerModel(metered, health.breaker), policy)


def _held_by_consent(
    request: ChatRequest, remote: Remote
) -> tuple[RouteReason, str] | None:
    """Why the person's consent keeps ``request`` from ``remote``, or ``None``."""
    provider = remote.receiver.name
    if not remote.allows(Scope.CHAT):
        return RouteReason.NO_CONSENT, NO_CONSENT.format(provider=provider)
    if (request.has_screen or saw_screen()) and not remote.allows(Scope.SCREEN):
        why = NO_SCREEN_CONSENT.format(provider=provider)
        return RouteReason.NO_SCREEN_CONSENT, why
    return None


def can_serve(info: ModelInfo, request: ChatRequest) -> bool:
    """Return whether a model with ``info`` can take ``request`` at all."""
    return (info.vision or not request.has_images) and (info.tools or not request.tools)


async def _discard(_: Event) -> None:
    return None


def _always() -> bool:
    return True


async def _unmeasured() -> float | None:
    return None


class Router:
    """A :class:`~synthia.gateway.protocol.ChatModel` that picks a model per request."""

    def __init__(
        self,
        local: ChatModel | None,
        remote: Remote | None = None,
        publish: Callable[[Event], Awaitable[None]] = _discard,
        local_ready: Callable[[], bool] = _always,
        *,
        remote_speed: Callable[[], Awaitable[float | None]] = _unmeasured,
    ) -> None:
        """Route between ``local`` and ``remote``; either may be missing.

        ``remote_speed`` returns the remote's measured tokens per second, or
        ``None`` when nothing has been measured yet.

        Raises:
            ValueError: If both models are missing.
        """
        if local is None and remote is None:
            message = "a router needs a local model, a remote one, or both"
            raise ValueError(message)
        self._local = local
        self._remote = remote
        self._local_ready = local_ready
        self._publish = publish
        self._remote_speed = remote_speed

    @property
    def remote(self) -> Remote | None:
        """Return the remote model and its guards, or ``None`` without one."""
        return self._remote

    @property
    def has_local(self) -> bool:
        """Return whether a model on this machine stands behind the router."""
        return self._local is not None

    @property
    def can_keep_private(self) -> bool:
        """Return whether a chat can go on, tools and all, once it reads private text.

        True when a local model that takes tools stands behind the router, or
        when the person let private text go to the remote provider.
        """
        local = self._local is not None and self._local.info.tools
        return local or self.private_may_leave

    @property
    def private_may_leave(self) -> bool:
        """Return whether the person let private text go to the remote provider."""
        remote = self._remote
        return (
            remote is not None
            and remote.allows(Scope.CHAT)
            and remote.allows(Scope.PRIVATE)
        )

    @property
    def info(self) -> ModelInfo:
        """Return what a request sent here may use: the union of both models."""
        remote = None if self._remote is None else self._remote.model
        models = [m.info for m in (self._local, remote) if m is not None]
        return ModelInfo(
            ROUTER_ID,
            min(m.context_window for m in models),
            vision=any(m.vision for m in models),
            tools=any(m.tools for m in models),
        )

    async def decide(
        self, request: ChatRequest, *, background: bool = False
    ) -> tuple[Route, RouteReason]:
        """Return where ``request`` would be sent now, and why."""
        route, reason, _ = await self._choose(request, background=background)
        return route, reason

    async def stream(
        self, request: ChatRequest, *, background: bool = False
    ) -> AsyncGenerator[ChatChunk]:
        """Yield the answer from the model the rules choose.

        Raises:
            LocalUnavailableError: If the request may not leave the machine and
                no local model can serve it.
            RemoteUnavailableError: If the request asks for the remote model
                and none is configured.
            GatewayError: What the chosen model raised, when there was no
                fallback: output had started, or no local model could serve.
        """
        route, reason, model = await self._choose(request, background=background)
        request = resolve(request)
        if route is Route.REMOTE:
            request = limit(request, await self._remote_speed())
        await self._announce(route, reason, model, request)
        if route is Route.LOCAL:
            async with aclosing(model.stream(request)) as chunks:
                async for chunk in chunks:
                    yield chunk
            return
        started = False
        try:
            async with aclosing(model.stream(request)) as chunks:
                async for chunk in chunks:
                    started = started or chunk.answers
                    yield chunk
        except GatewayError as error:
            local = self._local_for(request)
            if started or local is None:
                raise
            logger.warning(
                "remote failed before answering; sending local",
                extra={"error": type(error).__name__},
            )
        else:
            return
        await self._announce(Route.LOCAL, RouteReason.FALLBACK, local, request)
        async with aclosing(local.stream(request)) as chunks:
            async for chunk in chunks:
                yield chunk

    async def _choose(
        self, request: ChatRequest, *, background: bool
    ) -> tuple[Route, RouteReason, ChatModel]:
        if confined() and not self.private_may_leave:
            local = self._local_only(request, HOLDS_PRIVATE_TEXT)
            return Route.LOCAL, RouteReason.CONFINED, local
        if not request.use_remote:
            return Route.LOCAL, RouteReason.LOCAL_FIRST, self._local_only(request)
        remote = self._remote
        if remote is None:
            message = f"no remote model is configured: {REMOTE_KEY_HINT} to ask one"
            raise RemoteUnavailableError(message)
        held = _held_by_consent(request, remote)
        if held is not None:
            reason, why = held
            return Route.LOCAL, reason, self._local_only(request, why)
        reason = await self._reason_for_local(request, remote, background=background)
        if reason is None:
            return Route.REMOTE, RouteReason.REMOTE_ASKED, remote.model
        local = self._local_for(request)
        if local is not None:
            return Route.LOCAL, reason, local
        return Route.REMOTE, RouteReason.NO_LOCAL, remote.model

    def _local_only(self, request: ChatRequest, held: str | None = None) -> ChatModel:
        """Return the local model; ``held`` says why the request may not leave."""
        # Readiness is not checked: a starting local model is waited for,
        # since sending the request out instead is not allowed.
        local = self._local
        if local is None:
            install = "install one with `synthia models install`"
            message = (
                f"{held}, and no local model is installed: {install}"
                if held
                else f"no local model is installed: {install}, "
                "or ask for the remote model"
            )
            raise LocalUnavailableError(message)
        if not can_serve(local.info, request):
            needs = "images" if request.has_images else "tools"
            message = (
                f"{held}, and the local model cannot take {needs}"
                if held
                else f"the local model cannot take {needs}: ask for the remote "
                "model to send this request off the machine"
            )
            raise LocalUnavailableError(message)
        return local

    def _local_for(self, request: ChatRequest) -> ChatModel | None:
        local = self._local
        if (
            local is None
            or not self._local_ready()
            or not can_serve(local.info, request)
        ):
            return None
        return local

    async def _reason_for_local(
        self, request: ChatRequest, remote: Remote, *, background: bool
    ) -> RouteReason | None:
        health = remote.health
        if background:
            return RouteReason.BACKGROUND
        if not can_serve(remote.model.info, request):
            return RouteReason.CAPABILITY
        if health.breaker.state is CircuitState.OPEN:
            return RouteReason.CIRCUIT_OPEN
        status = await health.ledger.status(health.provider)
        if status.remaining <= health.reserve:
            return RouteReason.LOW_BUDGET
        if health.limiter.delay() > health.max_wait_s:
            return RouteReason.RATE_LIMITED
        return None

    async def _announce(
        self, route: Route, reason: RouteReason, model: ChatModel, request: ChatRequest
    ) -> None:
        decided = RouteDecided(
            route=route,
            reason=reason,
            model=model.info.id,
            reasoning=request.reasoning,
        )
        logger.info(
            "routed",
            extra={
                "route": route,
                "reason": reason,
                "model": decided.model,
                "reasoning": decided.reasoning,
            },
        )
        await self._publish(decided)
