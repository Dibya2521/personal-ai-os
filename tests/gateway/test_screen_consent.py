from dataclasses import replace
from pathlib import Path

import pytest

from synthia.gateway.errors import LocalUnavailableError
from synthia.gateway.protocol import collect
from synthia.gateway.router import Remote, Route, Router, RouteReason
from synthia.gateway.types import ChatRequest, ImagePart, Message
from synthia.kernel.consent import Scope
from tests.consenting import OPENROUTER, consented
from tests.gateway.test_router import LOCAL, REMOTE, Fake, Setup

SEEING_REMOTE = replace(REMOTE, vision=True)
PNG = b"\x89PNG\r\n\x1a\nnot decoded here"


def _asking(*, screen: bool) -> ChatRequest:
    image = ImagePart(PNG, "image/png", screen=screen)
    return ChatRequest((Message.user("what is on it?", image),), use_remote=True)


class Grants:
    """Consent to the scopes it holds, changeable between requests."""

    def __init__(self, *scopes: Scope) -> None:
        self.scopes = set(scopes)

    def __call__(self, scope: Scope) -> bool:
        return scope in self.scopes


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def _router(
    setup: Setup, remote: Fake, grants: Grants, *, local: bool = True
) -> Router:
    return Router(
        Fake(LOCAL) if local else None,
        Remote(remote, setup.health, grants, OPENROUTER),
        setup.publish,
    )


async def test_a_screen_image_stays_local_with_chat_consent_alone(setup: Setup) -> None:
    remote = Fake(SEEING_REMOTE)

    answer = await collect(
        _router(setup, remote, Grants(Scope.CHAT)).stream(_asking(screen=True))
    )

    assert answer.text == LOCAL.id
    assert remote.calls == 0
    assert setup.routes() == [(Route.LOCAL, RouteReason.NO_SCREEN_CONSENT, LOCAL.id)]


async def test_screen_consent_lets_a_screen_image_go(setup: Setup) -> None:
    remote = Fake(SEEING_REMOTE)

    answer = await collect(
        _router(setup, remote, Grants(Scope.CHAT, Scope.SCREEN)).stream(
            _asking(screen=True)
        )
    )

    assert answer.text == SEEING_REMOTE.id
    assert remote.requests[0].has_screen


async def test_an_image_that_is_not_the_screen_needs_only_chat_consent(
    setup: Setup,
) -> None:
    remote = Fake(SEEING_REMOTE)

    answer = await collect(
        _router(setup, remote, Grants(Scope.CHAT)).stream(_asking(screen=False))
    )

    assert answer.text == SEEING_REMOTE.id


async def test_screen_consent_without_chat_consent_sends_nothing(setup: Setup) -> None:
    remote = Fake(SEEING_REMOTE)

    await collect(
        _router(setup, remote, Grants(Scope.SCREEN)).stream(_asking(screen=True))
    )

    assert remote.calls == 0
    assert setup.routes()[0][1] is RouteReason.NO_CONSENT


async def test_no_local_model_fails_rather_than_send_the_screen_and_says_how(
    setup: Setup,
) -> None:
    remote = Fake(SEEING_REMOTE)
    router = _router(setup, remote, Grants(Scope.CHAT), local=False)

    with pytest.raises(
        LocalUnavailableError, match=r"consent grant openrouter --screen"
    ):
        await collect(router.stream(_asking(screen=True)))
    assert remote.calls == 0


async def test_a_screen_image_earlier_in_the_chat_still_holds_it_local(
    setup: Setup,
) -> None:
    remote, grants = Fake(SEEING_REMOTE), Grants(Scope.CHAT, Scope.SCREEN)
    router = _router(setup, remote, grants)
    earlier = _asking(screen=True).messages
    later = ChatRequest(
        (*earlier, Message.assistant("a code editor"), Message.user("and now?")),
        use_remote=True,
    )

    await collect(router.stream(later))
    grants.scopes.discard(Scope.SCREEN)
    await collect(router.stream(later))

    assert remote.calls == 1
    assert [route for route, _, _ in setup.routes()] == [Route.REMOTE, Route.LOCAL]


def test_chat_consent_alone_is_what_remote_on_records() -> None:
    assert consented(Scope.CHAT)
    assert not consented(Scope.SCREEN)
