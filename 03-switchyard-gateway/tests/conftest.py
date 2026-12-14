from __future__ import annotations

import pytest

from switchyard.clock import VirtualClock
from switchyard.config import load_config
from switchyard.gateway import Gateway
from switchyard.providers import MockProvider
from switchyard.types import ChatMessage, ChatRequest

ACME = "sk-demo-acme"
GLOBEX = "sk-demo-globex"
INITECH = "sk-demo-initech"


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock()


@pytest.fixture
def config():
    return load_config(env={})


@pytest.fixture
def providers(clock):
    return {"alpha": MockProvider("alpha", clock, seed=1), "beta": MockProvider("beta", clock, seed=2)}


@pytest.fixture
def gateway(config, clock, providers) -> Gateway:
    return Gateway(config, clock=clock, providers=providers)


def ask(text: str, route: str = "auto", **kwargs) -> ChatRequest:
    return ChatRequest(model=route, messages=[ChatMessage(role="user", content=text)], **kwargs)
