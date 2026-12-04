"""CLI per-turn compression config sync must not fight a GatewayAgent's status view.

``CLIChatTurnMixin._sync_compression_config_with_config`` hot-reloads compression
settings into ``agent.context_compressor`` every turn. With ``GatewayAgent`` that
attribute is ``_CompressorView`` — a read-only view of the gateway process's
compressor — which lacks the real compressor's coercion helpers. Before the fix
the sync raised ``AttributeError: '_CompressorView' object has no attribute
'_coerce_threshold_tokens_cap'`` on every turn (a traceback per turn in errors.log)
and never cached the signature, so it retried forever.
"""

from __future__ import annotations

from types import SimpleNamespace

from agent.context_compressor import ContextCompressor
from hermes_cli.gateway_agent import _CompressorView
from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin

import hermes_cli.config_effective as ce
import agent.compression_live_config as clc


class _CLI(CLIChatTurnMixin):
    pass


def _patch(monkeypatch, cfg):
    calls: list = []
    monkeypatch.setattr(ce, "load_user_config_effective", lambda **kw: cfg)
    monkeypatch.setattr(clc, "apply_live_compression_config", lambda agent, c: calls.append(agent))
    return calls


def test_gateway_view_is_skipped_once_and_signature_cached(monkeypatch):
    calls = _patch(monkeypatch, {"compression": {"threshold": 0.8}})
    agent = SimpleNamespace(context_compressor=_CompressorView(), model="m", provider="p")
    cli = _CLI()
    cli._sync_compression_config_with_config(agent)
    cli._sync_compression_config_with_config(agent)
    assert calls == []  # never applied to a view
    assert cli._compression_config_seen is not None  # cached → no retry next turn
    assert cli._compression_config_seen_agent is agent


def test_real_compressor_still_gets_live_sync(monkeypatch):
    calls = _patch(monkeypatch, {"compression": {"threshold": 0.8}})
    cc = ContextCompressor(model="glm-5.4", provider="zai")
    agent = SimpleNamespace(context_compressor=cc, model="glm-5.4", provider="zai")
    cli = _CLI()
    cli._sync_compression_config_with_config(agent)
    assert calls == [agent]  # unchanged path for the classic CLI


def test_real_compressor_unchanged_config_is_noop(monkeypatch):
    calls = _patch(monkeypatch, {"compression": {"threshold": 0.8}})
    cc = ContextCompressor(model="glm-5.4", provider="zai")
    agent = SimpleNamespace(context_compressor=cc, model="glm-5.4", provider="zai")
    cli = _CLI()
    cli._sync_compression_config_with_config(agent)
    cli._sync_compression_config_with_config(agent)
    assert calls == [agent]


def test_agent_without_compressor_attribute_is_skipped(monkeypatch):
    calls = _patch(monkeypatch, {"compression": {"threshold": 0.8}})
    agent = SimpleNamespace(model="m", provider="p")  # no context_compressor at all
    cli = _CLI()
    cli._sync_compression_config_with_config(agent)
    assert calls == []


def test_regression_live_apply_on_view_raises(monkeypatch):
    """The exact failure the fix guards against — documents why the guard exists."""
    import pytest

    monkeypatch.undo()
    view = _CompressorView()
    agent = SimpleNamespace(context_compressor=view, model="m", provider="p")
    with pytest.raises(AttributeError, match="_coerce_threshold_tokens_cap"):
        clc.apply_live_compression_config(agent, {"compression": {"threshold": 0.8}})
