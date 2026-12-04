"""[fork-only] skill_graph_mode gate: graph-managed skills must load via skill_load(), not skill_view().

Covers the pre_tool_call hook added in plugins/skill-graph/__init__.py:
- skill_view(<name in graph>)            -> blocked, message points at skill_load
- skill_view(<name not in graph>)        -> passes (bundled / plugin / PS skills)
- skill_view(name, file_path=...)        -> passes (reading a linked reference file)
- skill_load(<any>)                      -> passes and satisfies discovery
- gate off (skill_graph_mode false)      -> skill_view never blocked
- graph lookup error                     -> fail-open, skill_view passes
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

PLUGIN_PATH = Path(__file__).parents[2] / "plugins" / "skill-graph" / "__init__.py"


@pytest.fixture
def sg(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    name = "skill_graph_gate_contract"
    spec = importlib.util.spec_from_file_location(name, PLUGIN_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    module._init_db(conn)
    module._migrate_db(conn)
    conn.execute(
        "INSERT INTO skill_nodes (name, description, tags, scenes) VALUES (?, ?, ?, ?)",
        ("in-graph", "a graph-managed skill", "[]", "[]"),
    )
    # The hook's _skill_in_graph() opens its own connection; point it at the fixture DB.
    monkeypatch.setattr(module, "_get_conn", lambda: conn)
    yield module, conn
    conn.close()


class _Ctx:
    """Minimal plugin context: records hooks and tool registrations."""

    def __init__(self):
        self.hooks: dict[str, list] = {}
        self.tools: list = []
        self.prompt_sections: list = []

    def register_hook(self, event, fn):
        self.hooks.setdefault(event, []).append(fn)

    def register_tool(self, *a, **kw):
        self.tools.append((a, kw))

    def register_command(self, *a, **kw):
        pass

    def register_system_prompt_section(self, *a, **kw):
        self.prompt_sections.append((a, kw))


def _pre_tool_hook(sg_module, *, graph_mode: bool):
    """register() the plugin against a fake ctx and return its pre_tool_call hook.

    The hook resolves skill_graph_mode once, at register() time, via the module-level
    ``_skill_graph_mode_enabled``; patch that before registering so the closure captures
    the mode under test.
    """
    sg_module._skill_graph_mode_enabled = lambda: graph_mode
    ctx = _Ctx()
    sg_module.register(ctx)
    hooks = ctx.hooks.get("pre_tool_call", [])
    assert len(hooks) == 1, f"expected exactly one pre_tool_call hook, got {len(hooks)}"
    return hooks[0]


def test_graph_managed_skill_view_is_blocked(sg):
    m, _ = sg
    hook = _pre_tool_hook(m, graph_mode=True)
    out = hook("skill_view", {"name": "in-graph"})
    assert isinstance(out, dict) and out.get("action") == "block"
    assert "skill_load('in-graph')" in out["message"]
    assert "skill_graph_mode" in out["message"]


def test_non_graph_skill_view_passes(sg):
    m, _ = sg
    hook = _pre_tool_hook(m, graph_mode=True)
    assert hook("skill_view", {"name": "not-in-graph"}) is None


def test_skill_view_with_file_path_passes(sg):
    m, _ = sg
    hook = _pre_tool_hook(m, graph_mode=True)
    # Reading a linked reference of a graph skill is the normal post-load step.
    assert hook("skill_view", {"name": "in-graph", "file_path": "references/api.md"}) is None


def test_skill_load_passes_and_satisfies_discovery(sg):
    m, _ = sg
    hook = _pre_tool_hook(m, graph_mode=True)
    assert hook("skill_load", {"name": "in-graph"}) is None
    # After skill_load, the pre-existing search_files gate must also be satisfied.
    assert hook("search_files", {"pattern": "x"}) is None


def test_gate_off_never_blocks_skill_view(sg):
    m, _ = sg
    hook = _pre_tool_hook(m, graph_mode=False)
    assert hook("skill_view", {"name": "in-graph"}) is None


def test_graph_lookup_error_fails_open(sg, monkeypatch):
    m, _ = sg
    hook = _pre_tool_hook(m, graph_mode=True)

    def boom():
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(m, "_get_conn", boom)
    assert hook("skill_view", {"name": "in-graph"}) is None


def test_skill_in_graph_direct(sg):
    m, _ = sg
    assert m._skill_in_graph("in-graph") is True
    assert m._skill_in_graph("nope") is False


def test_malformed_args_do_not_raise(sg):
    m, _ = sg
    hook = _pre_tool_hook(m, graph_mode=True)
    assert hook("skill_view", None) is None
    assert hook("skill_view", {"name": ""}) is None
    assert hook("skill_view", {"name": 123}) is None  # non-str name coerced, not in graph
