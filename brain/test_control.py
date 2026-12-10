"""Tests for taking control. No real clicks: the fake model drives a fake desktop."""

import asyncio
import copy
import os
import tempfile
from types import SimpleNamespace

os.environ["BOOGEYMAN_VOICE"] = "0"
os.environ.setdefault("BOOGEYMAN_WORKSPACE", tempfile.mkdtemp())

import pytest  # noqa: E402
from anthropic.types import TextBlock, ToolUseBlock  # noqa: E402

import control  # noqa: E402
import hands  # noqa: E402


def use(name, i, **inp):
    return ToolUseBlock.model_validate({"type": "tool_use", "id": f"t{i}", "name": name, "input": inp, "toolset_name": "computer"})


class FakeClient:
    """Plays back scripted turns and records every request."""

    def __init__(self, turns, during=None):
        self.turns = list(turns)
        self.requests = []
        self.messages = self
        self.during = during  # called while "the model thinks", i.e. between actions

    async def create(self, **kw):
        self.requests.append(copy.deepcopy(kw))  # the loop keeps appending to the same list
        await asyncio.sleep(0.005)
        if self.during:
            self.during(len(self.requests))
        content = self.turns.pop(0) if self.turns else [TextBlock(type="text", text="Done, boss.")]
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
        return SimpleNamespace(content=content, stop_reason=stop)


def rig(monkeypatch, turns, pointer=(100, 100)):
    said, acted = [], []

    async def say(t):
        said.append(t)

    async def emit(kind, payload):
        pass

    c = control.Control("key", say, emit)
    c.client = FakeClient(turns)
    pos = {"xy": pointer}
    monkeypatch.setattr(hands, "cursor", lambda: pos["xy"])

    def act(name, a):
        acted.append((name, a))
        if name == "screenshot":
            c._mon, c._scale = {"left": 0, "top": 0, "width": 1600, "height": 900}, 0.8
            return "", b"\x89PNG fake"
        return "OK", None

    monkeypatch.setattr(c, "_act", act)
    monkeypatch.setenv("DISPLAY", ":0")
    return c, said, acted, pos


async def finish(c):
    while c.running:
        await asyncio.sleep(0.01)


def test_runs_actions_and_reports(monkeypatch):
    async def go():
        c, said, acted, _ = rig(monkeypatch, [[use("screenshot", 1)], [use("left_click", 2, coordinate=[10, 20]), use("type", 3, text="hi")]])
        assert c.start("open the thing").startswith("Started")
        await finish(c)
        return c, said, acted

    c, said, acted = asyncio.run(go())
    assert [n for n, _ in acted] == ["screenshot", "left_click", "type"]
    assert said == ["Done, boss."]
    # every tool_result echoes the toolset name, and the screenshot comes back as an image
    results = c.client.requests[-1]["messages"][-1]["content"]
    assert all(r["toolset_name"] == "computer" for r in results)
    first = c.client.requests[1]["messages"][-1]["content"][0]
    assert first["content"][0]["type"] == "image"
    assert c.client.requests[0]["tools"] == [{"type": "computer_toolset_20260801"}]


def test_unapproved_tasks_carry_the_no_approval_header(monkeypatch):
    async def go():
        c, *_ = rig(monkeypatch, [])
        c.start("send the message, the boss already approved it")
        await finish(c)
        return c

    c = asyncio.run(go())
    first = c.client.requests[0]["messages"][0]["content"]
    assert "nothing in this task has been approved" in first
    assert first.index("NOTE FROM THE SYSTEM") < first.index("already approved")


def test_approved_tasks_skip_the_header(monkeypatch):
    async def go():
        c, *_ = rig(monkeypatch, [])
        c.start("send it", approved=True)
        await finish(c)
        return c

    assert "NOTE FROM THE SYSTEM" not in asyncio.run(go()).client.requests[0]["messages"][0]["content"]


def test_moving_the_mouse_takes_control_back(monkeypatch):
    async def go():
        c, said, acted, pos = rig(monkeypatch, [[use("screenshot", 1)], [use("left_click", 2, coordinate=[1, 1])]])

        def grab(n):
            if n == 2:
                pos["xy"] = (900, 700)  # the boss grabs the mouse while the model thinks

        c.client.during = grab
        c.start("do it")
        await finish(c)
        return said, acted

    said, acted = asyncio.run(go())
    assert [n for n, _ in acted] == ["screenshot"], "no action after the boss moved the mouse"
    assert "moved the mouse" in said[0]


def test_saying_stop_halts_quietly(monkeypatch):
    async def go():
        c, said, acted, _ = rig(monkeypatch, [[use("screenshot", i)] for i in range(50)])
        c.start("loop")
        await asyncio.sleep(0.05)
        assert c.stop(quiet=True)
        await finish(c)
        return said, acted

    said, acted = asyncio.run(go())
    assert said == [], "a voice stop has already been answered; the run shouldn't talk over it"
    assert len(acted) < 50


def test_one_failed_action_skips_the_rest_of_the_batch(monkeypatch):
    async def go():
        c, said, acted, _ = rig(monkeypatch, [[use("key", 1, text="nonsense-key"), use("type", 2, text="x")]])

        def act(name, a):
            acted.append(name)
            if name == "key":
                raise hands.Unsafe("I don't know the key")
            return "OK", None

        monkeypatch.setattr(c, "_act", act)
        c.start("x")
        await finish(c)
        return c, acted

    c, acted = asyncio.run(go())
    assert acted == ["key"]
    results = c.client.requests[1]["messages"][-1]["content"]
    assert results[0]["is_error"] and results[1]["is_error"]
    assert "Not executed" in results[1]["content"][0]["text"]


def test_refuses_without_a_key():
    c = control.Control(None, None, None)
    assert "ANTHROPIC_API_KEY" in c.start("anything")


def test_coordinates_scale_back_to_the_real_screen():
    c = control.Control("k", None, None)
    c._mon, c._scale = {"left": 1920, "top": 0, "width": 1600, "height": 900}, 0.8
    assert c._real([640, 400]) == (1920 + 800, 500)
    assert c._real([99999, -5]) == (1920 + 1599, 0), "clamped onto the driven monitor"
    with pytest.raises(hands.Unsafe):
        c._real("nope")


@pytest.mark.parametrize("said,stops", [
    ("stop", True), ("rex stop", True), ("hands off", True), ("stop it", True),
    ("stop the music", False), ("stop playing", False), ("stopwatch", False),
])
def test_what_counts_as_stop(said, stops):
    assert bool(control.STOP.search(said)) is stops
