"""Voice pipeline tests with fake mic, speaker, STT and TTS (no hardware, no network)."""

import os
import tempfile
import time

os.environ["BOOGEYMAN_VOICE"] = "0"
for _k in ("ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY", "GROQ_API_KEY", "GROK_API_KEY", "LLM_API_KEY"):
    os.environ[_k] = ""
os.environ.setdefault("BOOGEYMAN_DATA", tempfile.mkdtemp())

import asyncio

import httpx
import numpy as np
import pytest

import wake
from audio import FRAME, Segmenter
from elevenlabs import ElevenLabs
from reply import fallback
from voice import VoiceLoop


def tmp_memory():
    import tempfile
    from pathlib import Path

    from pathlib import Path
    from memory import Memory

    return Memory(Path(tempfile.mkdtemp()) / "memory.json")

rng = np.random.default_rng(0)


def silence(n):
    return [(rng.normal(0, 30, FRAME)).astype(np.int16) for _ in range(n)]


def speech(n):
    t = np.arange(FRAME)
    return [(np.sin(t * 0.2 + i) * 6000 + rng.normal(0, 500, FRAME)).astype(np.int16) for i in range(n)]


def test_segmenter_finds_one_utterance():
    seg = Segmenter()
    frames = silence(40) + speech(30) + silence(40)
    outs = [o for f in frames if (o := seg.feed(f)) is not None]
    assert len(outs) == 1
    # ~900 ms of speech + preroll + trailing silence
    assert 0.9 < len(outs[0]) / 16000 < 2.5


def test_segmenter_ignores_clicks():
    seg = Segmenter()
    frames = silence(40) + speech(4) + silence(40)
    assert all(seg.feed(f) is None for f in frames)


def test_fallback_greets():
    assert "boss" in fallback("Hello").lower()


class FakeMic:
    def __init__(self, frames):
        self.frames = list(frames)

    async def read(self):
        if not self.frames:
            await asyncio.sleep(3600)
        await asyncio.sleep(0)
        return self.frames.pop(0)

    def drain(self):
        pass


class FakeSpeaker:
    def __init__(self):
        self.samples = 0

    def write(self, pcm):
        self.samples += len(pcm)


@pytest.fixture
def no_wake(monkeypatch):
    """Turn the wake word off for a test.

    The tests that use this are about the mechanics of a turn - hearing, replying, speaking,
    being interrupted and resuming. The wake word answers a separate question, which is whether
    a turn should happen at all, and it is on by default. Mixing the two would mean every one of
    these had to say "rex" first to test something the wake word has nothing to do with.
    """
    monkeypatch.setattr(wake, "ON", False)


def test_voice_loop_hello_turn(no_wake):
    events = []

    async def emit(t, p):
        events.append((t, p))

    async def transcribe(wav: bytes) -> str:
        assert wav[:4] == b"RIFF"
        return "Hello."

    async def tts(text: str):
        for _ in range(5):
            yield (np.sin(np.arange(2400) * 0.05) * 8000).astype(np.int16).tobytes()

    async def reply(text: str) -> str:
        return fallback(text)

    speaker = FakeSpeaker()
    loop = VoiceLoop(emit, FakeMic(silence(40) + speech(30) + silence(40)), speaker, transcribe, tts, reply)

    async def go():
        task = asyncio.create_task(loop.run())
        for _ in range(400):
            await asyncio.sleep(0.01)
            if any(t == "voice.reply" for t, _ in events) and events[-1] == ("voice.state", {"state": "listening"}):
                break
        task.cancel()

    asyncio.run(go())

    states = [p["state"] for t, p in events if t == "voice.state"]
    assert states[:2] == ["listening", "hearing"]
    assert ["transcribing", "thinking", "speaking", "listening"] == states[2:6]
    assert ("voice.transcript", {"text": "Hello."}) in events
    assert any(t == "voice.reply" and "boss" in p["text"].lower() for t, p in events)
    assert speaker.samples == 5 * 2400
    voice_levels = [p["level"] for t, p in events if t == "voice.level" and p["source"] == "voice"]
    assert max(voice_levels) > 0.3 and voice_levels[-1] == 0.0


def test_saturated_mic_is_reported():
    """A mic so hot the empty room clips can never clear the speech threshold: say so."""
    events = []

    async def emit(t, p):
        events.append((t, p))

    async def nothing(*a):
        return ""

    roar = [(rng.normal(0, 13000, FRAME)).clip(-32768, 32767).astype(np.int16) for _ in range(40)]

    async def go(frames):
        events.clear()
        loop = VoiceLoop(emit, FakeMic(frames), FakeSpeaker(), nothing, None, nothing)
        task = asyncio.create_task(loop.run())
        for _ in range(100):
            await asyncio.sleep(0)
        task.cancel()
        return [p for t, p in events if t == "voice.state" and p["state"] == "error"]

    errors = asyncio.run(go(roar))
    assert errors and "volume too high" in errors[0]["detail"]
    assert asyncio.run(go(silence(40))) == []


def test_elevenlabs_requests():
    seen = {}

    def handler(request: httpx.Request):
        seen[request.url.path] = request
        if request.url.path == "/v1/speech-to-text":
            return httpx.Response(200, json={"text": " Hello there. "})
        return httpx.Response(200, content=b"\x01\x00" * 3000)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    el = ElevenLabs("k", "voice123", "eleven_flash_v2_5", "scribe_v2", client=client)

    async def go():
        text = await el.transcribe(b"RIFF....")
        audio = b"".join([c async for c in el.speak("hi")])
        return text, audio

    text, audio = asyncio.run(go())
    assert text == "Hello there."
    assert len(audio) == 6000
    stt = seen["/v1/speech-to-text"]
    assert stt.headers["xi-api-key"] == "k"
    assert b"scribe_v2" in stt.content
    tts = seen["/v1/text-to-speech/voice123/stream"]
    assert tts.url.params["output_format"] == "pcm_24000"


def test_groq_reply_and_errors():
    import json

    from reply import Replier

    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        body = json.loads(request.content)
        if body["messages"][-1]["content"] == "limit":
            return httpx.Response(429, json={"error": "rate"})
        return httpx.Response(200, json={"choices": [{"message": {"content": " Hey, boss. "}}]})

    r = Replier(
        "auto", None, groq_key="gsk_test", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)), memory=tmp_memory()
    )
    assert r.provider == "groq" and r.model == "openai/gpt-oss-120b"
    assert asyncio.run(r.reply("hello")) == "Hey, boss."
    req = calls[0]
    assert str(req.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer gsk_test"
    body = json.loads(req.content)
    assert body["messages"][0]["role"] == "system" and body["reasoning_effort"] == "low"
    # Rate limit gives a spoken message and doesn't poison history.
    assert "limit" in asyncio.run(r.reply("limit")).lower()
    assert len(r.history) == 2


def test_provider_resolution():
    from reply import resolve_provider

    assert resolve_provider("auto", None, None, None) == "none"
    assert resolve_provider("auto", "a", "g", None) == "anthropic"
    assert resolve_provider("auto", None, "g", None) == "groq"
    assert resolve_provider("groq", None, None, None) == "none"



def test_tool_loop_remembers_and_persists():
    import json

    from pathlib import Path
    from memory import Memory
    from reply import Replier

    mem = tmp_memory()
    pushed = []

    async def on_memory():
        pushed.append(len(mem.facts))

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        assert any(t["function"]["name"] == "remember" for t in body["tools"])
        if body["messages"][-1]["role"] == "user":
            # First round: the model decides to save a fact.
            call = {"id": "c1", "type": "function", "function": {"name": "remember", "arguments": json.dumps({"fact": "The boss loves jollof."})}}
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": [call]}}]})
        assert body["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": body["messages"][-1]["content"]}
        return httpx.Response(200, json={"choices": [{"message": {"content": "Noted, boss."}}]})

    r = Replier("groq", None, groq_key="k", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)), memory=mem, on_memory=on_memory)
    assert asyncio.run(r.reply("Remember I love jollof")) == "Noted, boss."
    assert [f["text"] for f in mem.facts] == ["The boss loves jollof."]
    assert pushed == [1]
    # Survives a restart, and lands in the next system prompt.
    again = Memory(mem.path)
    assert again.facts[0]["text"] == "The boss loves jollof." and again.history[-1]["content"] == "Noted, boss."
    r2 = Replier("groq", None, groq_key="k", memory=again)
    assert "The boss loves jollof." in r2.system_prompt() and "Ghanaian Pidgin" in r2.system_prompt()
    assert again.forget("jollof") and not Memory(mem.path).facts


def test_spectrum_finds_the_tone():
    from audio import spectrum

    t = np.arange(1024) / 24000
    bands = spectrum((np.sin(2 * np.pi * 1000 * t) * 12000).astype(np.int16), 24000)
    assert len(bands) == 24 and max(bands) > 0.6
    peak = bands.index(max(bands))
    assert bands[0] < 0.3 and 8 < peak < 20  # 1 kHz sits in the middle of an 80 Hz..8 kHz log scale


def test_shutdown_commands():
    from commands import Commands

    now = [0.0]
    c = Commands(clock=lambda: now[0])
    # Plain request asks first; yes confirms.
    ask, action = c.handle("Shut down.")
    assert action is None and "?" in ask
    say, action = c.handle("Yes")
    assert action == "shutdown" and "care" in say.lower()
    # "now" skips the question.
    assert c.handle("Shut down now")[1] == "shutdown"
    assert c.handle("Boogeyman, turn yourself off immediately!")[1] == "shutdown"
    # "no" cancels.
    c.handle("Can you shut down?")
    assert c.handle("No, stay")[1] is None and c.pending_since is None
    # A late yes doesn't count.
    c.handle("shutdown")
    now[0] += 31
    assert c.handle("yes") is None
    # The computer isn't ours to switch off (yet).
    say, action = c.handle("shut down the computer")
    assert action is None and "computer" in say.lower()
    # Ordinary talk isn't a command.
    assert c.handle("what was the shutdown rate of factories in Ghana last year") is None
    assert c.handle("tell me a joke") is None
    assert c.pending_since is None


def test_more_shutdown_phrasing_and_ui_commands():
    from commands import Commands

    c = Commands()
    for phrase in ["Shut it down", "Boogeyman, go to sleep", "close yourself", "power down", "turn yourself off", "quit"]:
        c.pending_since = None
        out = c.handle(phrase)
        assert out and out[1] is None and "?" in out[0], phrase
    c.pending_since = None
    assert c.handle("shut it down now")[1] == "shutdown"
    # Not commands:
    c.pending_since = None
    assert c.handle("turn off the lights") is None
    assert c.handle("how do I switch off my router") is None
    # Work mode and backgrounds.
    assert c.handle("Alright, let's get to work.")[1] == "work"
    assert c.handle("back to normal")[1] == "normal"
    assert c.handle("change the background")[1] == "bg:next"
    assert c.handle("put the sea background")[1] == "bg:sea"
    assert c.handle("space background please")[1] == "bg:nebula"
    assert c.handle("turn the background off")[1] == "bg:off"


def test_research_pipeline_emits_everything():
    import json

    from research import Research

    events = []

    async def emit(t, p):
        events.append((t, p))

    async def complete(system, prompt):
        if "plan" in system:
            return '```json\n{"queries": ["ghana news today", "ghana headlines"], "news": true}\n```'
        assert "[1]" in prompt and "Reading body" in prompt
        return json.dumps({"findings": ["Cedi steadies against the dollar [1]", "New rail line opens [2]"], "summary": "Two big stories today, boss.", "confidence": 82})

    def search(q, news):
        assert news is True
        return [
            {"title": f"{q} one", "url": f"https://www.example.com/{q}/1", "snippet": "s1", "date": "2026-11-23"},
            {"title": f"{q} two", "url": f"https://news.site.gh/{q}/2", "snippet": "s2"},
        ]

    def extract(url):
        return "Reading body " * 20

    r = Research(emit, complete, search, extract, pace=0)
    out = asyncio.run(r.run("top news in Ghana"))
    kinds = [t for t, _ in events]
    assert kinds[0] == "task.start" and kinds[-1] == "task.done"
    assert ("task.queries", {"id": events[0][1]["id"], "queries": ["ghana news today", "ghana headlines"]}) in events
    assert sum(1 for t in kinds if t == "task.source") == 4
    assert any(t == "task.reading" for t in kinds)
    steps = [(p["key"], p["status"]) for t, p in events if t == "task.step"]
    assert ("plan", "done") in steps and ("analyze", "done") in steps
    assert [p["text"] for t, p in events if t == "task.finding"] == ["Cedi steadies against the dollar [1]", "New rail line opens [2]"]
    assert out["summary"] == "Two big stories today, boss."
    done = events[-1][1]
    assert done["sources"] == 4 and done["findings"]


def test_research_offline_and_without_llm():
    from research import Research

    events = []

    async def emit(t, p):
        events.append((t, p))

    def dead(q, news):
        raise OSError("no network")

    out = asyncio.run(Research(emit, None, dead, lambda u: "", pace=0).run("anything"))
    assert "internet" in out["summary"] and events[-1][0] == "task.done"

    events.clear()
    out = asyncio.run(Research(emit, None, lambda q, n: [{"title": "T", "url": "https://a.com/x", "snippet": "s"}], lambda u: "body", pace=0).run("x"))
    assert out["findings"] == ["T [1]"]


def test_llm_can_shut_down():
    import json

    import main

    calls = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        calls.append(body)
        if body["messages"][-1]["role"] == "user":
            call = {"id": "s1", "type": "function", "function": {"name": "shutdown", "arguments": json.dumps({"now": True})}}
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": [call]}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Later, boss."}}]})

    r = main.replier
    old = (r.provider, r.key, r.base, r.http, r.memory)
    try:
        r.provider, r.key, r.base = "groq", "k", "https://api.groq.com/openai/v1"
        r.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        r.memory = tmp_memory()
        assert asyncio.run(main.think("Boogeyman, I'm tired of you, disappear for the day")) == "Later, boss."
        assert main.state["action"] == "shutdown"
        assert any(t["function"]["name"] == "shutdown" for t in calls[0]["tools"])
    finally:
        r.provider, r.key, r.base, r.http, r.memory = old
        main.state["action"] = None


def test_screen_help_clear_phrasing():
    from commands import Commands

    c = Commands()
    for p in ["come back to the normal screen", "go back to the main screen", "leave the workspace", "exit work mode", "back to normal"]:
        assert c.handle(p)[1] == "normal", p
    for p in ["what can you do?", "show me the commands", "help"]:
        assert c.handle(p)[1] == "help", p
    assert c.handle("clear our conversation")[1] == "clear"
    ask = c.handle("Shut down yourself")
    assert ask[1] is None and "?" in ask[0]


def test_llm_tools_switch_screen_and_background():
    import json

    import main

    emitted = []

    async def capture(t, p):
        emitted.append((t, p))

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        names = {t["function"]["name"] for t in body["tools"]}
        assert {"shutdown", "switch_screen", "set_background", "show_commands", "clear_conversation", "research"} <= names
        last = body["messages"][-1]
        if last["role"] == "user":
            calls = [
                {"id": "a", "type": "function", "function": {"name": "switch_screen", "arguments": json.dumps({"screen": "normal"})}},
                {"id": "b", "type": "function", "function": {"name": "set_background", "arguments": json.dumps({"background": "sea"})}},
            ]
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": calls}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Done, boss."}}]})

    r = main.replier
    old = (r.provider, r.key, r.base, r.http, r.memory, main.hub.emit)
    try:
        r.provider, r.key, r.base = "groq", "k", "https://api.groq.com/openai/v1"
        r.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        r.memory = tmp_memory()
        main.hub.emit = capture
        assert asyncio.run(main.think("take me home and put the ocean on behind")) == "Done, boss."
        assert ("ui.mode", {"mode": "normal"}) in emitted and ("ui.background", {"cmd": "sea"}) in emitted
    finally:
        r.provider, r.key, r.base, r.http, r.memory, main.hub.emit = old


def test_groq_falls_back_to_next_model_on_rate_limit():
    import asyncio, httpx, tempfile
    from pathlib import Path
    from memory import Memory
    from reply import Replier

    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        model = __import__("json").loads(req.content)["model"]
        seen.append(model)
        if model == "openai/gpt-oss-120b":
            return httpx.Response(429, headers={"retry-after": "30"}, json={"error": {"message": "rate limit"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Yes boss."}}]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    r = Replier("groq", None, groq_key="k", http=http, memory=Memory(Path(tempfile.mkdtemp()) / "m.json"))
    assert asyncio.run(r.reply("hi")) == "Yes boss."
    assert seen == ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    # The limited model rests; the next turn goes straight to the fallback.
    seen.clear()
    asyncio.run(r.reply("again"))
    assert seen == ["llama-3.3-70b-versatile"]


def test_groq_all_limited_says_how_long():
    import asyncio, httpx, tempfile
    from pathlib import Path
    from memory import Memory
    from reply import Replier

    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(429, text="Please try again in 2m5s.")))
    r = Replier("groq", None, groq_key="k", http=http, memory=Memory(Path(tempfile.mkdtemp()) / "m.json"))
    out = asyncio.run(r.reply("hi"))
    assert "2 minutes" in out


def test_barge_in_pause_and_continue(no_wake, monkeypatch):
    import voice
    from voice import rest_of

    monkeypatch.setattr(voice, "BARGE_GRACE", 0.0)  # this test's whole timeline is under a second

    events = []
    heard = iter(["Tell me a long story.", "Pause.", "Continue."])
    story = "Once upon a time there was a boss. " * 12

    async def emit(t, p):
        events.append((t, p))

    async def transcribe(wav: bytes) -> str:
        return next(heard)

    async def tts(text: str):
        for _ in range(int(len(text) / 4)):
            yield (np.sin(np.arange(1024) * 0.05) * 2000).astype(np.int16).tobytes()

    replies = []

    async def reply(text: str) -> str:
        replies.append(text)
        return story

    class PacedMic(FakeMic):
        async def read(self):
            if not self.frames:
                await asyncio.sleep(3600)
            await asyncio.sleep(0.004)
            return self.frames.pop(0)

    class SlowSpeaker(FakeSpeaker):
        def write(self, pcm):
            import time

            time.sleep(0.008)
            super().write(pcm)

    frames = silence(40) + speech(30) + silence(40) + silence(25) + speech(25) + silence(40) + silence(30) + speech(30) + silence(40)
    speaker = SlowSpeaker()
    loop = VoiceLoop(emit, PacedMic(frames), speaker, transcribe, tts, reply)

    async def go():
        task = asyncio.create_task(loop.run())
        for _ in range(1500):
            await asyncio.sleep(0.01)
            if sum(1 for t, _ in events if t == "voice.transcript") == 3 and not loop.busy.locked() and loop.tasks == set():
                break
        task.cancel()

    asyncio.run(go())
    said = [p["text"] for t, p in events if t == "voice.transcript"]
    assert said == ["Tell me a long story.", "Pause.", "Continue."]
    assert replies == ["Tell me a long story."]  # "pause" and "continue" never reach the LLM
    texts = [p["text"] for t, p in events if t == "voice.reply"]
    assert texts[0] == story and len(texts) == 2 and 0 < len(texts[1]) < len(story)  # resumed the rest
    assert rest_of("One. Two, three.", 0.0) == "One. Two, three."
    assert rest_of("Short.", 10) is None


def test_devil_mode_commands():
    from commands import Commands

    c = Commands()
    for on in ["Devil mode", "Switch to devil mode", "go devil", "unleash the beast", "activate devil mode please"]:
        assert c.handle(on)[1] == "devil:on", on
    for off in ["Exit devil mode", "turn off devil mode", "stand down", "devil mode off", "leave the devil mode"]:
        assert c.handle(off)[1] == "devil:off", off
    assert c.handle("exit work mode")[1] == "normal"


# ── memory must survive non-ASCII speech (Pidgin, Thai, emoji, smart quotes) ──
def test_memory_round_trips_non_ascii():
    """cp1252 is the Windows locale codec and cannot encode these; UTF-8 must be explicit."""
    import tempfile as tf
    from pathlib import Path as P

    from memory import Memory

    m = Memory(P(tf.mkdtemp()) / "memory.json")
    hard = "เพลงใน Tone up — chale, e dey bee 🔥 “smart quotes” café"
    m.add_turn(hard, "I dey feel you, boss — 100%")
    m.remember("The boss listens to เพลงไทย")

    again = Memory(m.path)
    assert again.history[0]["content"] == hard
    assert again.history[1]["content"] == "I dey feel you, boss — 100%"
    assert any("เพลงไทย" in f["text"] for f in again.facts)


def test_memory_save_failure_never_raises():
    """A storage problem must not escape and kill the voice turn."""
    import tempfile as tf
    from pathlib import Path as P

    from memory import Memory

    m = Memory(P(tf.mkdtemp()) / "memory.json")
    m.path = P(tf.mkdtemp()) / "no-such-dir" / "\0bad" / "memory.json"  # unwritable by construction
    m.add_turn("still", "talking")  # must not raise
    assert m.history[-1]["content"] == "talking"


def test_tts_failure_messages_are_readable():
    import httpx as _h

    from voice import tts_failure

    quota = _h.HTTPStatusError('TTS failed 401: {"code":"quota_exceeded","message":"0 credits remaining"}', request=None, response=None)  # type: ignore[arg-type]
    assert "credits used up" in tts_failure(quota)
    perms = _h.HTTPStatusError('TTS failed 401: {"status":"missing_permissions"}', request=None, response=None)  # type: ignore[arg-type]
    assert "text_to_speech permission" in tts_failure(perms)
    assert "internet" in tts_failure(_h.ConnectTimeout("nope"))


def test_say_survives_a_failing_tts():
    """A dead TTS must report itself, not take the voice loop down."""
    import asyncio as _a

    events = []

    async def emit(kind, payload):
        events.append((kind, payload))

    async def boom(_text):
        raise RuntimeError("quota_exceeded: 0 credits remaining")
        yield b""  # pragma: no cover - makes this an async generator

    class Spk:
        def write(self, pcm):
            pass

    loop = VoiceLoop(emit, None, Spk(), None, boom, lambda t: t)
    _a.run(loop.say("anything"))  # must not raise
    errors = [p for k, p in events if k == "voice.state" and p.get("state") == "error"]
    assert errors and "credits used up" in errors[0]["detail"]


# ── the barge-in gate ──
# This was wholly untested, and wrong: measured against real playback the gate sat at 0.316
# while conversational speech into a laptop mic is about 0.10, so only a shout stopped him.
# These pin the levels at which he must and must not stop.
import voice as vc  # noqa: E402
from audio import rms  # noqa: E402

PLAY_PEAK = 0.211  # measured rms of the loudest playback block of a real reply
ECHO = 0.03  # his own voice coming back through the mic
TALKING = 0.10  # normal conversational speech
RAISED = 0.20  # a clearly raised voice


def barge_loop(play_peak=PLAY_PEAK, coupling=None, noise=0.003):
    async def emit(*a, **k):
        return None

    async def reply(_):
        return ""

    v = VoiceLoop(emit, None, None, None, None, reply)
    for _ in range(v.seg.calibrate_frames):
        v.seg.feed(_noise(noise))
    v.play_levels.extend([play_peak] * 5)
    if coupling is not None:
        v.coupling = coupling
    v.speaking = True
    return v


def _noise(amp, n=FRAME):
    return (np.random.normal(0, amp, n) * 32768).astype(np.int16)


def talk_over(v, amp, n=14, every_nth_quiet=0):
    """Feed n frames of you talking at amp. Returns True if he stopped."""
    for i in range(n):
        quiet = every_nth_quiet and i % every_nth_quiet == every_nth_quiet - 1
        asyncio.run(v.watch_barge(_noise(0.004 if quiet else amp)))
        if v.interrupt.is_set():
            return True
    return False


def test_normal_speech_stops_him():
    """The bug the boss reported: talking over him at a normal volume did nothing."""
    assert talk_over(barge_loop(), TALKING)


def test_a_raised_voice_stops_him():
    assert talk_over(barge_loop(), RAISED)


def test_his_own_echo_does_not_stop_him():
    assert not talk_over(barge_loop(), ECHO, n=40)


def test_gaps_between_words_do_not_stop_it_counting():
    """barge_n used to reset to zero on one quiet frame, so ordinary speech never qualified."""
    assert talk_over(barge_loop(), TALKING, n=24, every_nth_quiet=3)


def test_the_gate_can_never_become_unreachable():
    """The learner was capped at 3.0, which allowed a gate of 1.58 - no voice can clear that.

    Whatever it has learned, and however loud the speakers are, a raised voice must still work
    or the feature is silently dead for the rest of the session.
    """
    v = barge_loop(play_peak=0.5, coupling=vc.BARGE_COUPLING_MAX)
    assert talk_over(v, RAISED)


def test_the_echo_learner_is_bounded():
    v = barge_loop()
    for _ in range(400):  # a long stretch of loud echo
        asyncio.run(v.watch_barge(_noise(0.2)))
        v.interrupt.clear()
    assert v.coupling <= vc.BARGE_COUPLING_MAX


def test_the_learner_starts_sensitive_not_deaf():
    """Erring towards interrupting is deliberate: too-deaf never self-corrects."""
    assert vc.BARGE_COUPLING0 < 0.3
    gate = max(0.012 * 4.0, vc.BARGE_COUPLING0 * PLAY_PEAK * vc.BARGE_MULT, 0.02)
    assert min(gate, vc.BARGE_CEILING) < TALKING, "normal speech cannot clear a fresh gate"


def test_the_ceiling_leaves_room_for_a_raised_voice():
    assert vc.BARGE_CEILING < RAISED


# ── the wake word, inside the loop ──
def a_loop(reply=None, tts=None, speaker=None):
    async def emit(t, p):
        pass

    return VoiceLoop(emit, None, speaker, None, tts, reply)


def test_the_three_things_he_can_do_with_what_he_heard(monkeypatch):
    """Answer it, do it quietly, or drop it without spending anything."""
    monkeypatch.setattr(wake, "ON", True)
    monkeypatch.setattr(wake, "FOLLOWUP", 0.0)
    loop = a_loop()
    assert loop.addressed("rex how far") == ("how far", True)
    assert loop.addressed("open spotify") == ("open spotify", False)
    assert loop.addressed("how far boss") == (None, False)


def test_dropped_speech_never_reaches_the_brain(monkeypatch):
    """The whole point: a television in the room must not cost a model call."""
    monkeypatch.setattr(wake, "ON", True)
    monkeypatch.setattr(wake, "FOLLOWUP", 0.0)
    calls = []

    async def reply(text):
        calls.append(text)
        return "..."

    loop = a_loop(reply=reply)
    text, speak = loop.addressed("so then she told him it was over")
    assert text is None and speak is False
    assert calls == []


def test_an_order_is_carried_out_without_a_word_about_it(monkeypatch):
    monkeypatch.setattr(wake, "ON", True)
    thought, spoken = [], []

    async def reply(text):
        thought.append(text)
        return "Opened it, boss."

    async def tts(text):
        spoken.append(text)
        yield b"\x00\x00"

    loop = a_loop(reply=reply, tts=tts, speaker=FakeSpeaker())
    out = asyncio.run(loop.respond("open spotify", locked=True, speak=False))
    assert thought == ["open spotify"], "the order never reached the brain"
    assert out == "Opened it, boss."
    assert spoken == [], "said it out loud when he was only told to do it"


def test_the_same_turn_spoken_when_he_was_woken():
    """The counterpart to the test above: only the speaking differs."""
    spoken = []

    async def reply(text):
        return "Opened it, boss."

    async def tts(text):
        spoken.append(text)
        yield b"\x00\x00"

    loop = a_loop(reply=reply, tts=tts, speaker=FakeSpeaker())
    asyncio.run(loop.respond("open spotify", locked=True, speak=True))
    assert spoken == ["Opened it, boss."]


def test_without_a_follow_up_window_every_sentence_needs_the_word(monkeypatch):
    monkeypatch.setattr(wake, "ON", True)
    monkeypatch.setattr(wake, "FOLLOWUP", 0.0)
    loop = a_loop()
    assert loop.addressed("rex what is the capital of France")[1] is True
    assert loop.addressed("and what about Germany") == (None, False)


def test_a_follow_up_window_lets_a_conversation_run(monkeypatch):
    monkeypatch.setattr(wake, "ON", True)
    monkeypatch.setattr(wake, "FOLLOWUP", 30.0)
    loop = a_loop()
    assert loop.addressed("rex what is the capital of France")[1] is True
    assert loop.addressed("and what about Germany") == ("and what about Germany", True)


def test_wake_off_means_he_answers_everything_as_before(monkeypatch):
    monkeypatch.setattr(wake, "ON", False)
    loop = a_loop()
    assert loop.addressed("how far boss") == ("how far boss", True)


def test_hush_leaves_nothing_to_continue():
    """A barge-in is yours to resume; study mode moving on is not.

    "Continue" after study mode cut him off would resurrect the answer to a question that has
    already left the screen.
    """
    loop = a_loop()
    loop.speaking = True
    loop.unsaid = "the rest of the last answer"
    asyncio.run(loop.hush())
    assert loop.interrupt.is_set(), "did not actually stop him"
    assert loop.keep_unsaid is False
    assert loop.unsaid is None


def test_hush_on_a_silent_boogeyman_does_nothing():
    loop = a_loop()
    loop.unsaid = "something you cut off yourself"
    asyncio.run(loop.hush())
    assert not loop.interrupt.is_set()
    assert loop.unsaid == "something you cut off yourself", "threw away your own unfinished reply"


def test_whisper_phantoms_are_dropped():
    from voice import PHANTOM

    for t in ["Thank you for watching!", "Subtitles by the Amara.org community", "The The The The The The"]:
        assert PHANTOM.search(t), t
    for t in ["Thank you", "thank you for watching my back today", "the end"]:
        assert not PHANTOM.search(t), t


def test_no_barge_in_before_any_audio_plays():
    """While the brain is still writing, nothing is playing: noise then must not cut him off."""
    async def emit(t, p):
        pass

    loop = VoiceLoop(emit, None, None, None, None, None)
    loop.speaking = True
    loud = (np.sin(np.arange(FRAME) * 0.2) * 9000).astype(np.int16)

    async def go():
        for _ in range(20):
            await loop.watch_barge(loud)

    asyncio.run(go())
    assert not loop.interrupt.is_set()
    loop.play_levels.append(0.01)  # now he is audibly talking, quietly
    asyncio.run(go())
    assert loop.interrupt.is_set()


def test_his_own_loud_echo_does_not_cut_him_off():
    """A loud voice comes back through the mic louder than the starting guess. Seen in the log
    as "interrupted after 0.2s" on nearly every reply. The opening of a reply learns the echo
    instead; after that, the same echo passes and a voice clearly over it still interrupts."""
    import time

    async def emit(t, p):
        pass

    loop = VoiceLoop(emit, None, None, None, None, None)
    loop.speaking = True
    play = 0.19  # ElevenLabs' level
    echo = (np.sin(np.arange(FRAME) * 0.2) * 0.12 * 32768 * 1.414).astype(np.int16)  # ~0.12 rms back

    async def feed(frame, n):
        for _ in range(n):
            loop.play_levels.append(play)
            await loop.watch_barge(frame)

    loop.play_started = time.monotonic()  # the reply has just started
    asyncio.run(feed(echo, 20))
    assert not loop.interrupt.is_set()
    loop.play_started = time.monotonic() - 5  # well into the reply
    asyncio.run(feed(echo, 30))
    assert not loop.interrupt.is_set(), f"his own echo cut him off (coupling {loop.coupling:.2f})"
    shout = (np.sin(np.arange(FRAME) * 0.3) * 0.3 * 32768 * 1.414).clip(-32768, 32767).astype(np.int16)
    asyncio.run(feed(shout, 10))
    assert loop.interrupt.is_set()


# ── false barge-ins: his own echo must not leave him silent ──
def _resume_loop():
    loop = VoiceLoop(lambda *a, **k: asyncio.sleep(0), None, None, None, None, lambda t: asyncio.sleep(0, "x"))
    said = []

    async def say(text, locked=False):
        said.append(text)

    loop.say = say
    loop.spoken = "let is block-scoped, boss. A let variable only exists inside the braces it is declared in."
    loop.unsaid = "A let variable only exists inside the braces it is declared in."
    return loop, said


def _hear(loop, text, from_barge=True):
    async def transcribe(_):
        return text

    loop.transcribe = transcribe
    asyncio.run(loop.handle_utterance(np.zeros(1600, dtype=np.int16), from_barge=from_barge))


def test_his_own_echo_is_recognised():
    loop, _ = _resume_loop()
    assert loop.is_echo("block-scoped, boss")
    assert not loop.is_echo("wait, what about var then")


def test_echo_barge_in_carries_on(monkeypatch):
    loop, said = _resume_loop()
    _hear(loop, "block scoped boss")
    assert said == ["A let variable only exists inside the braces it is declared in."]
    assert loop.unsaid is None


def test_noise_barge_in_carries_on():
    loop, said = _resume_loop()
    _hear(loop, "")
    assert said and loop.unsaid is None


def test_overheard_talk_during_a_barge_in_carries_on(monkeypatch):
    monkeypatch.setattr(wake, "ON", True)
    loop, said = _resume_loop()
    _hear(loop, "I am the king of the world.")
    assert said, "speech that wasn't for him shouldn't leave him silent mid-answer"


def test_a_real_pause_still_stops_him():
    loop, said = _resume_loop()
    _hear(loop, "wait")
    assert said == [] and loop.unsaid, "the boss said wait: stay quiet, keep the rest for 'continue'"


def test_the_echo_window_covers_speaker_lag():
    assert vc.ECHO_BLOCKS * vc.CHUNK / 24000 >= 0.5


# ── "rex listen" ──
class _PacedMic(FakeMic):
    async def read(self):
        if not self.frames:
            await asyncio.sleep(3600)
        await asyncio.sleep(0.003)
        return self.frames.pop(0)


def _listen_loop(heard, frames, replies, said, monkeypatch, timeout=20.0):
    import voice

    monkeypatch.setattr(wake, "ON", True)
    monkeypatch.setattr(voice, "LISTEN_TIMEOUT", timeout)
    lines = list(heard)

    async def emit(t, p):
        pass

    async def transcribe(wav: bytes) -> str:
        # A line given as (long, short) depends on the recording: only one that ran on through the
        # pause is long enough to be the whole sentence.
        line = lines.pop(0) if len(lines) > 1 else lines[0]
        if isinstance(line, tuple):
            frames = (len(wav) - 44) // (FRAME * 2)
            return line[0] if frames > 110 else line[1]
        return line

    async def reply(text: str) -> str:
        replies.append(text)
        return "Here's the answer, boss."

    async def tts(text: str):
        said.append(text)
        yield (np.sin(np.arange(2400) * 0.05) * 8000).astype(np.int16).tobytes()

    return VoiceLoop(emit, _PacedMic(frames), FakeSpeaker(), transcribe, tts, reply)


def _go(loop, done, limit=800):
    async def go():
        task = asyncio.create_task(loop.run())
        for _ in range(limit):
            await asyncio.sleep(0.01)
            if done():
                break
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(go())


def test_rex_listen_waits_through_pauses_and_answers_once(monkeypatch):
    from audio import FRAME_MS

    pause = silence(int(1000 / FRAME_MS))  # a 1 s thinking pause: normally ends the turn
    frames = silence(40) + speech(20) + silence(30) + speech(40) + pause + speech(40) + silence(int(2300 / FRAME_MS))
    replies, said = [], []
    long_q = "What's the difference between TCP and UDP and when would I use each one?"
    loop = _listen_loop(["Rex, listen.", (long_q, "What's the difference between TCP and UDP")], frames, replies, said, monkeypatch)
    _go(loop, lambda: bool(replies) and not loop.busy.locked())
    assert said[0] == "I'm listening."
    assert replies == [long_q], "the pause split it, or it needed the wake word"
    assert not loop.listening and loop.seg.end_ms == loop.quick[0], "back to quick turn-taking afterwards"


def test_rex_listen_in_one_breath_keeps_the_start(monkeypatch):
    from audio import FRAME_MS

    frames = silence(40) + speech(30) + silence(30) + speech(40) + silence(int(2300 / FRAME_MS))
    replies, said = [], []
    loop = _listen_loop(["Rex listen, what's the difference between", "TCP and UDP?"], frames, replies, said, monkeypatch)
    _go(loop, lambda: bool(replies) and not loop.busy.locked())
    assert replies == ["what's the difference between TCP and UDP?"]
    assert "I'm listening." not in said, "he talked over the boss mid-sentence"


def test_rex_listen_gives_up_quietly_when_nothing_is_said(monkeypatch):
    replies, said = [], []
    loop = _listen_loop(["Rex listen"], silence(40) + speech(20) + silence(200), replies, said, monkeypatch, timeout=0.3)
    _go(loop, lambda: bool(said) and not loop.listening, limit=300)
    assert not loop.listening and replies == []


def test_normal_turns_are_still_quick(monkeypatch):
    replies, said = [], []
    loop = _listen_loop(["Rex what time is it"], silence(40) + speech(20) + silence(40), replies, said, monkeypatch)
    _go(loop, lambda: bool(replies) and not loop.busy.locked())
    assert replies == ["what time is it"] and loop.seg.end_ms == loop.quick[0] and not loop.listening


def test_a_speech_only_elevenlabs_key_is_used_but_a_bad_one_is_not():
    def check(body):
        http = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(401, json={"detail": body})))
        return asyncio.run(ElevenLabs("k", "v", "eleven_flash_v2_5", "scribe_v2", client=http).available())

    limited = {"status": "missing_permissions", "message": "The API key is missing the permission user_read"}
    assert check(limited) is True
    assert check({"status": "invalid_api_key", "message": "Invalid API key"}) is False


# ── the loop: echo, "carry on", echo, "carry on", the same sentence forever ──
def test_constant_echo_cannot_make_him_repeat_forever():
    loop, _ = _resume_loop()
    line, tries = loop.unsaid, []

    async def say(text, locked=False):
        tries.append(loop.finishing)
        if not loop.finishing:  # his echo cuts him off every time he can be cut off
            loop.unsaid = line

    loop.say = say

    async def go():
        for _ in range(10):
            await loop.resume("heard his own words")

    asyncio.run(go())
    assert tries == [False, True]  # once more, then straight through to the end
    assert not loop.finishing  # and the next reply can be interrupted again


def test_a_proven_echo_raises_the_gate_and_it_stays_raised():
    def tone(level):
        return (np.sin(np.arange(FRAME) * 0.3) * level * 32768 * 1.414).clip(-32768, 32767).astype(np.int16)

    async def feed(loop, level, n):
        for _ in range(n):
            loop.play_levels.append(0.15)
            await loop.watch_barge(tone(level))

    loop = VoiceLoop(lambda *a, **k: asyncio.sleep(0), None, None, None, None, lambda t: asyncio.sleep(0, "x"))
    loop.play_started = time.monotonic() - 5
    asyncio.run(feed(loop, 0.12, 10))
    assert loop.interrupt.is_set()  # the first time, it fools him

    async def transcribe(wav):
        return "the braces."

    async def say(text, locked=False):
        pass

    loop.transcribe, loop.say = transcribe, say
    loop.spoken, loop.unsaid = "Inside the braces.", "Inside the braces."
    asyncio.run(loop.handle_utterance(np.zeros(FRAME, dtype=np.int16), from_barge=True))
    loop.interrupt.clear()
    loop.barged = False
    asyncio.run(feed(loop, 0.01, 200))  # quiet stretches must not make him forget
    asyncio.run(feed(loop, 0.12, 30))
    assert not loop.interrupt.is_set()
    asyncio.run(feed(loop, 0.3, 10))  # a raised voice still stops him
    assert loop.interrupt.is_set()


def test_misheard_echo_is_his_but_his_name_is_the_boss():
    loop, _ = _resume_loop()
    loop.spoken = "Should I go through the bullets on the slide?"
    assert loop.is_echo("The bullet.")
    assert not loop.is_echo("Rex, go through the slide")


def test_a_used_up_groq_model_hands_over_to_the_backup():
    from freevoice import GroqSTT

    used_up, asked = {b"whisper-large-v3\r"}, []

    def handler(req):
        body = req.read()
        model = b"whisper-large-v3-turbo\r" if b"whisper-large-v3-turbo" in body else b"whisper-large-v3\r"
        asked.append(model)
        if model in used_up:
            return httpx.Response(429, headers={"retry-after": "864"}, text="requests per day")
        return httpx.Response(200, json={"text": "Rex, open Spotify."})

    stt = GroqSTT("k", model="whisper-large-v3", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def go():
        assert await stt.transcribe(b"x") == "Rex, open Spotify."
        assert await stt.transcribe(b"x") == "Rex, open Spotify."
        assert len(asked) == 3  # the used-up model was only asked once
        used_up.add(b"whisper-large-v3-turbo\r")
        for _ in range(2):
            with pytest.raises(RuntimeError, match="limit is used up. Try again in 14 min"):
                await stt.transcribe(b"x")
        assert len(asked) == 4  # and once both are, neither is pestered
        stt.blocked.clear()
        used_up.clear()
        await stt.transcribe(b"x")
        assert asked[-1] == b"whisper-large-v3\r"  # back to the better one when it recovers

    asyncio.run(go())


def test_local_ears_fall_back_to_groq_when_they_break(tmp_path):
    from freevoice import LocalSTT

    class Groq:
        async def transcribe(self, wav):
            return "from groq"

    ears = LocalSTT(tmp_path / "missing", backup=Groq())  # type: ignore[arg-type]
    ears._hear = lambda wav: "from here"  # type: ignore[method-assign]
    assert asyncio.run(ears.transcribe(b"x")) == "from here"

    def broken(wav):
        raise OSError("model is gone")

    long = b"x" * (17 * 32000)  # "rex listen": Groq is much quicker at these
    assert asyncio.run(ears.transcribe(long)) == "from groq"

    ears._hear = broken  # type: ignore[method-assign]
    assert asyncio.run(ears.transcribe(b"x")) == "from groq"
    ears.backup = None
    with pytest.raises(OSError):
        asyncio.run(ears.transcribe(b"x"))


def test_a_half_downloaded_whisper_is_not_used(tmp_path, monkeypatch):
    from freevoice import whisper_model

    monkeypatch.setenv("BOOGEYMAN_VOICES", str(tmp_path / "voices"))
    snap = tmp_path / "whisper" / "models--Systran--faster-whisper-base.en" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    assert whisper_model("base.en") is None
    (snap / "model.bin").write_bytes(b"x")
    assert whisper_model("base.en") == snap
