"""The voice loop: listen → transcribe → reply → speak, emitting state to the UI.

Everything it touches (mic, speaker, STT, TTS, replier) is injected so it can be
tested without hardware or network.

Events (pushed to the UI, no id):
  voice.state      {state: idle|listening|hearing|transcribing|thinking|speaking|muted|error, detail?}
  voice.level      {source: mic|voice, level: 0..1}
  voice.spectrum   {source: mic|voice, bands: [24 x 0..1]}  (the voice pattern)
  voice.transcript {text}
  voice.reply      {text}

Barge-in: while he speaks the mic stays open. If you talk over him (louder than the echo of
his own voice, for ~1/5 s) he stops mid-sentence and listens. "Pause" / "stop" / "wait" just
keeps him quiet; "continue" / "go on" picks up roughly where he stopped.

The gate that decides "you" from "his own voice coming back" is the delicate part, and it was
set far too high: measured against real playback it sat at 0.316 while conversational speech
into a laptop mic is about 0.10, so only a shout got through. See the BARGE_* constants.
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import os
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol

import numpy as np

import wake
from audio import MIC_RATE, Segmenter, rms, spectrum, to_wav

log = logging.getLogger("brain.voice")

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]

CHUNK = 1024  # playback block (~43 ms at 24 kHz): one level update each
BARGE_IN = os.environ.get("BOOGEYMAN_BARGE_IN", "1").lower() not in ("0", "off", "false", "no")
# Higher = you must talk louder to interrupt him. Raise it if he cuts himself off on loud speakers.
BARGE_SENSITIVITY = float(os.environ.get("BOOGEYMAN_BARGE_LEVEL", "1.0"))
BARGE_FRAMES = 6  # ~180 ms of you talking over him
# The first stretch of every reply, in seconds, during which he only learns his own echo and
# can't be interrupted. Long enough for the learner to settle; short enough that talking over
# him still works almost at once.
BARGE_GRACE = float(os.environ.get("BOOGEYMAN_BARGE_GRACE", "0.7"))
# How much of his own voice is assumed to come back through the mic before anything is known.
# This starts low on purpose. The two ways of being wrong are not symmetric: too sensitive and
# he clips himself, which you hear immediately and the learner below corrects within a second;
# too insensitive and he simply never stops, which looks like the feature doesn't exist - and
# it never recovers, because the learner only runs on frames that were NOT a barge-in. So err
# towards interrupting. It was 0.6, which put the gate above a raised voice from the start.
BARGE_COUPLING0 = 0.15
BARGE_MULT = 1.8  # safety factor over the expected echo; was 2.5
BARGE_COUPLING_MAX = 1.5  # was 3.0, which could pin the gate at 1.58 - unreachable forever
# Absolute ceiling, whatever the echo learner believes. Measured against real playback, speech
# into a laptop mic sits near 0.10 and a clearly raised voice near 0.20, so a gate above this
# cannot be cleared by a human being and the feature is dead. Scales with BARGE_SENSITIVITY so
# raising that for loud speakers still lifts the ceiling with it.
BARGE_CEILING = float(os.environ.get("BOOGEYMAN_BARGE_CEILING", "0.18"))
# Room noise above this puts the speech threshold (3x noise) past anything a voice reaches
# into a laptop mic (~0.10, ~0.20 raised). See VoiceLoop.check_gain.
NOISE_TOO_LOUD = 0.15
# What Whisper writes when it is handed noise or a quiet room: lines from the subtitle files it
# was trained on, not anything anybody said. Seen here as whole "utterances" from a video playing
# nearby. Matched as the entire sentence, so a real "thank you" is never dropped.
PHANTOM = re.compile(
    r"^\W*(thank\s+you\s+(so\s+much\s+)?for\s+watching|thanks\s+for\s+watching|"
    r"subtitles\s+by\s+the\s+amara\.org\s+community|please\s+subscribe|like\s+and\s+subscribe|"
    r"(?P<w>\w+)(?:\W+(?P=w)\b){3,})\W*$",  # one word said four times or more: "The The The The"
    re.I,
)
SUMMONED = "Yes, boss?"  # the answer to a bare "hey rex"
# "Rex listen": for a long question or a story, said with pauses to think. Normally 0.4 s of
# silence ends a turn, which is what keeps him quick - and what cut long questions in half. In
# listen mode only a long silence ends it, and the whole thing is answered as one. It lasts for
# one turn, then he is back to quick. Nothing changes unless the boss asks for it.
LISTEN_CMD = re.compile(r"^\W*listen(?:\s+(?:to\s+me|up|carefully|now))?\b[\s,.:;!?-]*", re.I)
LISTEN_END_MS = int(os.environ.get("BOOGEYMAN_LISTEN_END_MS", "2000"))  # the silence that ends it
LISTEN_MAX_MS = 120_000  # longest he will listen in one go
LISTEN_TIMEOUT = float(os.environ.get("BOOGEYMAN_LISTEN_TIMEOUT", "20"))  # gives up if nothing is said
LISTENING = "I'm listening."
CHARS_PER_SEC = 14.0  # rough speaking rate, to find where he stopped
# How much of his own playback the barge-in gate remembers, in ~43 ms blocks. The speaker is
# behind the code: a block is "played" when it is handed to the output buffer, and reaches the
# room 100-300 ms later. With only 5 blocks (215 ms) remembered, the gap between two words
# dropped the reference to nothing while the echo of the last word was still arriving, the gate
# fell to its floor (0.048 in the log) and he cut himself off mid-sentence. 16 blocks is ~0.7 s.
ECHO_BLOCKS = 16
# A barge-in whose words are mostly words he was saying himself is his own voice coming back,
# not the boss. Seen in the log: an "interruption" transcribed as "To boss." - the end of his
# own sentence. Above this share of words in common, he carries on where he stopped.
ECHO_OVERLAP = 0.6
# He may be wrongly interrupted this many times in one reply and still be interruptible. After
# that he finishes it without listening for interruptions. Without a limit, an echo the gate
# could not tell from the boss made him restart the same sentence forever.
MAX_FALSE_BARGES = 1

PAUSE = re.compile(r"^\W*(pause|stop|wait|hold\s*on|hold\s*up|shh+|quiet|be\s*quiet|shut\s*up|one\s*sec(ond)?|enough|ok(ay)?\s*stop)\b", re.I)
CONTINUE = re.compile(r"\b(continue|go\s*on|carry\s*on|keep\s*going|resume|as\s*you\s*were\s*saying|where\s*were\s*we|finish\s*(what\s*you\s*were\s*saying|that))\b", re.I)


class MicLike(Protocol):
    async def read(self) -> np.ndarray: ...
    def drain(self) -> None: ...


class SpeakerLike(Protocol):
    def write(self, pcm: np.ndarray) -> None: ...


def boost(level: float) -> float:
    """Map raw RMS (speech is ~0.02-0.3) onto a lively 0..1 for the visuals."""
    return float(min(1.0, (level * 6.0) ** 0.7))


class VoiceLoop:
    def __init__(
        self,
        emit: Emit,
        mic: MicLike | None,
        speaker: SpeakerLike | None,
        transcribe: Callable[[bytes], Awaitable[str]] | None,
        tts: Callable[[str], AsyncIterator[bytes]] | None,
        reply: Callable[[str], Awaitable[str]],
        tts_rate: int = 24000,
        after_turn: Callable[[], Awaitable[None]] | None = None,
        reply_stream: Callable[[str], AsyncIterator[str]] | None = None,
        tts_obj: Any | None = None,
    ):
        self.tts_rate = tts_rate
        self.after_turn = after_turn  # runs once the reply has been spoken (e.g. shutdown)
        self.emit = emit
        self.mic = mic
        self.speaker = speaker
        self.transcribe = transcribe
        self.tts = tts
        self.reply = reply
        # Together these two enable the live path: a brain that can hand text over in pieces and
        # a voice that can synthesize one piece at a time. Without both, he buffers as before.
        self.reply_stream = reply_stream
        self.tts_obj = tts_obj
        self.muted = False
        self.busy = asyncio.Lock()
        self.seg = Segmenter()
        self.quick = (self.seg.end_ms, self.seg.max_ms)  # normal turn-taking, restored after listen mode
        self.listening = False  # "rex listen": the next turn waits for a long silence
        self.listen_prefix = ""  # anything said after "listen" in the same breath
        self.listen_token = 0
        # Barge-in
        self.barge_in = BARGE_IN
        self.speaking = False
        self.barged = False  # you interrupted; capturing what you say
        self.interrupt = asyncio.Event()
        self.recent: deque[np.ndarray] = deque(maxlen=14)  # ~400 ms of mic while he talks
        self.play_levels: deque[float] = deque(maxlen=ECHO_BLOCKS)  # what he just played (echo reference)
        self.coupling = BARGE_COUPLING0  # learned: how loud his own voice comes back
        self.play_started = 0.0  # when the first audio of this reply went out
        self.barge_n = 0
        self.echo_floor = 0.0  # coupling proven by a false barge-in; the learner can't go below it
        self.barge_ratio = 0.0  # mic over playback when the last barge-in fired
        self.false_barges = 0  # in the current reply
        self.finishing = False  # saying the rest of a reply with barge-in off, so it must end
        self.unsaid: str | None = None  # the rest of a reply you cut off
        self.spoken = ""  # the whole of the reply that was cut off, to recognise its echo
        self.barge_pending = False  # a barge-in fired and its words haven't been judged yet
        # False while a cut-off is somebody else's doing rather than yours - study mode moving
        # on to the next question, say. "Continue" should not resurrect an answer to a question
        # that has already left the screen.
        self.keep_unsaid = True
        # When the wake word is in force: the moment his licence to answer without being woken
        # again runs out. See wake.FOLLOWUP, which is 0 (strict) unless you ask for otherwise.
        self.awake_until = 0.0
        self.tasks: set[asyncio.Task] = set()

    def start_listening(self, prefix: str = "") -> None:
        self.listening = True
        self.listen_prefix = prefix
        self.seg.end_ms, self.seg.max_ms = LISTEN_END_MS, LISTEN_MAX_MS
        self.listen_token += 1
        token = self.listen_token
        log.info("listen mode: waiting for %.1fs of silence before answering", LISTEN_END_MS / 1000)

        async def give_up() -> None:
            await asyncio.sleep(LISTEN_TIMEOUT)
            # Still waiting, nobody talking, nothing in progress: stop, and answer what he has.
            while self.listening and token == self.listen_token and (self.seg.speaking or self.busy.locked()):
                await asyncio.sleep(1.0)
            if not (self.listening and token == self.listen_token):
                return
            prefix = self.listen_prefix
            self.stop_listening()
            log.info("listen mode: nothing more said; back to normal")
            if prefix:
                await self.respond(prefix, speak=True)

        task = asyncio.create_task(give_up())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def stop_listening(self) -> None:
        self.listening = False
        self.listen_prefix = ""
        self.seg.end_ms, self.seg.max_ms = self.quick

    @property
    def can_listen(self) -> bool:
        return self.mic is not None and self.transcribe is not None

    async def state(self, state: str, **extra: Any) -> None:
        await self.emit("voice.state", {"state": state, **extra})

    async def run(self) -> None:
        """Listen forever. While he talks the mic watches for you interrupting; otherwise it's ignored while busy."""
        if not self.can_listen:
            await self.state("idle", detail="mic or speech-to-text unavailable")
            return
        await self.state("listening")
        tick = 0
        while True:
            frame = await self.mic.read()  # type: ignore[union-attr]
            if self.muted:
                continue
            if self.busy.locked() and not self.barged:
                if self.speaking and self.barge_in and not self.finishing:
                    await self.watch_barge(frame)
                continue
            tick += 1
            if tick % 2 == 0:  # ~16 mic updates per second is plenty
                await self.emit("voice.level", {"source": "mic", "level": boost(rms(frame))})
                await self.emit("voice.spectrum", {"source": "mic", "bands": spectrum(frame, MIC_RATE)})
            was = self.seg.speaking
            calibrating = self.seg.seen < self.seg.calibrate_frames
            utterance = self.seg.feed(frame)
            if calibrating and self.seg.seen >= self.seg.calibrate_frames:
                await self.check_gain()
            if self.seg.speaking and not was:
                await self.state("hearing")
            if utterance is not None:
                self.barged = False
                from_barge, self.barge_pending = self.barge_pending, False
                task = asyncio.create_task(self.handle_utterance(utterance, from_barge=from_barge))
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
                await asyncio.sleep(0)  # let the turn take the lock before the next frame
            elif was and not self.seg.speaking:
                self.barged = False
                if self.barge_pending:
                    # The "interruption" was too short to be words: a bump, a cough, his own echo.
                    # Don't leave him silent halfway through an answer over it.
                    self.barge_pending = False
                    task = asyncio.create_task(self.resume("too short to be speech"))
                    self.tasks.add(task)
                    task.add_done_callback(self.tasks.discard)
                elif not self.busy.locked():
                    await self.state("listening")  # too short, discarded

    async def check_gain(self) -> None:
        """A mic turned up so far that the empty room clips is deaf, not sensitive.

        The speech threshold is 3x the room noise, so once the room alone reads above ~0.33
        nothing a person can do will clear it, and he sits there listening to nothing. Seen on
        a laptop whose input was at 100% over a -42 dB base: the room read 0.41 rms. At 25% it
        read 0.004. Turning it down is the user's call, so say so instead of failing quietly.
        """
        noise = self.seg.noise
        if noise < NOISE_TOO_LOUD:
            return
        log.warning(
            "mic: the room alone reads %.2f rms (normal is under 0.02); its input volume is far too high "
            "and he cannot hear speech over it. Lower it in Sound settings > Input, or: "
            "pactl set-source-volume @DEFAULT_SOURCE@ 25%%",
            noise,
        )
        await self.state("error", detail="mic input volume too high: lower it in Sound settings")

    async def watch_barge(self, frame: np.ndarray) -> None:
        """While he speaks: is that you talking over him, or just his own voice coming back?"""
        self.recent.append(frame)
        if not self.play_levels:
            # He is "speaking" from the moment the reply starts, but the first audio can be a
            # second or two behind while the brain writes. With nothing playing yet the gate sits
            # on its floor, so the tail of the boss's own sentence or a video in the room cut him
            # off at 0.0s and threw the whole reply away. Only a voice over his voice counts.
            return
        level = rms(frame)
        play = max(self.play_levels, default=0.0)
        if self.play_started and time.monotonic() - self.play_started < BARGE_GRACE:
            # The opening of every reply is spent listening to himself. The learner below only
            # ever sees frames that stayed under the gate, so an echo louder than the starting
            # guess was never learned at all: a loud voice (ElevenLabs, 0.19 rms) came back over
            # the gate and he cut himself off 0.2s into every answer. Here every frame is his own
            # voice, so learn from all of them, quickly. What he learns carries to the next reply.
            if play > 0.01:
                self.coupling = min(BARGE_COUPLING_MAX, self.coupling * 0.8 + (level / play) * 0.2)
            self.barge_n = 0
            return
        gate = max(self.seg.threshold * 4.0, max(self.coupling, self.echo_floor) * play * BARGE_MULT, 0.02)
        gate = min(gate, BARGE_CEILING) * BARGE_SENSITIVITY
        if level > gate:
            self.barge_n += 1
        else:
            # Decay rather than reset. Real speech dips between words and syllables, and
            # zeroing the count on one quiet frame meant he needed 180 ms of unbroken volume
            # that ordinary talking never provides.
            self.barge_n = max(0, self.barge_n - 1)
            if play > 0.01:  # learn the echo from frames that are clearly just him
                self.coupling = min(BARGE_COUPLING_MAX, self.coupling * 0.97 + (level / play) * 0.03)
        if self.barge_n >= BARGE_FRAMES:
            log.info("barge-in: you talked over him (mic %.3f > %.3f)", level, gate)
            self.barge_n = 0
            self.barge_ratio = max(rms(f) for f in self.recent) / play if play > 0.01 else 0.0
            self.barged = True
            self.barge_pending = True
            self.interrupt.set()
            # Start capturing with what you've already said.
            self.seg.reset()
            self.seg.speaking = True
            self.seg.frames = list(self.recent)
            self.recent.clear()
            await self.state("hearing")

    async def resume(self, why: str) -> None:
        """Carry on with a reply that a false barge-in cut short."""
        async with self.busy:
            await self._resume(why)

    async def _resume(self, why: str) -> None:
        if not self.unsaid:
            return
        rest, self.unsaid = self.unsaid, None
        self.false_barges += 1
        self.finishing = self.false_barges > MAX_FALSE_BARGES
        log.info("barge-in was not the boss (%s); %s", why, "finishing without interruptions" if self.finishing else "carrying on")
        try:
            await self.say(rest, locked=True)
        finally:
            self.finishing = False

    def is_echo(self, text: str) -> bool:
        """Are these words mostly his own, coming back through the mic?"""
        heard = re.findall(r"[a-z0-9']+", text.lower())
        if not heard or len(heard) > 12 or not self.spoken:
            return False
        if wake.gate(text)[0] and not wake.gate(self.spoken)[0]:
            return False  # his name, which he didn't say himself: that is the boss
        own = set(re.findall(r"[a-z0-9']+", self.spoken.lower()))

        def his(w: str) -> bool:
            # A clipped echo comes back slightly wrong: "bullet" for "bullets".
            return w in own or (len(w) >= 4 and bool(difflib.get_close_matches(w, own, 1, 0.8)))

        return sum(map(his, heard)) / len(heard) >= ECHO_OVERLAP

    async def handle_utterance(self, pcm: np.ndarray, from_barge: bool = False) -> None:
        async with self.busy:
            try:
                await self.state("transcribing")
                text = (await self.transcribe(to_wav(pcm))).strip()  # type: ignore[misc]
                if len(text) < 2 or text.startswith("(") or PHANTOM.search(text):
                    if from_barge:
                        await self._resume("no words in it")
                    return  # noise, not words
                log.info("heard: %r", text)
                await self.emit("voice.transcript", {"text": text})
                if self.listening:
                    # Everything he said since "rex listen", in one piece. It was asked for, so it
                    # needs no wake word; one said anyway is stripped like any other.
                    prefix = self.listen_prefix
                    self.stop_listening()
                    woken, rest = wake.gate(text)
                    body = rest if woken and rest else text
                    text = f"{prefix} {body}".strip() if prefix else body
                    log.info("listen mode: heard it all, %d words", len(text.split()))
                    self.unsaid = None
                    await self.respond(text, locked=True, speak=True)
                    return
                if len(text.split()) <= 4 and PAUSE.search(text):
                    log.info("paused")  # stay quiet; "continue" picks it up
                    return
                if self.unsaid and len(text.split()) <= 6 and CONTINUE.search(text):
                    rest, self.unsaid = self.unsaid, None
                    await self.emit("voice.reply", {"text": rest})
                    await self.say(rest, locked=True)
                    return
                if from_barge and self.is_echo(text):
                    # Proof of how loud he comes back. The learner only averages, so it would
                    # forget this within a second and let the same peak through again.
                    self.echo_floor = min(BARGE_COUPLING_MAX, max(self.echo_floor, self.barge_ratio))
                    await self._resume(f"heard his own words: {text[:40]!r}")
                    return
                text, speak = self.addressed(text)
                if text is None:
                    if from_barge:  # someone else talking, or a video: it wasn't for him, so carry on
                        await self._resume("it wasn't for him")
                    return  # not for him: before self.unsaid, so overheard talk can't wipe it
                if not text:
                    await self.emit("voice.reply", {"text": SUMMONED})
                    await self.say(SUMMONED, locked=True)
                    # The window starts once he has finished asking, not while he was talking.
                    self.awake_until = time.monotonic() + wake.SUMMON_SECONDS
                    return
                m = LISTEN_CMD.match(text) if speak else None
                if m:
                    rest = text[m.end():].strip()
                    self.start_listening(rest)
                    await self.emit("voice.reply", {"text": f"{LISTENING} Take your time, boss."})
                    if not rest:  # mid-sentence already: don't talk over him
                        await self.say(LISTENING, locked=True)
                    return
                self.unsaid = None
                out = await self.respond(text, locked=True, speak=speak)
                if speak and wake.ON and out.rstrip().endswith("?"):
                    # He asked something ("Shall I type it?"). The answer is "yeah, go ahead",
                    # which never has his name in it; without this he ignored replies to his
                    # own questions. The window opens once he has finished asking.
                    self.awake_until = max(self.awake_until, time.monotonic() + wake.QUESTION_SECONDS)
            except Exception as e:  # keep listening whatever happens
                log.exception("voice turn failed")
                await self.state("error", detail=str(e)[:160])
                await asyncio.sleep(1.5)
            finally:
                if not self.barged:  # (if you cut in, we're already capturing you)
                    self.seg.reset()
                    if self.mic:
                        self.mic.drain()  # drop anything heard while we were busy (incl. our own voice)
                    await self.state("muted" if self.muted else "listening")

    def addressed(self, text: str) -> tuple[str | None, bool]:
        """Work out what to do with something he heard.

        Returns (what to act on, whether to answer out loud). `None` means it was not for him:
        no reply, no action, and no model call either, so a television in the room is free.
        """
        if not wake.ON:
            return text, True
        woken, rest = wake.gate(text)
        if woken and not rest:
            # "Hey rex" and nothing else: he answers and keeps listening for what comes next.
            self.awake_until = time.monotonic() + wake.SUMMON_SECONDS
            return "", True
        if woken:
            self.awake_until = time.monotonic() + wake.FOLLOWUP
            return rest, True
        if self.awake_until and time.monotonic() < self.awake_until:
            self.awake_until = time.monotonic() + wake.FOLLOWUP  # the conversation continues
            return text, True
        if not wake.acts(rest):
            log.info("not for me: %r", text[:90])
            return None, False
        # An order, but he wasn't asked to discuss it. Do it and keep quiet.
        log.info("doing it without saying so: %r", rest[:90])
        return rest, False

    async def respond(self, text: str, locked: bool = False, speak: bool = True) -> str:
        """Think of a reply to `text`, then say it - unless he was told to keep it to himself."""
        if not locked:
            async with self.busy:
                return await self.respond(text, locked=True, speak=speak)
        self.false_barges = 0
        await self.state("thinking")
        piece = getattr(self.tts_obj, "piece", None) if self.tts_obj else None
        if speak and self.reply_stream and piece and self.speaker:
            out = await self.respond_live(text, piece)
        else:
            # The silent path takes the whole reply at once: there is nothing to race against
            # when nobody is going to hear it.
            out = await self.reply(text)
            log.info("reply%s: %r", "" if speak else " (unspoken)", out[:160])
            await self.emit("voice.reply", {"text": out})
            if speak and out.strip():
                await self.say(out, locked=True)
        if self.after_turn:
            await self.after_turn()
        return out

    async def respond_live(self, text: str, piece) -> str:
        """Think and talk at the same time.

        Waiting for the last token before synthesizing the first word put a second and a half of
        silence in front of every answer. Here the opening clause is sent to be spoken as soon as
        it is written, and the rest of the thinking happens behind his own voice.
        """
        from freevoice import speak_live

        said: list[str] = []
        shown = False

        async def written() -> AsyncIterator[str]:
            nonlocal shown
            async for t in self.reply_stream(text):  # type: ignore[misc]
                said.append(t)
                yield t
            out = "".join(said).strip()
            if out:
                # He is still talking; put the text on screen now rather than when he finishes.
                log.info("reply: %r", out[:160])
                await self.emit("voice.reply", {"text": out})
                shown = True

        live = getattr(self.tts_obj, "piece_live", None)
        played = await self._speak(speak_live(piece, written(), live=live))
        out = "".join(said).strip()
        if out and not shown:  # cut off before the brain finished
            log.info("reply (cut short): %r", out[:160])
            await self.emit("voice.reply", {"text": out})
        if self.interrupt.is_set() and self.keep_unsaid:
            self.spoken = out
            self.unsaid = rest_of(out, played / self.tts_rate)
            log.info("interrupted after %.1fs; %d chars unsaid", played / self.tts_rate, len(self.unsaid or ""))
        return out

    async def hush(self) -> None:
        """Cut him off mid-sentence, without leaving anything behind to "continue".

        This is for the app interrupting him rather than the boss doing it: study mode moving
        on because the next question is already on screen. The difference from a barge-in is
        what happens afterwards - there is nothing to resume, because what he was saying is no
        longer about anything that is in front of the boss.
        """
        if self.speaking:
            self.keep_unsaid = False
            self.interrupt.set()
            self.unsaid = None

    async def say(self, text: str, locked: bool = False) -> None:
        if not locked:
            async with self.busy:
                return await self.say(text, locked=True)
        if not (self.tts and self.speaker):
            return
        played = await self._speak(self.tts(text))
        if self.interrupt.is_set() and self.keep_unsaid:
            self.spoken = text
            self.unsaid = rest_of(text, played / self.tts_rate)
            log.info("interrupted after %.1fs; %d chars unsaid", played / self.tts_rate, len(self.unsaid or ""))

    async def _speak(self, pcm: AsyncIterator[bytes]) -> int:
        """Play audio as it arrives, watching the mic for you talking over him.

        Returns the number of samples played, which is how far through the reply he actually got.
        """
        await self.state("speaking")
        self.interrupt.clear()
        self.keep_unsaid = True  # until something says otherwise, a cut-off is yours to resume
        self.play_levels.clear()
        self.recent.clear()
        self.barge_n = 0
        self.play_started = 0.0
        self.speaking = True
        played = 0
        buf = b""
        try:
            async for chunk in pcm:
                buf += chunk
                usable = len(buf) - (len(buf) % (CHUNK * 2))
                for i in range(0, usable, CHUNK * 2):
                    if self.interrupt.is_set():
                        break
                    block = np.frombuffer(buf[i : i + CHUNK * 2], dtype=np.int16)
                    await self.play_block(block)
                    played += len(block)
                buf = buf[usable:]
                if self.interrupt.is_set():
                    break
            if len(buf) >= 2 and not self.interrupt.is_set():
                await self.play_block(np.frombuffer(buf[: len(buf) - len(buf) % 2], dtype=np.int16))
        except Exception as e:
            # Losing his voice shouldn't look like a crash. Say why, on screen and in the log,
            # and keep listening: the reply itself was already sent to the UI as text.
            detail = tts_failure(e)
            log.warning("text-to-speech failed: %s", detail)
            await self.state("error", detail=detail)
        finally:
            self.speaking = False
            await self.emit("voice.level", {"source": "voice", "level": 0.0})
        return played

    async def play_block(self, pcm: np.ndarray) -> None:
        if not self.play_started:
            self.play_started = time.monotonic()
        self.play_levels.append(rms(pcm))
        await self.emit("voice.level", {"source": "voice", "level": boost(rms(pcm))})
        await self.emit("voice.spectrum", {"source": "voice", "bands": spectrum(pcm, self.tts_rate)})
        await asyncio.to_thread(self.speaker.write, pcm)  # type: ignore[union-attr]

    async def set_muted(self, muted: bool) -> None:
        self.muted = muted
        self.seg.reset()
        if self.mic:
            self.mic.drain()
        if not self.busy.locked():
            await self.state("muted" if muted else "listening")


def tts_failure(e: Exception) -> str:
    """Turn a text-to-speech exception into something worth putting on screen."""
    s = str(e)
    if "quota_exceeded" in s or "credits remaining" in s:
        return "ElevenLabs credits used up: no voice until the quota resets"
    if "missing_permissions" in s:
        return "the ElevenLabs key is missing the text_to_speech permission"
    if "401" in s or "403" in s:
        return "ElevenLabs rejected the key"
    if "Timeout" in type(e).__name__ or "Connect" in type(e).__name__:
        return "couldn't reach ElevenLabs: check the internet"
    return f"{type(e).__name__}: {s[:120]}"


def rest_of(text: str, seconds: float) -> str | None:
    """Roughly what he hadn't said yet after `seconds`, starting at a sentence or clause boundary."""
    cut = int(seconds * CHARS_PER_SEC)
    if cut >= len(text) - 3:
        return None
    window = text[: cut + 1]
    best = max(window.rfind(p) for p in (". ", "? ", "! ", ", ", "; ", ": "))
    start = best + 2 if best > 0 else 0
    rest = text[start:].strip()
    return rest or None
