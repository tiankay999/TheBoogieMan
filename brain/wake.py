"""The wake word: he hears everything, and speaks only when he is spoken to.

A microphone in a room picks up the television, a phone call, somebody else's conversation and
half of what the boss mutters to himself. Answering all of it out loud is worse than useless.
So by default he says nothing, and a sentence only gets a spoken reply when it opens with the
wake word: "rex, how far" is for him, "how far" is not.

Two gates, not one, because "be quiet" and "do nothing" are different requests:

  * **Speaking** is gated by the wake word.
  * **Acting** is gated by whether the sentence is an instruction at all. "Open Spotify" opens
    Spotify, and says nothing about it, because he was told to do a thing and announcing it
    adds nothing. Ambient talk matches neither gate and costs nothing at all: no model call is
    made, so overhearing a film does not spend his quota.

The instruction test is anchored at the start of the sentence, and that anchoring is the whole
safety argument. "Open the terminal" is an order; "I was going to open up to her about it"
begins with "I" and is ignored, even though it contains "open". Overhearing an order aimed at
somebody else is the one thing this can still get wrong, which is why acting stays limited to
what hands.py already refuses to do damage with.

A bare wake word on its own does nothing. "Rex." alone is as likely a mishearing as a call, and
requiring at least one word after it removes nearly every false wake for free.
"""

from __future__ import annotations

import os
import re

# "rex" is his name. The rest are what Whisper makes of a short "rex" said quickly: it has no
# context to go on, so a lone name comes back as a near-sound-alike about as often as right.
WORDS = [
    w.strip()
    for w in os.environ.get("BOOGEYMAN_WAKE", "rex,wrecks,recs,rax,rexx,reks").split(",")
    if w.strip()
]
ON = os.environ.get("BOOGEYMAN_WAKE_WORD", "1").lower() not in ("0", "off", "false", "no")
# Seconds after a spoken answer during which he keeps replying without being woken again, so a
# real back-and-forth doesn't need the word every time. 0 (the default) means every sentence
# needs it, which is the quietest and the least surprising.
FOLLOWUP = float(os.environ.get("BOOGEYMAN_WAKE_FOLLOWUP", "0"))

# Leading punctuation is allowed because speech-to-text likes to open with one, and the
# trailing class eats the comma in "Rex, open Spotify".
# People call a name with a greeting in front of it: "hey rex", "hello rex". The greeting is
# optional, and remembered, because "hey rex" on its own is a real summons.
GREET = r"(?P<greet>(?:hey|hi|hello|yo|oya|ay)[\s,.!]+)?"
# Words people put in front of a name without thinking: "Okay Rex, check it", "So rex, install
# it". Each of those was dropped as not meant for him. Only these, and only right before the
# wake word, so "so I typed the password" still isn't a summons.
FILLER = r"(?:(?:yes|yeah|yea|so|but|and|oh|now|alright|right|okay|ok)(?:\s+so)?[\s,.!]+)?"
WAKE = re.compile(
    r"^[\s\"'(\[-]*" + FILLER + GREET + r"(?:" + "|".join(re.escape(w) for w in WORDS) + r")\b[\s,.:;!?\"')\]-]*",
    re.I,
)
# How long after a bare "hey rex" he takes the next sentence as meant for him.
SUMMON_SECONDS = 10.0
# How long after he asks a question he takes the answer without being woken again.
QUESTION_SECONDS = float(os.environ.get("BOOGEYMAN_WAKE_QUESTION", "15"))

# An instruction looks like an instruction: it starts with a verb. Anchored on purpose - see
# the note up top about why that anchor is doing the real work.
ACT = re.compile(
    r"^(?:please\s+|abeg\s+|now\s+|just\s+|can\s+you\s+|could\s+you\s+|i\s+want\s+you\s+to\s+)*"
    # No "continue" or "resume": picking up an answer he was cut off mid-way through is handled
    # before this gate is ever reached, and there is no tool behind either word, so letting them
    # through only buys a model call that does nothing.
    r"(open|launch|start|boot|run|execute|close|quit|exit|leave|kill|shut|stop|end|disable|"
    r"pause|play|type|write|enter|create|make|new|save|delete|remove|trash|"
    r"list|show|tell|read|look|watch|study|revise|switch|go|take|bring|turn|set|change|put|"
    r"clear|reset|wipe|forget|remember|research|search|find|google|mute|unmute|help|next|"
    r"minimi[sz]e|maximi[sz]e|focus|select|click|press)\b",
    re.I,
)

# Said anywhere in a short sentence, these are unmistakably aimed at him, so they don't need
# the verb-first shape. "Study mode" is nobody's small talk, but it is also not a sentence that
# starts with a verb, so ACT above would miss it.
MODE = re.compile(
    r"\b((study|quiz|revision|work|devil|focus)\s*mode|mode\s*(on|off)|normal\s*screen|"
    r"shut\s*down|(background|wallpaper)\s*(on|off|next)|what\s*can\s*you\s*do)\b",
    re.I,
)
# MODE is not anchored, so it needs the same guard commands.py puts on its own unanchored
# patterns: only a short sentence is an instruction. Without it, "the background music was too
# loud for me to hear" changes his wallpaper, and "I had to shut down my laptop yesterday" asks
# whether he should close himself. Found by a test, which is the only way these ever turn up.
MODE_WORDS = 6


def gate(text: str) -> tuple[bool, str]:
    """Split a heard sentence into "is this for him?" and "what did he actually say?".

    Returns (woken, text). The wake word itself is stripped, because "rex open Spotify" should
    reach the brain as "open Spotify" - leaving it in means the model has to guess whether
    "rex" was a name, a typo or a yes.
    """
    m = WAKE.match(text)
    if not m:
        return False, text
    rest = text[m.end() :].strip()
    if rest:
        return True, rest
    # A bare "rex" may be a noise, not a summons. "Hey rex" is a summons: (True, "").
    return (True, "") if m.group("greet") else (False, "")


def acts(text: str) -> bool:
    """Is this worth doing something about, even though he wasn't addressed?"""
    t = text.strip()
    if not t:
        return False
    if ACT.match(t):
        return True
    return len(t.split()) <= MODE_WORDS and bool(MODE.search(t))
