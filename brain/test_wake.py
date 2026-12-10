"""Tests for the wake word: what he answers, what he does quietly, and what he ignores.

The three outcomes are different on purpose, so most of these check which of the three a
sentence lands in rather than just "did it match". The expensive mistake is the third one
becoming the first: a television in the room getting a spoken reply.
"""

import os

os.environ["BOOGEYMAN_VOICE"] = "0"

import pytest  # noqa: E402

import wake  # noqa: E402


# ── being woken ──
@pytest.mark.parametrize("text,rest", [
    ("rex how far", "how far"),
    ("Rex, how far boss", "how far boss"),
    ("REX what's the weather", "what's the weather"),
    ("Rex. Tell me a joke", "Tell me a joke"),
    ("Okay Rex, open spotify", "open spotify"),
    ("Wrecks, what time is it", "what time is it"),
    ("'rex, how far", "how far"),
    ('"Rex" how far', "how far"),
])
def test_the_wake_word_wakes_him_and_is_stripped(text, rest):
    """The word itself must not reach the brain, or the model has to guess what "rex" meant."""
    assert wake.gate(text) == (True, rest)


@pytest.mark.parametrize("text", [
    "how far boss",
    "what's the weather",
    "tell me a joke",
    "rexona is a deodorant",          # starts with the letters, is not the word
    "my dog is called rex",           # the word, but not at the front
    "okay what's the weather",        # "okay" was only ever a mishearing of "kay"
    "kay how far",                    # the old name no longer wakes him
])
def test_not_being_addressed(text):
    woken, rest = wake.gate(text)
    assert woken is False
    assert rest == text, "an unwoken sentence must reach the gate unchanged"


@pytest.mark.parametrize("text", ["rex", "Rex.", "REX!", "  rex  ", "Wrecks."])
def test_a_bare_wake_word_is_a_noise_not_a_summons(text):
    """A lone "Rex" is as likely a mishearing as a call.

    Requiring a word after it removes nearly every false wake for nothing, and the cost is
    only that he can't be woken with no instruction - which does nothing anyway.
    """
    assert wake.gate(text) == (False, "")


# ── acting without being spoken to ──
@pytest.mark.parametrize("text", [
    "open spotify",
    "Open Notepad",
    "close chrome",
    "please open my browser",
    "abeg close spotify",
    "can you open the terminal",
    "type my email address",
    "delete notes.txt",
    "list my files",
    "shut down",
    "study mode",
    "quiz mode off",
    "devil mode",
    "go home",
    "next background",
    "what can you do",
])
def test_an_instruction_is_obeyed_without_being_woken(text):
    assert wake.acts(text) is True


@pytest.mark.parametrize("text", [
    "how far boss",
    "what's the weather like today",
    "I was going to open up to her about it",
    "he opened the door and left",
    "I think we should close that account",
    "the background music was too loud for me to hear",
    "I had to shut down my laptop yesterday because of it",
    "so anyway it turned out fine",
    "",
    "   ",
])
def test_ordinary_talk_is_not_an_instruction(text):
    """The anchor is doing the work: "open" in the middle of a sentence is just a word."""
    assert wake.acts(text) is False


@pytest.mark.parametrize("text,acts", [
    ("background off", True),
    ("shut down", True),
    ("study mode", True),
    # The same words in something that is plainly a sentence about his day.
    ("the background music was too loud for me to hear", False),
    ("I had to shut down my laptop yesterday because of it", False),
])
def test_the_unanchored_patterns_only_count_in_a_short_sentence(text, acts):
    """MODE isn't anchored, so it gets the length guard commands.py uses for the same reason."""
    assert wake.acts(text) is acts


def test_the_anchor_is_what_makes_this_safe():
    """Same verb, same object; only the position differs."""
    assert wake.acts("open the terminal") is True
    assert wake.acts("I was about to open the terminal") is False


# ── the two gates are separate ──
def test_an_instruction_still_is_not_a_reason_to_talk():
    """"Open Spotify" gets Spotify opened, not a sentence about Spotify being opened."""
    woken, rest = wake.gate("open spotify")
    assert woken is False and wake.acts(rest) is True


def test_being_woken_does_not_require_an_instruction():
    woken, rest = wake.gate("rex how far")
    assert woken is True and wake.acts(rest) is False


# ── how Whisper hears "rex", and greetings in front of it ──
@pytest.mark.parametrize("text,rest", [
    ("Hello Rex, open Spotify.", "open Spotify."),
    ("Hey Rex, what time is it", "what time is it"),
    ("Recs, how far", "how far"),
    ("Rax, play some music", "play some music"),
    ("hey wrecks tell me a joke", "tell me a joke"),
])
def test_misheard_and_greeted_wake_words(text, rest):
    assert wake.gate(text) == (True, rest)


@pytest.mark.parametrize("text", ["Hey, Rex.", "Hey, Wrecks.", "hello rex", "Hey Rex!"])
def test_a_greeted_name_alone_is_a_summons(text):
    """"Hey rex" is somebody calling him, unlike a bare "rex": he answers and waits."""
    assert wake.gate(text) == (True, "")


@pytest.mark.parametrize("text", ["hey there", "hello everyone", "keys are on the table"])
def test_greetings_alone_still_do_not_wake_him(text):
    assert wake.gate(text) == (False, text)


@pytest.mark.parametrize("text,rest", [
    ("Yes rex, check it and confirm for me.", "check it and confirm for me."),
    ("So rex, install one of them for me.", "install one of them for me."),
    ("Okay so rex, go ahead", "go ahead"),
])
def test_a_filler_before_the_wake_word(text, rest):
    """Said without thinking in front of a name: each of these is still for him."""
    assert wake.gate(text) == (True, rest)


@pytest.mark.parametrize("text", ["So I typed the password and it's telling me it's", "yeah that was okay"])
def test_a_filler_alone_does_not_wake_him(text):
    assert wake.gate(text)[0] is False
