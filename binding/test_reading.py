"""The reading form of a graph through the binding: `Ctx.reading(roots, words)`.

The oracle is the recorded reading of the IR's own tree: the dump of a kernel, its reading in
the IR's own words and its reading under a front end's words table are files of that tree's
tests, so the binding is compared with text it did not make. The tree is RAPTOR (default: the
sibling folder).

Run: PYTHONPATH=<binding>/build <python> test_reading.py
"""

import json
import os

import _aerie as o

HERE = os.path.dirname(os.path.abspath(__file__))
RAPTOR = os.environ.get("RAPTOR") or os.path.join(HERE, "..", "..", "raptor")
DATA = os.path.join(RAPTOR, "rs", "ir", "tests", "data", "reading")


def recorded(name):
    """The text of the file `name` of the recorded readings."""
    with open(os.path.join(DATA, name), encoding="utf-8") as source:
        return source.read()


def loaded(kernel):
    """A fresh context holding the recorded dump of `kernel`, and its roots."""
    ctx = o.Ctx()
    return ctx, ctx.load(recorded(f"{kernel}.dump"))


def refusal(roots, ctx, table):
    """The exception of a words table the reading refuses."""
    try:
        ctx.reading(roots, table)
    except o.NotWritten as why:
        return why
    raise AssertionError(f"{table}: not refused")


def test_the_ir_words_are_printed_when_no_table_is_given():
    """Without a table the reading is the IR's own words; an empty object is the same."""
    ctx, roots = loaded("f32")
    want = recorded("f32.ir.txt")
    assert ctx.reading(roots, "") == want, ctx.reading(roots, "")
    assert ctx.reading(roots, "{}") == want


def test_a_words_table_prints_its_words():
    """The front end's table, as the recorded file holds it, gives the recorded reading."""
    ctx, roots = loaded("f32")
    assert ctx.reading(roots, recorded("words.json")) == recorded("f32.txt")


def test_a_refused_table_arrives_with_its_sentence():
    """A table that is not an object, or repeats a dtype word, is refused by name."""
    ctx, roots = loaded("f32")
    assert "words: not a JSON object" in str(refusal(roots, ctx, "[]"))
    twice = json.dumps({"dtype": {"i32": "int32", "int32": "int32"}})
    why = str(refusal(roots, ctx, twice))
    assert 'words: "dtype" prints "int32" for "i32" and "int32"' in why, why
    assert isinstance(refusal(roots, ctx, "[]"), ValueError)


def run(done):
    """Run every check, noting each in `done`; returns the number run."""
    tests = [t for name, t in sorted(globals().items()) if name.startswith("test_")]
    for check in tests:
        check()
        done.append(f"reading: {check.__name__.removeprefix('test_').replace('_', ' ')}")
    return len(tests)


if __name__ == "__main__":
    print(f"test_reading: {run([])} checks passed")
