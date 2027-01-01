"""Checks of the record entries through the binding.

The entries are ob_plan, ob_build_key, ob_publish, ob_published and ob_store. Each answers its
record, and a malformed text is refused by name with the step in front of the record's own
sentence; a NULL or a value that is not text never reaches the library. Run through
test_binding.py, which names the cpu library's folder (ob_publish is the one entry that
needs a library).
"""

import json
import os
import tempfile

# a roster whose two rows are served by one backend: a device target and a host target
ROSTER = {
    "aeries": [
        {
            "name": "a_b",
            "shown": "a-b",
            "targets": [
                {"request": "x", "entry": "device"},
                {"request": "y", "entry": "host"},
            ],
        }
    ]
}
# the inputs of a build key: the identity and machine key of each step, the requests and the dumps
KEY_INPUTS = {"steps": [{"identity": "i", "machine_key": "m"}], "requests": ["r"], "dumps": ["d"]}
# the inputs of a publish, naming the files of `work`
PUBLISH_INPUTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "components",
    "lowering",
    "tests",
    "data",
    "publish_inputs.json",
)


def work_files(work):
    """Write the files the publish inputs name under work and return the inputs text."""
    os.makedirs(work)
    for name in ("linked.so", "k.c", "k.o", "k.img.src", "k.img"):
        with open(os.path.join(work, name), "w") as out:
            out.write(name)
    with open(PUBLISH_INPUTS) as source:
        return source.read().replace("{work}", work)


def refused_by_name(o, raises, what, call, step, code, words):
    """Call must raise NotWritten with the code, its text starting with the step, naming words."""
    e = raises(o.NotWritten, call, what)
    assert e.code == code and str(e).startswith(step + ": "), (what, e.code, str(e))
    for word in words:
        assert word in str(e), (what, word, str(e))
    return e


def run_plan_and_key(done, raises, o, c):
    """The two entries that answer from their texts alone."""
    plan = json.loads(c.backend_plan(json.dumps(ROSTER), json.dumps(["y", "x"])))
    assert plan["steps"] == [
        {"target": "x", "aerie": "a_b", "backend": "a-b"},
        {"target": "y", "aerie": "a_b", "backend": "a-b"},
    ], plan
    assert (plan["linker"], plan["linker_backend"]) == ("a_b", "a-b"), plan
    assert (plan["loads"], plan["loads_backend"]) == ("a_b", "a-b"), plan
    done.append(
        "backend_plan: the steps in target-id order whatever the order asked, "
        "each its target and backend"
    )
    both = json.loads(json.dumps(ROSTER))
    both["aeries"][0]["targets"][1]["entry"] = "device"
    refused_by_name(
        o,
        raises,
        "backend_plan: two device targets are refused",
        lambda: c.backend_plan(json.dumps(both), json.dumps(["x", "y"])),
        "plan",
        "bad_request",
        ["'x'", "'y'", "both enter on the device; a build holds one device target"],
    )
    refused_by_name(
        o,
        raises,
        "backend_plan: a roster that is not JSON is refused by name",
        lambda: c.backend_plan("{", "[]"),
        "plan",
        "bad_request",
        ["roster"],
    )
    key = json.loads(c.backend_build_key(json.dumps(KEY_INPUTS)))["key"]
    assert len(key) == 64 and set(key) <= set("0123456789abcdef"), key
    assert key == json.loads(c.backend_build_key(json.dumps(KEY_INPUTS)))["key"]
    other = {**KEY_INPUTS, "requests": ["r2"]}
    assert key != json.loads(c.backend_build_key(json.dumps(other)))["key"], (
        "a request moved no key"
    )
    done.append("backend_build_key: 64 hex digits, one per inputs, another for another request")
    refused_by_name(
        o,
        raises,
        "backend_build_key: inputs without their steps are refused by name",
        lambda: c.backend_build_key("{}"),
        "build_key",
        "bad_request",
        ["steps"],
    )


def run_store(done, raises, o, c, lib, scratch):
    """Publish, read back, reset: the three entries over one build."""
    inputs = work_files(os.path.join(scratch, "work"))
    root = os.path.join(scratch, "root")
    folder = os.path.join(root, "builds", json.loads(inputs)["key"])
    answer = c.backend_publish(lib, inputs, root)
    with open(os.path.join(folder, "published.json")) as written:
        record = written.read()
    stated = json.loads(answer)
    assert stated.pop("place") == folder and json.dumps(stated, separators=(",", ":")) == record
    assert stated["key"] == json.loads(inputs)["key"], answer
    done.append("backend_publish: the answer is the record the place holds, with its place")
    assert c.backend_published(folder, "{}") == answer
    done.append("backend_published: the record of the build, as the publish answered it")
    assert c.backend_published(root, json.dumps({"key": stated["key"]})) == answer
    assert c.backend_published(root, '{"key": "nobody"}') == '{"place":null}'
    done.append("backend_published: a key reads its place under the root; an absent key has none")
    assert c.backend_publish(lib, inputs, root) == answer
    done.append("backend_publish: a second publish of one key answers the first")
    mine = os.path.join(scratch, "mine")
    later = inputs.replace(stated["key"], "d4" * 32).replace('"where":"store"', '"where":"folder"')
    sooner = inputs.replace('"where":"store"', '"where":"folder"')
    first = json.loads(c.backend_publish(lib, sooner, mine))
    second = json.loads(c.backend_publish(lib, later, mine))
    assert first["place"] != second["place"]
    assert not os.path.exists(os.path.join(mine, "store.json"))
    read = json.loads(c.backend_published(mine, '{"unit": "k"}'))
    assert read["key"] == second["key"], read
    assert json.loads(c.backend_published(mine, json.dumps({"key": first["key"]}))) == first
    refused_by_name(
        o,
        raises,
        "backend_published: a work folder of two builds is refused when no kernel is named",
        lambda: c.backend_published(mine, "{}"),
        "published",
        "io",
        ["holds 2 builds", "name the kernel"],
    )
    done.append(
        "backend_publish, backend_published: a work folder holds many builds; a unit reads its last"
    )
    refused_by_name(
        o,
        raises,
        "backend_published: a folder without a build is refused by name",
        lambda: c.backend_published(os.path.join(scratch, "nothing"), "{}"),
        "published",
        "io",
        ["holds no published.json"],
    )
    refused_by_name(
        o,
        raises,
        "backend_publish: inputs without their where are refused by name",
        lambda: c.backend_publish(lib, "{}", root),
        "publish",
        "bad_request",
        ["where"],
    )
    refused_by_name(
        o,
        raises,
        "backend_store: an operation the store does not answer is refused by name",
        lambda: c.backend_store("stats", root),
        "store",
        "bad_request",
        ["stats", "reset"],
    )
    removed = json.loads(c.backend_store("reset", root))["removed"]
    assert "builds" in removed and not os.path.exists(folder), removed
    done.append("backend_store: reset removes the builds it wrote and answers their folders")


def run_arguments(done, raises, c, lib):
    """A value that is not text, or none, is refused before the library is reached."""
    from_python = (
        ("backend_plan", lambda v: c.backend_plan(v, "[]")),
        ("backend_build_key", lambda v: c.backend_build_key(v)),
        ("backend_published", lambda v: c.backend_published(v, "{}")),
        ("backend_published ask", lambda v: c.backend_published("folder", v)),
        ("backend_store", lambda v: c.backend_store(v, "root")),
        ("backend_publish", lambda v: c.backend_publish(lib, v, "folder")),
    )
    for name, call in from_python:
        for value in (None, 1, 2.5, ["{}"]):
            raises(TypeError, lambda call=call, value=value: call(value), f"{name}: {value!r}")
    done.append("the record entries refuse a NULL and a value that is not text with a TypeError")


def run_sized_texts(done, raises, c, lib):
    """A text that crosses with its length is one str: bytes are refused on every sized entry."""
    sized = (
        ("backend_lower", lambda v: c.backend_lower(lib, v, "", "{}")),
        ("backend_lower request", lambda v: c.backend_lower(lib, "", "", v)),
        ("backend_build", lambda v: c.backend_build(lib, v, "root")),
        ("backend_link parts", lambda v: c.backend_link(lib, v, "[]", "name", "root")),
        ("backend_link answer", lambda v: c.backend_link(lib, "[]", v, "name", "root")),
        ("backend_merge", lambda v: c.backend_merge(lib, v)),
        ("backend_raise", lambda v: c.backend_raise(lib, v)),
        ("backend_publish", lambda v: c.backend_publish(lib, v, "folder")),
    )
    for name, call in sized:
        raises(TypeError, lambda call=call: call(b"{}"), f"{name}: bytes")
    done.append("every sized text entry refuses bytes with a TypeError")


def run(done, raises, o, c, lib_path):
    """All rows of the record entries over a library opened from lib_path, closed at the end."""
    lib = c.backend_open(lib_path)
    run_plan_and_key(done, raises, o, c)
    with tempfile.TemporaryDirectory() as scratch:
        run_store(done, raises, o, c, lib, scratch)
    run_arguments(done, raises, c, lib)
    run_sized_texts(done, raises, c, lib)
    c.backend_close(lib)
