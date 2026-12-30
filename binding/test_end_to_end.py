"""One kernel through the cpu library's folder, from Python only, on the real host compiler.

The caller knows nothing of the target: the manifest, `machine`, `lower`, one `build` for each
unit, `merge`, `set_text`, `link`, `state`. It hands each answer on as given and reads no card,
no compiler identity and no flag. A cuda folder on a machine with no device tool answers `machine`
with `tools_absent` and refuses `build` by name; on a machine with one it states the tool and builds
a device unit.
"""

import ctypes
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading

import numpy as np

LEAF = (
    "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '%s'), ('quantity', None), "
    "('wire_index', 0), ('sorted', False))"
)
ADD = "(('kind', 'add'), ('literal', None))"
ASSIGN = "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'))"
REQUEST = {
    "name": "axpb",
    "precision": "Float64",
    "target": "host",
    "kind": {"guard": "Default", "active_set": False, "sink": "Plain"},
    "body": {"Plain": {"name": "axpb", "sinks": [3], "declared": [], "exempt": []}},
}


# The one backend a platform has no wheel for: the cuda wheel is built with a CUDA toolkit, on
# Linux only (ci/wheels.py). Its folder may be absent there and nowhere else; cpu is never optional.
NO_WHEEL = {"darwin": {"cuda"}}


def library_of(folder):
    """Return the manifest of an AERIE folder and the path of the library it holds."""
    with open(os.path.join(folder, "aerie.json")) as manifest_file:
        manifest = json.load(manifest_file)
    ext = "dylib" if sys.platform == "darwin" else "so"
    return manifest, os.path.join(folder, f"libaerie_{manifest['name']}.{ext}")


def exported(path):
    """Return the names of the global symbols the library at `path` defines."""
    version = subprocess.run(["nm", "--version"], capture_output=True, text=True).stdout
    # GNU nm has no -U and the macOS nm has no --defined-only
    defined = ["-g", "--defined-only"] if "GNU" in version else ["-gU"]
    shown = subprocess.run(["nm", *defined, path], capture_output=True, text=True, check=True)
    return {line.split()[-1].lstrip("_") for line in shown.stdout.splitlines() if line.strip()}


class ManagedTensor(ctypes.Structure):
    """The leading members of a DLPack 1.0 managed tensor, up to its data pointer."""

    _fields_ = [
        ("version", ctypes.c_uint32 * 2),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
    ]


def data_of(capsule):
    """Return the address of the memory of a plane's DLPack capsule, valid while it is alive."""
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return ManagedTensor.from_address(get(capsule, b"dltensor_versioned")).data


def samples(capsule, count):
    """Return the float64 memory of a plane's DLPack capsule as a ctypes array of `count` samples.

    The array reads and writes the plane's own memory and is valid while the capsule is alive.
    """
    return (ctypes.c_double * count).from_address(data_of(capsule))


def run_through_runtime(o, lib, library, unit):
    """Load the linked unit through the cpu library's runtime, run it on planes, compare with a + b.

    The oracle is plain Python: the sum of two floats, which is the one rounding the unit does.
    """
    count = 8
    a_values = [0.5 * i for i in range(count)]
    b_values = [3.0 * i - 1.25 for i in range(count)]
    door = o.Door(lib)
    loaded = door.unit_load(library, unit["meta"]["name"], bytes.fromhex(unit["meta"]["digest"]))
    # the unit's slots in its meta order: y (written), a, b
    planes = [door.plane_new([count], 2, 64, flags=o.EG_PLANE_ZERO) for _ in range(3)]
    capsules = [door.plane_dlpack(plane, (1, 0)) for plane in planes]
    y_samples, a_samples, b_samples = (samples(capsule, count) for capsule in capsules)
    for i in range(count):
        a_samples[i], b_samples[i] = a_values[i], b_values[i]
    plan = door.plan_new(loaded, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, count)
    door.bind(plan, [0, 1, 2], planes)
    assert door.launch(plan) >= 1
    assert list(y_samples) == [a + b for a, b in zip(a_values, b_values)], list(y_samples)

    # an array that exports DLPack states its layout without being taken as a plane
    class Exporter:
        """An array that exports DLPack and nothing else: the tensor of the first plane."""

        def __dlpack__(self, *, max_version=None, stream=None):
            return door.plane_dlpack(planes[0], max_version)

    layout = door.array_layout(Exporter())
    assert (layout["shape"], layout["strides"], layout["dtype"]) == ((count,), None, (2, 64, 1))
    assert layout["device"][0] == 1 and layout["read_only"] is False, layout
    # a kernel that finishes nothing, takes no steps and picks no branch has no counter to read
    assert door.plan_counters(plan) == {"finished": None, "steps": None, "mix": ()}
    # the same range in two even parts runs every sample once: the values of the whole range
    for i in range(count):
        y_samples[i] = 0.0
    serial, compensated = o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED
    halves = door.plan_new(loaded, serial, compensated, count, split_evenly=2)
    door.bind(halves, [0, 1, 2], planes)
    assert door.launch(halves) >= 1
    assert list(y_samples) == [a + b for a, b in zip(a_values, b_values)], list(y_samples)
    try:
        door.plan_new(
            loaded, serial, compensated, count, part_base=[0], part_count=[count], split_evenly=2
        )
    except ValueError as two_ways:
        assert "two ways to partition" in str(two_ways)
    else:
        raise AssertionError("split_evenly beside part_base and part_count was accepted")
    door.ctx_free()


# The stack a thread is asked to have for the refused launch. A system grants a few kilobytes more
# (143,360 bytes on macOS) and may hand a thread a reused stack up to four times the size asked,
# so the row asks the unit's measured need to pass four times this by the runtime's own reserve.
SMALL_THREAD = 128 * 1024
# The stack the runtime keeps beside the unit's own on the calling thread.
RESERVE = 65536
# The steps of the chain: an unoptimised build keeps their values of 4,100 doubles in frames,
# which makes the measured stack large.
CHAIN_STEPS = 6


def chain_dump():
    """The dump of y = the last entry of the steps over j, each step x + x or x * x in turn."""
    leaf = LEAF % "j"
    lines = ["raptor.ir.dump/3", f"n|Leaf|f64|(4100,)|None|()|{leaf[:-1]}, ('axes', ()))"]
    for k in range(CHAIN_STEPS):
        kind = "mul" if k % 2 else "add"
        lines.append(f"n|Op|f64|(4100,)|None|(#{k}, #{k})|(('kind', '{kind}'), ('literal', None))")
    lines += [
        f"n|Op|f64|()|None|(#{CHAIN_STEPS},)|(('kind', 'component'), ('literal', (4099,)))",
        f"n|Assign|f64|()|None|(#{CHAIN_STEPS + 1},)|"
        "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))",
        f"root|#{CHAIN_STEPS + 2}",
        "",
    ]
    return "\n".join(lines)


def chain_value(x):
    """The value the chain gives for the last entry `x` of j: exact, as `x` is a power of two."""
    for k in range(CHAIN_STEPS):
        x = x * x if k % 2 else x + x
    return x


def run_large_stack_on_a_small_thread(o, c, lib, folder, done):
    """Launch a unit with a large measured stack from a thread too small for it, then from main.

    The unoptimised build of the chain keeps its steps in frames; the build answer measures the
    sum of its frames, the link states it, and the runtime keeps its reserve beside it: from a
    thread asked for 128 KiB the launch is refused with the runtime's words naming the unit, what
    it needs and what is left, and nothing ran; from the main thread it runs to the exact values.
    """
    count = 4
    root = tempfile.mkdtemp(prefix="aerie_stack_")
    ask = {"target": "host", "options": {}, "opt_level": "O0", "root": root}
    machine = json.loads(c.backend_machine(lib, json.dumps(ask)))
    request = {
        **REQUEST,
        "name": "chain",
        "machine": machine,
        "exports_block": False,
        "planes": ["j", "y"],
        "body": {
            "Plain": {"name": "chain", "sinks": [CHAIN_STEPS + 2], "declared": [], "exempt": []}
        },
    }
    answer = json.loads(c.backend_lower(lib, chain_dump(), "", json.dumps(request)))
    (unit,) = answer["units"]
    text = next(t for t in unit["texts"] if t["key"] == "host")["text"]
    name = unit["meta"]["name"]
    asked = {"name": name, "key": "host", "text": text, "machine": json.dumps(machine)}
    built = json.loads(c.backend_build(lib, json.dumps(asked), root))
    measured = built["figures"]["stack_bytes"]
    needed = measured + RESERVE
    # the margin is computed from the measurement: the need passes the largest stack a thread
    # asked for SMALL_THREAD may be handed, with the reserve to spare
    margin = needed - 4 * SMALL_THREAD
    assert margin >= RESERVE, (built["figures"], needed, margin)
    ext = "dylib" if sys.platform == "darwin" else "so"
    library = json.loads(
        c.backend_link(lib, json.dumps([built]), json.dumps([answer]), f"libstack.{ext}", root)
    )["library"]
    door = o.Door(lib)
    loaded = door.unit_load(library, name, bytes.fromhex(unit["meta"]["digest"]))
    last = np.array([0.5, 1.0, 0.25, 2.0])
    # a plane of a slot with a shape holds the shape's axes first and the samples last
    j = np.zeros((4100, count))
    j[-1, :] = last
    y = np.full(count, -1.0)
    plan = door.plan_new(loaded, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, count)
    door.bind(plan, [0, 1], [door.plane_wrap(y), door.plane_wrap(j)])
    caught = []

    def launch():
        try:
            door.launch(plan)
        except o.Fault as e:
            caught.append(str(e))

    previous = threading.stack_size(SMALL_THREAD)
    try:
        thread = threading.Thread(target=launch)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(previous)
    (words,) = caught
    head = f"{name}: its host functions need {needed} bytes of stack and this thread has "
    assert words.startswith(head), (words, head)
    assert words.endswith(" left; launch it from a thread with more stack"), words
    left = int(words[len(head) :].split(" ", 1)[0])
    assert left < needed, (left, needed)
    assert list(y) == [-1.0] * count, list(y)
    door.launch(plan)
    assert list(y) == [chain_value(x) for x in last], list(y)
    done.append(
        f"end to end: a unit whose unoptimised stack measures {measured} bytes is refused "
        f"from a {SMALL_THREAD // 1024} KiB thread ({needed} needed, {left} left, {margin} past "
        "four times the thread) and nothing ran; "
        "from the main thread it runs to the exact values"
    )


def run_scratch_kernel(o, c, lib, machine, folder, done):
    """Build a host kernel whose wide values live in the scratch the runtime hands each thread, load
    it and run it serially and on a team, and compare with the exact value.

    With `u` the 33 entries of the sample's `a`, `o = outer(u, u)`, `p1 = o @ o`, `p2 = p1 @ p1` and
    `p3 = p2 @ p2`, the kernel is `y = p3[0, 0]`. Each product reads its operand twice, so the
    function keeps four matrices of 33 x 33 doubles, more than the 32 KiB a function keeps in its
    own frame. Every entry of a product is 33 times the square of its operand's entry, a sum of
    equal terms of a small dyadic number (`a` is 0, 0.5 or 1), so any order of the sum gives these
    bits. The unit states the figure its text exports and the runtime compares the two at load, so
    the load row is the check that the relay is whole.
    """
    count = 8
    root = tempfile.mkdtemp(prefix="aerie_scratch_")
    leaf = LEAF % "a"
    column = (
        "Op|f64|(33,)|None|(" + ", ".join(["#0"] * 33) + ")|(('kind', 'vec'), ('literal', None))"
    )
    dump = "\n".join(
        [
            "raptor.ir.dump/3",
            f"n|Leaf|f64|()|None|()|{leaf[:-1]}, ('axes', ()))",
            f"n|{column}",
            "n|Op|f64|(33, 33)|None|(#1, #1)|(('kind', 'outer'), ('literal', None))",
            "n|Op|f64|(33, 33)|None|(#2, #2)|(('kind', 'mm'), ('literal', None))",
            "n|Op|f64|(33, 33)|None|(#3, #3)|(('kind', 'mm'), ('literal', None))",
            "n|Op|f64|(33, 33)|None|(#4, #4)|(('kind', 'mm'), ('literal', None))",
            "n|Op|f64|()|None|(#5,)|(('kind', 'component'), ('literal', (0, 0)))",
            "n|Assign|f64|()|None|(#6,)|"
            "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))",
            "root|#7",
            "",
        ]
    )
    request = {
        **REQUEST,
        "name": "scratch_rows",
        "machine": machine,
        "exports_block": False,
        "planes": ["a", "y"],
        "body": {"Plain": {"name": "scratch_rows", "sinks": [7], "declared": [], "exempt": []}},
    }
    answer = json.loads(c.backend_lower(lib, dump, "", json.dumps(request)))
    (unit,) = answer["units"]
    facts = {f["name"]: f.get("value") for f in unit["meta"]["targets"][0]["facts"]}
    stated = facts.get("host_scratch_bytes")
    assert stated is not None and stated > 32768, facts
    assert set(facts) == {"host_scratch_bytes"}, facts
    roster = c.backend_roster(json.dumps([folder]))
    plan = json.loads(c.backend_plan(roster, json.dumps(["host"])))
    merged = json.loads(c.backend_merge(lib, json.dumps({"plan": plan, "answers": [answer]})))
    builds = [
        json.loads(c.backend_build(lib, json.dumps(b["ask"]), root)) for b in merged["builds"]
    ]
    ext = "dylib" if sys.platform == "darwin" else "so"
    library = json.loads(
        c.backend_link(lib, json.dumps(builds), json.dumps([merged]), f"libscratch.{ext}", root)
    )["library"]
    entry = unit["meta"]["targets"][0]["entry"]
    exported_bytes = ctypes.c_uint64.in_dll(ctypes.CDLL(library), f"{entry}_scratch_bytes").value
    assert exported_bytes == stated, (exported_bytes, stated)
    door = o.Door(lib)
    loaded = door.unit_load(library, unit["meta"]["name"], bytes.fromhex(unit["meta"]["digest"]))
    names = [slot["name"] for slot in unit["meta"]["body"]["slots"]]
    inputs = [0.5 * (i % 3) for i in range(count)]

    def product(entry):
        return 33 * entry * entry

    wanted = [product(product(product(a * a))) for a in inputs]
    for structure in (o.EG_STRUCTURE_HOST_SERIAL, o.EG_STRUCTURE_HOST_TEAM):
        planes = [door.plane_new([count], 2, 64, flags=o.EG_PLANE_ZERO) for _ in names]
        views = {n: door.plane_dlpack(p, (1, 0)) for n, p in zip(names, planes)}
        samples(views["a"], count)[:] = inputs
        run = door.plan_new(loaded, structure, o.EG_REDUCE_COMPENSATED, count)
        door.bind(run, list(range(len(names))), planes)
        door.launch(run)
        got = list(samples(views["y"], count))
        assert got == wanted, (structure, got, wanted)
    done.append(
        f"end to end: a host unit with {stated} bytes of scratch per thread loads against its "
        "library's constant and runs serially and on a team to the exact values"
    )


def run_over_caller_map(o, c, lib, machine, make_nodes, folder, done):
    """Build y = a + b over a set of samples the caller lists and load it (a checked unit is not
    refused), run it with every word in range, then with one word outside the samples.

    The oracle is plain Python: a listed sample holds a + b, any other sample stays zero. The launch
    with a word outside answers FAULT, and the reason names the unit and the word.
    """
    count = 8
    root = tempfile.mkdtemp(prefix="aerie_map_")
    cx, nodes, sinks = make_nodes()
    kind = {"guard": "Default", "active_set": False, "samples": {"bits": 64, "prefix": False}}
    request = {
        **REQUEST,
        "kind": {**kind, "sink": "Plain"},
        "machine": machine,
        "exports_block": False,
    }
    request["body"] = {"Plain": {**REQUEST["body"]["Plain"], "sinks": sinks}}
    answer = json.loads(cx.backend_lower(lib, cx.dump(nodes), "", json.dumps(request)))
    (unit,) = answer["units"]
    names = [slot["name"] for slot in unit["meta"]["body"]["slots"]]
    assert names.count("active_fault") == 1, names
    roster = c.backend_roster(json.dumps([folder]))
    plan = json.loads(c.backend_plan(roster, json.dumps(["host"])))
    merged = json.loads(c.backend_merge(lib, json.dumps({"plan": plan, "answers": [answer]})))
    builds = [
        json.loads(c.backend_build(lib, json.dumps(b["ask"]), root)) for b in merged["builds"]
    ]
    ext = "dylib" if sys.platform == "darwin" else "so"
    linked = json.loads(
        c.backend_link(lib, json.dumps(builds), json.dumps([merged]), f"libmap.{ext}", root)
    )
    door = o.Door(lib)
    loaded = door.unit_load(
        linked["library"], unit["meta"]["name"], bytes.fromhex(unit["meta"]["digest"])
    )
    # the caller binds every slot but the fault cells, which the door makes
    bound = [at for at, name in enumerate(names) if name != "active_fault"]
    values = {"a": [0.5 * i for i in range(count)], "b": [3.0 * i - 1.25 for i in range(count)]}

    def launched(words, then=None):
        planes, views = [], {}
        for at in bound:
            name = names[at]
            if name == "active_map":
                plane = door.plane_new([len(words)], 0, 64, flags=o.EG_PLANE_ZERO)
            elif name == "active_count":
                plane = door.plane_new([1], 1, 32, flags=o.EG_PLANE_ZERO)
            else:
                plane = door.plane_new([count], 2, 64, flags=o.EG_PLANE_ZERO)
            views[name] = (plane, door.plane_dlpack(plane, (1, 0)))
            planes.append(plane)
        for name, (_, capsule) in views.items():
            if name == "active_map":
                (ctypes.c_int64 * len(words)).from_address(data_of(capsule))[:] = words
            elif name == "active_count":
                ctypes.c_uint32.from_address(data_of(capsule)).value = len(words)
            elif name in values:
                samples(capsule, count)[:] = values[name]
        run = door.plan_new(loaded, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, count)
        door.bind(run, bound, planes)
        if then is not None:
            # the bind checks the words it sees: a word written after it is for the generated read
            (ctypes.c_int64 * len(words)).from_address(data_of(views["active_map"][1]))[:] = then
        door.launch(run)
        return list(samples(views["y"][1], count))

    inside = launched([7, 5, 3, 1])
    expected = [values["a"][i] + values["b"][i] if i in (7, 5, 3, 1) else 0.0 for i in range(count)]
    assert inside == expected, (inside, expected)
    done.append("end to end: a caller's map in range loads and runs as the unchecked build did")
    try:
        launched([7, 5, 3, 1], then=[7, 5, 99, 1])
    except o.Fault as why:
        reason = str(why)
        assert unit["meta"]["name"] in reason, reason
        assert "index map entry 99 names no sample of the plan's" in reason, reason
        done.append("end to end: a word outside the samples answers FAULT: " + reason)
    else:
        raise AssertionError("a map word outside the samples was run")
    door.ctx_free()


def run_over_caller_map_on_card(o, c, cuda, answered, make_nodes, folder, done):
    """Build y = a + b for the card over a set of samples the caller lists, in 32- and 64-bit map
    words, and launch it on device 0 with every word in range, then with one word outside the
    samples written after the bind.

    The oracle is NumPy: a listed sample holds a + b, any other stays zero. A word outside the
    samples answers FAULT naming the map's slot and the word; its sample is skipped and the other
    listed samples are written.
    """
    count = 8
    root = tempfile.mkdtemp(prefix="aerie_map_card_")
    values = {"a": 0.5 * np.arange(count), "b": 3.0 * np.arange(count) - 1.25}
    door = o.Door(cuda, device=0)

    def on_card(array, code):
        plane = door.plane_new(
            list(array.shape), code, array.dtype.itemsize * 8, kind=o.EG_MEM_DEVICE
        )
        host = door.plane_wrap(array)
        door.copy(host, plane)
        door.plane_free(host)
        return plane

    for bits, word in ((32, np.int32), (64, np.int64)):
        cx, nodes, sinks = make_nodes()
        request = {
            **REQUEST,
            "target": "cuda",
            "machine": answered,
            "exports_block": False,
            "kind": {
                "guard": "Default",
                "active_set": False,
                "samples": {"bits": bits, "prefix": False},
                "sink": "Plain",
            },
        }
        request["body"] = {"Plain": {**REQUEST["body"]["Plain"], "sinks": sinks}}
        answer = json.loads(cx.backend_lower(cuda, cx.dump(nodes), "", json.dumps(request)))
        (unit,) = answer["units"]
        names = [slot["name"] for slot in unit["meta"]["body"]["slots"]]
        assert names.count("active_fault") == 1, names
        roster = c.backend_roster(json.dumps([folder]))
        plan = json.loads(c.backend_plan(roster, json.dumps(["cuda"])))
        merged = json.loads(c.backend_merge(cuda, json.dumps({"plan": plan, "answers": [answer]})))
        builds = [
            json.loads(c.backend_build(cuda, json.dumps(b["ask"]), root)) for b in merged["builds"]
        ]
        linked = json.loads(
            c.backend_link(cuda, json.dumps(builds), json.dumps([merged]), "libmap_card.so", root)
        )
        loaded = door.unit_load(
            linked["library"], unit["meta"]["name"], bytes.fromhex(unit["meta"]["digest"])
        )
        # the caller binds every slot but the fault cells, which the door makes
        bound = [at for at, name in enumerate(names) if name != "active_fault"]

        def launched(words, then=None):
            planes, views = [], {}
            for at in bound:
                name = names[at]
                if name == "active_map":
                    plane = on_card(np.array(words, dtype=word), 0)
                elif name == "active_count":
                    plane = on_card(np.array([len(words)], dtype=np.uint32), 1)
                elif name in values:
                    plane = on_card(values[name].copy(), 2)
                else:
                    plane = on_card(np.zeros(count), 2)
                views[name] = plane
                planes.append(plane)
            run = door.plan_new(loaded, o.EG_STRUCTURE_DEVICE, o.EG_REDUCE_COMPENSATED, count)
            door.bind(run, bound, planes)
            if then is not None:
                # the bind checks the words it sees; a word written after it meets the kernel read
                host = door.plane_wrap(np.array(then, dtype=word))
                door.copy(host, views["active_map"])
                door.plane_free(host)
            try:
                door.launch(run)
                fault = None
            except o.Fault as why:
                fault = str(why)
            y = np.zeros(count)
            host = door.plane_wrap(y)
            door.copy(views["y"], host)
            door.plane_free(host)
            return y, fault

        def expected(words):
            listed = [w for w in words if 0 <= w < count]
            return np.where(np.isin(np.arange(count), listed), values["a"] + values["b"], 0.0)

        inside, fault = launched([7, 5, 3, 1])
        assert fault is None and np.array_equal(inside, expected([7, 5, 3, 1])), (inside, fault)
        done.append(f"end to end: a caller's {bits}-bit map in range runs on the card")
        map_slot = names.index("active_map")
        for stray in (99, -2):
            words = [7, 5, stray, 1]
            y, fault = launched([7, 5, 3, 1], then=words)
            assert fault is not None, f"a {bits}-bit map word {stray} was run on the card"
            assert unit["meta"]["name"] in fault, fault
            assert f"slot {map_slot} ('active_map')" in fault, fault
            assert f"index map entry {stray} names no sample of the plan's {count}" in fault, fault
            assert np.array_equal(y, expected(words)), (y, expected(words))
        done.append(
            f"end to end: a {bits}-bit map word outside the samples on the card answers FAULT "
            "naming the map's slot and the word; its sample is skipped, the others are written"
        )
    door.ctx_free()


def same_build_asked_otherwise(c, lib, ask, unset, profile):
    """Check that the stated or environment default is the unset ask, and another level is not."""

    def machine_of(level, options):
        stated_ask = {**ask, "opt_level": level, "options": options}
        return json.loads(c.backend_machine(lib, json.dumps(stated_ask)))

    stated = machine_of("O3", {"profile": profile})
    assert (stated["key"], stated["stated"]["asked"]) == (unset["key"], unset["stated"]["asked"])
    os.environ["HAWK_OPT_LEVEL"] = "O3"
    try:
        from_env = machine_of("", {})
        os.environ["HAWK_OPT_LEVEL"] = "O1"
        lower = machine_of("", {})
    finally:
        del os.environ["HAWK_OPT_LEVEL"]
    assert from_env["key"] == unset["key"]
    assert from_env["stated"]["asked"] == unset["stated"]["asked"]
    assert lower["key"] != unset["key"] and lower["stated"]["asked"]["opt_level"] == "O1"


def raise_through_the_binding(o, c, lib, root, done, raises):
    """Raise a C++ kernel of the aether checkout's example project with the library's own compiler.

    The oracle is the digest recorded for the same kernel beside the project; a request that names a
    compiler is refused by name, with its code.
    """
    aether = os.environ.get("AERIE_AETHER_SRC")
    assert aether, "AERIE_AETHER_SRC names the aether checkout whose example project this raises"
    tests = os.path.join(aether, "tests", "raise")
    project = os.path.join(tests, "project")
    asked = {
        "entry": os.path.join(project, "physics", "kernels.cpp"),
        "kernels": ["physics::band"],
        "roots": [os.path.join(project, "physics"), os.path.join(project, "numerics")],
        "include": [
            os.path.join(project, "physics", "include"),
            os.path.join(project, "numerics", "include"),
        ],
        "out": os.path.join(root, "raise"),
    }
    [kernel] = json.loads(c.backend_raise(lib, json.dumps(asked)))["kernels"]
    assert kernel["name"] == "physics::band" and kernel["planes"], kernel
    reader = o.Ctx()
    walk = reader.canonical(reader.load(kernel["ir"]), "(IndexWidth(bits=32),)", None, "()")
    with open(os.path.join(tests, "expected", "digests.txt")) as recorded:
        expected = next(line.split()[2] for line in recorded if line.split()[1] == "band")
    assert reader.digest(walk) == expected, (reader.digest(walk), expected)
    done.append("end to end: raise gives the recorded digest of a C++ kernel")
    named = json.dumps({**asked, "cxx": "/usr/bin/c++"})
    e = raises(o.NotWritten, lambda: c.backend_raise(lib, named), "raise: a named compiler")
    assert '"cxx" is not one of' in str(e) and getattr(e, "code", None) == "bad_request", (
        e,
        e.code,
    )
    done.append("end to end: raise refuses a request that names a compiler, by name")


# the fixture corpus of the lowering: one call per line, its dump and its request
CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay", "tests", "data")
CORPUS = os.path.join(CORPUS, "typed_calls.jsonl")


def published_corpus_kernel(c, lib, folder_of_lib, machine, work, root, name):
    """Lower the host call `name` of the fixture corpus from the machine, merge it on the plan of
    the host, run every build the merge asks for with the ask as the merge made it, link, publish
    into a folder under work and answer the record published.json holds.

    Nothing between the entries is written here: each answer is handed on as given.
    """
    with open(CORPUS) as lines:
        call = next(row for row in map(json.loads, lines) if row["name"] == name)
    request = {**call["request"], "target": "host", "machine": machine}
    answer = c.backend_lower(lib, call["dump"], call["dialects"], json.dumps(request))
    roster = c.backend_roster(json.dumps([folder_of_lib]))
    plan = c.backend_plan(roster, json.dumps(["host"]))
    asked = {"plan": json.loads(plan), "answers": [json.loads(answer)]}
    merged = json.loads(c.backend_merge(lib, json.dumps(asked)))
    assert merged["builds"], f"{name}: the merge asks for no build"
    builds = [
        json.loads(c.backend_build(lib, json.dumps(b["ask"]), root)) for b in merged["builds"]
    ]
    ext = "dylib" if sys.platform == "darwin" else "so"
    library = f"lib{name}.{ext}"
    linked = json.loads(
        c.backend_link(lib, json.dumps(builds), json.dumps([merged]), library, root)
    )
    key_inputs = {
        "steps": [{"identity": c.backend_identity(lib), "machine_key": machine["key"]}],
        "requests": [json.dumps(request)],
        "dumps": [call["dump"]],
    }
    key = json.loads(c.backend_build_key(json.dumps(key_inputs)))["key"]
    inputs = {
        "where": "folder",
        "key": key,
        "name": name,
        "answer": merged,
        "builds": builds,
        "link": linked,
    }
    folder = os.path.join(work, "published", name)
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    c.backend_publish(lib, json.dumps(inputs), folder)
    return json.loads(c.backend_published(folder, json.dumps({"key": key})))


# the members the published description of the corpus kernel states: those of every unit, those
# its request's planes and broadcast pattern give, the costs the merge states and the record's own
PUBLISHED_MEMBERS = {
    "kernel", "precision", "exec_access", "digest", "params", "mutables", "arg_widths",
    "arg_shapes", "arg_dtypes", "slot_shapes", "wide_inputs", "plane_outputs", "zeroed_outputs",
    "dispatch", "planes_written", "buffers", "arg_spec", "arg_mirrors", "terminated_readonly",
    "launch", "slots", "broadcast", "unused_planes", "dispatch_costs",
    "address_bytes", "reads_first", "planes", "loads", "targets",
}  # fmt: skip


def check_published_corpus_kernel(c, lib, folder_of_lib, machine, work, root, done):
    """A corpus kernel goes from lower to published through the asks the merge makes, and the
    description it publishes states every member a binder reads of it and the machine the build
    ran on.
    """
    name = "square_over_c_host"
    record = published_corpus_kernel(c, lib, folder_of_lib, machine, work, root, name)
    assert record["units"], record
    for unit in record["units"]:
        description = unit["description"]
        absent = PUBLISHED_MEMBERS - set(description)
        assert not absent, (unit["name"], sorted(absent))
        built = description["targets"]["host"]
        assert built["stated"] == machine["stated"], (unit["name"], built.get("stated"))
        assert built["format"], (unit["name"], built)
        assert isinstance(built["seconds"], float) and built["seconds"] > 0, (unit["name"], built)
        assert isinstance(built["complaint"], str), (unit["name"], built)
        assert "argv" not in built and "report" not in built, (unit["name"], built)
    done.append(f"end to end: {name} of the corpus is published through the merge's own asks")


def run(done, not_run, o, raises, folders, make_nodes):
    """Check the cpu folder end to end and the cuda folder's refusals; folders maps name to path.

    A cuda folder that is absent where the platform has no cuda wheel (``NO_WHEEL``) makes the
    cuda rows ones that do not apply: they are listed in ``not_run`` by name. Any other missing
    folder fails.
    """
    work = tempfile.mkdtemp(prefix="aerie_e2e_")
    root = os.path.join(work, "store")
    c = o.Ctx()
    manifest, path = library_of(folders["cpu"])
    assert "door" not in manifest and "runtime" not in manifest
    assert manifest["targets"][0]["request"] == "host"
    assert "cut" not in manifest["targets"][0]
    done.append("end to end: the cpu manifest states its target and neither a door nor a runtime")
    lib = c.backend_open(os.path.dirname(path))
    ask = {"target": "host", "options": {}, "opt_level": "", "root": root}
    machine = json.loads(c.backend_machine(lib, json.dumps(ask)))
    assert machine["tools_absent"] is None, machine["tools_absent"]
    assert machine["runs_here"] is True and machine["why"] == "", machine
    done.append("end to end: the cpu machine runs here")
    asked = machine["stated"]["asked"]
    assert asked["opt_level"] == "O3", asked
    profile = asked["options"]["profile"]
    assert set(asked["options"]) == {"profile"}, asked
    done.append("end to end: an unset ask is stated with the default level and profile")
    for named, expected in (("native", True), ("native-vector-math", False)):
        ask_named = {**ask, "options": {"profile": named}}
        stated_named = json.loads(c.backend_machine(lib, json.dumps(ask_named)))["stated"]
        assert stated_named["exact"] is expected, (named, stated_named)
    done.append("end to end: the machine states whether the resolved profile is exact")
    same_build_asked_otherwise(c, lib, ask, machine, profile)
    done.append("end to end: the default stated or set in the environment is one key and record")
    compiler = machine["stated"]["tools"]["compiler"]
    done.append("end to end: machine states the host compiler " + compiler["path"])
    # the kernel: y = a + b
    c3, dump_nodes, sinks = make_nodes()
    # a set carries the self-check exports block once, in its own text: the unit is asked without it
    request = {**REQUEST, "machine": machine, "exports_block": False}
    request["body"]["Plain"]["sinks"] = sinks
    answer = json.loads(c3.backend_lower(lib, c3.dump(dump_nodes), "", json.dumps(request)))
    units = answer["units"]
    assert units, "the kernel lowered to no unit"
    done.append(f"end to end: lower answers {len(units)} unit(s) for the host from the machine")
    parts, metas, keys = [], [], set()
    for unit in units:
        host = next(t for t in unit["texts"] if t["key"] == "host")
        name = unit["meta"]["name"]
        asked = json.dumps(
            {"name": name, "key": "host", "text": host["text"], "machine": json.dumps(machine)}
        )
        built = json.loads(c.backend_build(lib, asked, root))
        assert os.path.isfile(built["files"][built["artifact"]]), built
        assert os.path.isfile(built["files"][built["source"]]), built
        # two units of one text and one name share a key: the later one is served from the store
        assert built["hit"] is (built["key"] in keys), (name, len(units), len(keys))
        keys.add(built["key"])
        again = json.loads(c.backend_build(lib, asked, root))
        assert again["hit"] is True and again["key"] == built["key"], "a second build ran a tool"
        assert again["figures"] == built["figures"] and built["figures"]["stack_bytes"] >= 0, built
        parts.append(built)
        metas.append(unit["meta"])
    done.append("end to end: build compiled each unit once and answered a hit the second time")
    roster = c.backend_roster(json.dumps([os.path.dirname(path)]))
    plan = json.loads(c.backend_plan(roster, json.dumps(["host"])))
    merged = json.loads(c.backend_merge(lib, json.dumps({"plan": plan, "answers": [answer]})))
    assert [u["meta"]["name"] for u in merged["units"]] == [m["name"] for m in metas], merged
    done.append("end to end: merge answers the one answer of the lowering")
    ext = "dylib" if sys.platform == "darwin" else "so"
    linked = json.loads(
        c.backend_link(lib, json.dumps(parts), json.dumps([merged]), f"libe2e.{ext}", root)
    )
    library = linked["library"]
    ctypes.CDLL(library)
    names = exported(library)
    entries = {u["meta"]["targets"][0]["entry"] for u in units}
    assert entries <= names, f"entries {sorted(entries - names)} are not exported"
    done.append(
        f"end to end: link made {os.path.basename(library)}; it loads and exports "
        f"{len(entries)} entry(ies) (nm: calling one needs the runtime)"
    )
    run_through_runtime(o, lib, library, units[0])
    run_over_caller_map(o, c, lib, machine, make_nodes, os.path.dirname(path), done)
    run_scratch_kernel(o, c, lib, machine, os.path.dirname(path), done)
    run_large_stack_on_a_small_thread(o, c, lib, os.path.dirname(path), done)
    done.append("end to end: the linked unit runs through the cpu library's runtime: y = a + b")
    check_published_corpus_kernel(c, lib, os.path.dirname(path), machine, work, root, done)
    stats = json.loads(c.backend_state(lib, root))
    assert stats["tool_runs"] >= len(units) + 2 and stats["hits"] >= len(units), stats
    done.append("end to end: state counts the tool runs and the hits")
    with open(os.path.join(root, "store.json")) as marker:
        marked = json.load(marker)
    assert marked == {"format": "aerie-store", "version": 1}, marked
    assert os.path.isdir(os.path.join(root, "units")), sorted(os.listdir(root))
    assert not [n for n in os.listdir(root) if len(n) == 2], sorted(os.listdir(root))
    removed = json.loads(c.backend_store("reset", root))["removed"]
    assert "units" in removed and os.listdir(root) == ["store.json"], (removed, os.listdir(root))
    done.append(
        "end to end: a build marks a clean root, slots sit under units, reset leaves the marker"
    )
    raise_through_the_binding(o, c, lib, root, done, raises)
    e = raises(
        o.BadRequest,
        lambda: c.backend_merge(lib, json.dumps({"plan": plan, "answers": []})),
        "merge: no answers",
    )
    assert "a merge of no answers" in str(e), str(e)
    done.append("end to end: merge refuses an empty list of answers by name")
    # a refusal of the tool side reaches the caller as NotWritten, whatever its kind
    unknown = json.dumps({**ask, "opt_level": "O9"})
    e = raises(o.NotWritten, lambda: c.backend_machine(lib, unknown), "machine: unknown level")
    assert "unknown opt level" in str(e) and "the build's opt_level" in str(e), str(e)
    assert "O3" in str(e), str(e)
    os.environ["HAWK_OPT_LEVEL"] = "O9"
    try:
        e = raises(
            o.NotWritten,
            lambda: c.backend_machine(lib, json.dumps(ask)),
            "machine: unknown level from the variable",
        )
    finally:
        del os.environ["HAWK_OPT_LEVEL"]
    assert "unknown opt level" in str(e) and "$HAWK_OPT_LEVEL" in str(e), str(e)
    assert "O3" in str(e), str(e)
    done.append("end to end: machine refuses an unknown level by name, from either source")
    neither = {k: v for k, v in request.items() if k != "machine"}
    e = raises(
        o.BadRequest,
        lambda: c3.backend_lower(lib, c3.dump(dump_nodes), "", json.dumps(neither)),
        "lower: no machine",
    )
    assert "states no `machine`" in str(e), str(e)
    done.append("end to end: lower refuses a request without a machine by name")
    # the exporter class of run_through_runtime holds its door in a cycle (a class refers to
    # itself); a door alive keeps its backend from closing, so the cycle is collected first
    gc.collect()
    c.backend_close(lib)
    # the cuda folder: with no device tool, machine says why and build refuses by name;
    # with one, machine states the tool that was found
    if not os.path.isdir(folders["cuda"]):
        assert "cuda" in NO_WHEEL.get(sys.platform, ()), (
            f"{folders['cuda']} is missing, and {sys.platform} has a cuda wheel"
        )
        not_run.append(
            "end to end: the cuda rows (machine, build, lower) do not apply: no cuda wheel for "
            + sys.platform
        )
        return
    _, cuda_path = library_of(folders["cuda"])
    cuda = c.backend_open(os.path.dirname(cuda_path))
    answered = json.loads(
        c.backend_machine(cuda, json.dumps({"target": "cuda", "options": {}, "opt_level": ""}))
    )
    assert isinstance(answered["runs_here"], bool), answered
    if answered["runs_here"]:
        assert answered["why"] == "", answered
    else:
        reason = answered["why"]
        assert "driver" in reason or "without the device runtime" in reason, answered
    if sys.platform == "darwin":
        assert answered["runs_here"] is False, "no CUDA driver exists on macOS"
    done.append("end to end: the cuda machine answers runs_here by its driver, and why when false")
    # the library runs here only if it carries the device runtime, and it says so when it does not
    try:
        o.Door(cuda)
        carries_runtime = True
    except o.NotWritten:
        carries_runtime = False
    assert ("without the device runtime" in answered["why"]) == (not carries_runtime), answered
    assert carries_runtime or not answered["runs_here"], answered
    done.append(
        "end to end: the cuda machine says 'without the device runtime' when no door is exported"
    )
    tooled = answered["tools_absent"] is None
    if tooled:
        stated = answered["stated"]
        assert "compiler" in stated["tools"] or "runtime" in stated, stated
        done.append("end to end: cuda machine states the device tool it found")
        # with a device tool, a device unit is built: its image and the recipe the host link takes
        unit_request = {
            "name": "k",
            "text": "__global__ void k() {}",
            "machine": json.dumps(answered),
        }
        built = json.loads(c.backend_build(cuda, json.dumps(unit_request), root))
        assert built["artifact"] in ("k.ptx", "k.cubin"), built["artifact"]
        assert built["link_recipe"]["unit"] == "k", built["link_recipe"]
        done.append("end to end: cuda build writes " + built["artifact"] + " with its link recipe")
        if answered["runs_here"]:
            run_over_caller_map_on_card(o, c, cuda, answered, make_nodes, folders["cuda"], done)
        else:
            not_run.append("end to end: a caller's map on the card: " + answered["why"])
    else:
        assert "HAWK_NVCC" in answered["tools_absent"], answered
        refused_unit = {"name": "k", "text": "int x;", "machine": json.dumps(answered)}
        e = raises(
            o.NotWritten,
            lambda: c.backend_build(cuda, json.dumps(refused_unit), root),
            "cuda build: no compiler on this machine",
        )
        assert getattr(e, "code", None) == "tool_absent", (e, getattr(e, "code", None))
        # a device unit's text needs no tool: without a device compiler it takes the card's release
    device = {
        **REQUEST,
        "target": "cuda",
        "machine": answered,
    }
    if not tooled:
        # a tooled machine takes the format its answer states: a newer compiler refuses "Ptx"
        device["image_format"] = "Ptx"
    device["body"] = {"Plain": {**REQUEST["body"]["Plain"], "sinks": sinks}}
    written = json.loads(c3.backend_lower(cuda, c3.dump(dump_nodes), "", json.dumps(device)))
    unit = written["units"][0]
    assert [t["key"] for t in unit["texts"]] == ["cuda"], unit["texts"]
    if not tooled:
        facts = {f["name"]: f["value"] for f in unit["meta"]["targets"][0]["facts"]}
        assert facts["compiler"] == "nvcc 12.6", facts
    done.append("end to end: cuda lower writes the device text")
    # a build of both libraries: the cpu library lowers its own text from a request that names
    # no other library
    cpu = c.backend_open(os.path.dirname(path))
    beside = {
        **REQUEST,
        "machine": machine,
        "exports_block": False,
        "body": {"Plain": {**REQUEST["body"]["Plain"], "sinks": sinks}},
    }
    lowered = json.loads(c3.backend_lower(cpu, c3.dump(dump_nodes), "", json.dumps(beside)))
    assert [t["key"] for t in lowered["units"][0]["texts"]] == ["host"], lowered["units"][0]
    for member, value in (("companions", ["cuda"]), ("writers", {"cuda": c.backend_writer(cuda)})):
        stated = json.dumps({**beside, member: value})
        e = raises(
            o.BadRequest,
            lambda stated=stated: c3.backend_lower(cpu, c3.dump(dump_nodes), "", stated),
            f"cpu lower: a request that states {member}",
        )
        assert f"request key {member}" in str(e), str(e)
    c.backend_close(cpu)
    done.append("end to end: a cpu request lowers its own text and refuses other libraries")
    c.backend_close(cuda)
