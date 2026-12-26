"""Checks of the binding's lock order, run from test_binding.py on the opened cpu library.

Threads share one context. Some wrap NumPy arrays as planes, export the planes to NumPy, drop the
exports and free the planes; others run a host node, whose Python callable the door calls while it
holds its call lock. A plane's last reference runs the producer's deleter, and NumPy's takes the
interpreter lock; an export's release waits for the door's call lock, and so does the end of a
callable that waits for the interpreter lock. The locks are taken in opposite orders unless the door
runs deleters outside its lock and the binding drops an export without the interpreter lock. NumPy
is the oracle of the values read through each export and through each callable's view.
"""

import faulthandler
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import weakref

import numpy as np

import _aerie as o
from test_door import FIXTURE, Captured, Export, digest

THREADS = 6
NODE_THREADS = 2
ROUNDS = 3000
# a deadlock fails the run with every thread's stack instead of hanging it
HANG_SECONDS = 120
# the rounds of the replay against the collector: each makes a cycle, replays it and collects it
REPLAY_ROUNDS = 400


def churn(door, start, seed, failures):
    """Wrap, export, read, drop and free planes, the export or the plane going first by turns."""
    start.wait()
    try:
        for round_ in range(ROUNDS):
            array = np.full(8, float(seed * ROUNDS + round_))
            plane = door.plane_wrap(array)
            view = np.from_dlpack(Export(door.plane_dlpack(plane, (1, 0))))
            assert np.array_equal(view, array), (seed, round_)
            if round_ % 2:
                door.plane_free(plane)  # the export keeps the plane: its release is the last one
                del view
            else:
                del view  # the caller's reference is the last one: its free runs the deleter
                door.plane_free(plane)
    except BaseException as failure:  # a worker's failure is reported by the caller
        failures.append(failure)


def call_node(door, node, start, failures):
    """Run the host node over a plane of its own, ROUNDS times."""
    start.wait()
    try:
        array = np.arange(8.0)
        plane = door.plane_wrap(array)
        for _ in range(ROUNDS):
            door.host_call(node, [plane], [o.EG_ACCESS_READ])
        door.plane_free(plane)
    except BaseException as failure:  # a worker's failure is reported by the caller
        failures.append(failure)


def run(done, backends, lib_path):
    """Run every row on a context of the cpu library at `lib_path`."""
    door = o.Door(backends["cpu"])
    start = threading.Barrier(THREADS + NODE_THREADS)
    failures = []
    reads = []

    def read(views):
        """The host node's callable: read the plane through NumPy."""
        reads.append(float(np.from_dlpack(views[0]).sum()))

    node = door.host_node("read", read)
    workers = [
        threading.Thread(target=churn, args=(door, start, seed, failures))
        for seed in range(THREADS)
    ] + [
        threading.Thread(target=call_node, args=(door, node, start, failures))
        for _ in range(NODE_THREADS)
    ]
    faulthandler.dump_traceback_later(HANG_SECONDS, exit=True)
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    faulthandler.cancel_dump_traceback_later()
    assert not failures, failures
    assert reads == [28.0] * (NODE_THREADS * ROUNDS), len(reads)
    door.host_node_free(node)
    door.ctx_free()
    done.append(
        f"plane_wrap, plane_dlpack, plane_free, host_call: {THREADS} threads wrap, export, drop and"
        f" free {THREADS * ROUNDS} planes while {NODE_THREADS} run a host node {ROUNDS} times,"
        " on one context, without a deadlock"
    )
    runner_keeps_the_callables_of_its_graph(done, backends["cpu"])
    recording_keeps_the_callables_of_a_dropped_node(done, backends["cpu"])
    runner_reads_its_steps_once(done, backends["cpu"])
    abandoned_recording_is_collected(done, backends["cpu"])
    replay_in_child(lib_path)
    done.append(
        f"host_call: {REPLAY_ROUNDS} runners replay a host node while the collector frees its cycle"
        ":"
        " none crashes, and a callable the collector released is refused by name"
    )
    door = o.Door(backends["cpu"])
    child_graph_released_on_another_thread(door, lambda owner: record_refused_child(door, owner))
    door.ctx_free()
    done.append(
        "record_child_graph: the owner a refused call kept, recorded on one thread into a graph"
        " freed and dropped on another, is released once, on the thread that dropped the graph"
    )
    recording_belongs_to_the_thread_that_began_it(done, backends["cpu"])
    owners_released_at_shutdown(lib_path)
    done.append(
        "record_child_graph: owners kept by an open recording and by a graph are released once"
        " at the interpreter's end"
    )


def name_refused_child(door, cell, owner):
    """Name a child graph over `cell` to the open recording of the host context `door`, which
    refuses it, as a host context refuses every one; the recording keeps `owner` all the same.
    """
    try:
        door.record_child_graph("step", 0x1000, [cell], [o.EG_ACCESS_READ], owner)
    except o.NotWritten as refusal:
        assert "a host context records no driver graph" in str(refusal), str(refusal)
    else:
        raise AssertionError("a host context recorded a child graph")


def record_refused_child(door, owner):
    """A graph of the host context `door` that keeps `owner`: a refused child graph, then a copy."""
    cell, copied = door.plane_wrap(np.ones(1)), door.plane_wrap(np.zeros(1))
    door.record_begin()
    name_refused_child(door, cell, owner)
    door.copy(cell, copied)
    return door.record_end()


def recording_belongs_to_the_thread_that_began_it(done, backend):
    """With a recording open on one thread, another thread's record_child_graph, host_call,
    record_end and record_abort are refused by name, and its record_begin as the door refuses a
    second recording, all before the door is asked (its stored reason stays); the recording stays
    open with what it keeps, keeps nothing of theirs, and its own thread ends it.
    """
    door = o.Door(backend)
    target = np.zeros(1)
    cell, copied = door.plane_wrap(np.ones(1)), door.plane_wrap(target)
    node = door.host_node("other thread", lambda views: None)
    owner, kept = Captured(), Captured()
    held = sys.getrefcount(owner)
    calls = {
        "record_child_graph": lambda: door.record_child_graph(
            "step", 0x1000, [cell], [o.EG_ACCESS_READ], owner
        ),
        "host_call": lambda: door.host_call(node, [cell], [o.EG_ACCESS_READ]),
        "record_end": door.record_end,
        "record_abort": door.record_abort,
        "record_begin": door.record_begin,
    }
    door.record_begin()
    name_refused_child(door, cell, kept)
    kept_count = sys.getrefcount(kept)
    before = door.error()
    seen = {}

    def other_thread():
        for name, call in calls.items():
            try:
                call()
            except (RuntimeError, o.BadRequest) as refusal:
                seen[name] = f"{type(refusal).__name__}: {refusal}"
        seen["recording"] = door.recording

    worker = threading.Thread(target=other_thread)
    worker.start()
    worker.join()
    sentence = "a recording is ended, aborted and added to by the thread that began it"
    want = {name: f"RuntimeError: {name}: {sentence}" for name in calls if name != "record_begin"}
    want |= {"record_begin": "BadRequest: eg_record_begin: already recording", "recording": True}
    assert seen == want, seen
    assert door.error() == before and door.recording, door.error()
    assert sys.getrefcount(owner) == held, "another thread's refused call kept its owner"
    assert sys.getrefcount(kept) == kept_count, "another thread's call dropped the recording's keep"
    door.copy(cell, copied)
    door.graph_launch(door.record_end())
    assert target[0] == 1.0, "the recording its own thread ended did not replay its copy"
    door.host_node_free(node)
    door.ctx_free()
    done.append(
        "a recording is one thread's: another thread's record_child_graph, host_call, record_end"
        " and record_abort are refused by name, its record_begin as a second recording, before"
        " the door is asked; the recording and its keeps are left to its own thread"
    )


def child_graph_released_on_another_thread(door, record):
    """`record(owner)` runs on one thread and answers a graph of `door` that keeps `owner`; another
    thread frees the graph and drops the last reference to it. The owner must live until then and
    be released exactly once, on the thread that dropped the graph.
    """
    released, graphs, freer = [], [], []
    alive = []

    def record_here():
        owner = Captured()
        alive.append(weakref.ref(owner, lambda _: released.append(threading.get_ident())))
        graphs.append(record(owner))

    def free_here():
        graph = graphs.pop()
        door.graph_free(graph)
        freer.append(threading.get_ident())
        del graph

    for work in (record_here, free_here):
        worker = threading.Thread(target=work)
        worker.start()
        worker.join()
        if work is record_here:
            gc.collect()
            assert len(alive) == 1 and alive[0]() is not None, "the owner died with its recorder"
    assert freer and released == freer, (released, freer)


class Noted:
    """An owner that writes its word to the standard output when it is freed, also while the
    interpreter ends (the write is bound when the class is made).
    """

    def __init__(self, word):
        """Hold the word."""
        self.word = word

    def __del__(self, write=os.write):
        """Write the word, one line."""
        write(1, self.word.encode() + b"\n")


def leave_owners_to_shutdown(backend):
    """Answer what must stay alive to the interpreter's end: a graph that keeps an owner, and a
    second context whose open recording keeps another.
    """
    door = o.Door(backend)
    graph = record_refused_child(door, Noted("graph"))
    open_door = o.Door(backend)
    open_door.record_begin()
    name_refused_child(open_door, open_door.plane_wrap(np.ones(1)), Noted("recording"))
    return graph, open_door


def owners_released_at_shutdown(lib_path):
    """A child interpreter ends while a graph and an open recording keep owners: each is released
    once, and the end is clean.
    """
    run = subprocess.run(
        [sys.executable, __file__, lib_path, "shutdown"],
        capture_output=True,
        text=True,
        check=False,
    )
    sys.stderr.write(run.stderr)
    assert run.returncode == 0, f"the child ended with {run.returncode}: {run.stderr}"
    assert sorted(run.stdout.split()) == ["graph", "recording"], run.stdout


def runner_keeps_the_callables_of_its_graph(done, backend):
    """The door runs a host node through a runner while every Python reference to its graph and
    callable is a cycle: the collector must leave it, and free it once the runner is gone.
    """
    door = o.Door(backend)
    unit = door.unit_load(FIXTURE, "count1", digest(0xD1))
    cell = door.plane_wrap(np.zeros(1))
    steps = []
    owner = Owner()
    node = door.host_node("kept", Step(owner, steps))
    door.record_begin()
    door.host_call(node, [cell], [o.EG_ACCESS_READ])
    owner.graph = door.record_end()
    door.host_node_free(node)
    index = np.arange(200)
    arrays = [np.zeros(200), (2 + index % 9).astype(float), np.zeros(200, dtype=np.bool_)]
    plan = door.plan_new(unit, o.EG_STRUCTURE_HOST_SERIAL, 0, 200)
    door.bind(plan, [0, 1, 2], [door.plane_wrap(a) for a in arrays])
    runner = door.runner_new([plan], 1000, steps=[(owner.graph, 0)])
    gone = weakref.ref(owner)
    del owner, node
    gc.collect()
    assert gone() is not None, "the collector freed the cycle while a runner can still run it"
    door.run(runner)
    assert steps, "the runner ran no host node: the callable was released under it"
    door.runner_free(runner)
    del runner
    gc.collect()
    assert gone() is None, "the cycle is not collected once no runner can run it"
    door.ctx_free()
    done.append(
        "runner_new: a runner keeps the callables of its step graphs, so a collection leaves a"
        " cycle the door can still run and frees it once the runner is gone"
    )


def recording_keeps_the_callables_of_a_dropped_node(done, backend):
    """A node handle dropped inside an open recording leaves its callables to the recording, and
    then to the graph, which runs them (a caller that records through a local handle).
    """
    door = o.Door(backend)
    cell = door.plane_wrap(np.zeros(1))
    steps = []

    def record():
        node = door.host_node("local", Step(None, steps))
        door.host_call(node, [cell], [o.EG_ACCESS_READ])

    door.record_begin()
    record()
    gc.collect()
    graph = door.record_end()
    door.graph_launch(graph)
    assert steps == [1], "the graph did not run the callable of a node dropped while recording"
    door.graph_free(graph)
    door.record_begin()
    record()
    door.record_abort()
    door.ctx_free()
    done.append(
        "host_call, record_end: a node handle dropped inside a recording leaves its callables to"
        " the graph, which runs them"
    )


def abandoned_recording_is_collected(done, backend):
    """A door abandoned in an open recording whose node callable reaches the door is freed."""

    class Step:
        """A callable that holds its door."""

        def __init__(self, door):
            """Hold the door."""
            self.door = door

        def __call__(self, views):
            """Nothing."""

    def abandon():
        door = o.Door(backend)
        step = Step(door)
        cell = door.plane_wrap(np.zeros(1))
        node = door.host_node("abandoned", step.__call__)
        door.record_begin()
        door.host_call(node, [cell], [o.EG_ACCESS_READ])
        return weakref.ref(step)

    alive = abandon()
    gc.collect()
    assert alive() is None, "a door abandoned mid-recording, with its callable, was never freed"
    done.append(
        "record_begin, host_call: a door abandoned with its callable in a recording is freed"
    )


class Reread:
    """A sequence of steps that answers a pair the first time and something else after."""

    def __init__(self, pair):
        """Hold the pair and the reads so far."""
        self.pair = pair
        self.reads = 0

    def __len__(self):
        """One step."""
        return 1

    def __getitem__(self, index):
        """The pair at the first read; no handle at any later one."""
        self.reads += 1
        return self.pair if self.reads == 1 else (7, 0)


def runner_reads_its_steps_once(done, backend):
    """runner_new reads its steps sequence once: a second read could answer another object."""
    door = o.Door(backend)
    unit = door.unit_load(FIXTURE, "count1", digest(0xD1))
    cell = door.plane_wrap(np.zeros(1))
    steps = []
    node = door.host_node("once", Step(None, steps))
    door.record_begin()
    door.host_call(node, [cell], [o.EG_ACCESS_READ])
    graph = door.record_end()
    door.host_node_free(node)
    index = np.arange(200)
    arrays = [np.zeros(200), (2 + index % 9).astype(float), np.zeros(200, dtype=np.bool_)]
    plan = door.plan_new(unit, o.EG_STRUCTURE_HOST_SERIAL, 0, 200)
    door.bind(plan, [0, 1, 2], [door.plane_wrap(a) for a in arrays])
    sequence = Reread((graph, 0))
    runner = door.runner_new([plan], 1000, steps=sequence)
    assert sequence.reads == 1, sequence.reads
    door.run(runner)
    assert steps, "the runner did not run the node of its step graph"
    done.append("runner_new: the steps sequence is read once, and the runner keeps what it read")
    door.runner_free(runner)
    door.graph_free(graph)
    door.ctx_free()


class Step:
    """A host node's callable that reaches the graph of its node through its owner."""

    def __init__(self, owner, steps=None):
        """Hold the owner, and the list a call is counted in, if any."""
        self.owner = owner
        self.steps = steps

    def __call__(self, views):
        """Count the call: the row is about when the trampoline reads the callable."""
        if self.steps is not None:
            self.steps.append(1)


class Owner:
    """The caller's object: its attributes keep the graph that keeps the callable."""


def replay_while_collected(backend, rounds):
    """Replay runners whose host-node callables a collection releases meanwhile; return the
    refusals the replays ended with.

    Each round records a graph of a host node whose callable reaches the graph's handle (a cycle),
    gives the graph to a runner as a step and drops every other reference. A thread runs the runner
    while this one collects: the trampoline must read the callable under the interpreter lock, or it
    calls a callable the collection freed (a crash, in the child). A replay that finds the callable
    released is refused by name, which is the only other answer.
    """
    door = o.Door(backend)
    unit = door.unit_load(FIXTURE, "count1", digest(0xD1))
    cell = door.plane_wrap(np.zeros(1))
    index = np.arange(200)
    refusals = []
    for _ in range(rounds):
        owner = Owner()
        node = door.host_node("replay", Step(owner))
        door.record_begin()
        door.host_call(node, [cell], [o.EG_ACCESS_READ])
        owner.graph = door.record_end()
        door.host_node_free(node)
        # fresh arrays: a run leaves the active set done, and the next would replay nothing
        arrays = [np.zeros(200), (2 + index % 9).astype(float), np.zeros(200, dtype=np.bool_)]
        plan = door.plan_new(unit, o.EG_STRUCTURE_HOST_SERIAL, 0, 200)
        door.bind(plan, [0, 1, 2], [door.plane_wrap(a) for a in arrays])
        runner = door.runner_new([plan], 1000, steps=[(owner.graph, 0)])
        del owner, node
        worker = threading.Thread(target=door_run, args=(door, runner, refusals))
        worker.start()
        while worker.is_alive():
            gc.collect()
        worker.join()
    door.ctx_free()
    return refusals


# a unit text the compiler needs seconds for: each assertion evaluates a loop of 200000 steps,
# under the 262144 iterations the strictest compiler of the gate allows one constant loop
SLOW_UNIT = (
    "constexpr long spin(long seed) {\n"
    "  long v = seed;\n"
    "  for (long i = 0; i < 200000; i++) v = v * 3 % 1000003 + i;\n"
    "  return v;\n"
    "}\n"
    + "".join(f"static_assert(spin({k}) > 0);\n" for k in range(1, 5))
    + 'extern "C" int u() { return 1; }\n'
)
# the longest the bystander may be stopped, as a share of the compile's own duration
MAX_STOP_SHARE = 0.25


def compile_leaves_other_threads_running(done, lib_path):
    """A compile through the backend leaves the other threads running and the backend open.

    A bystander thread ticks every millisecond, noting the clock, while another builds a slow unit.
    The oracle of the interpreter lock being free is the longest gap between two ticks that overlaps
    the build: a call that holds the lock stops the bystander for the whole compile, and the
    compile's duration, read from the clock around the call, says how long that would be.
    """
    c = o.Ctx()
    lib = c.backend_open(lib_path)
    root = tempfile.mkdtemp(prefix="aerie_unlocked_")
    ask = json.dumps({"target": "host", "options": {}, "opt_level": "O0", "root": root})
    machine = json.loads(c.backend_machine(lib, ask))
    assert machine["tools_absent"] is None, machine["tools_absent"]
    unit = json.dumps({"name": "slow", "text": SLOW_UNIT, "machine": json.dumps(machine)})
    ticks, window, outcome = [], [], []
    inside, stop = threading.Event(), threading.Event()

    def build():
        inside.set()
        window.append(time.monotonic())
        try:
            outcome.append(c.backend_build(lib, unit, root))
        except BaseException as failure:  # handed to the caller
            outcome.append(failure)
        window.append(time.monotonic())

    def tick():
        while not stop.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.001)

    bystander = threading.Thread(target=tick)
    builder = threading.Thread(target=build)
    bystander.start()
    builder.start()
    inside.wait()
    time.sleep(
        0.2
    )  # the builder is inside the compile when this ends (the bystander ticks meanwhile)
    refused = None
    try:
        c.backend_close(lib)
    except ValueError as why:
        refused = str(why)
    builder.join()
    stop.set()
    bystander.join()
    begin, end = window
    assert isinstance(outcome[0], str), outcome
    assert end - begin > 0.5, f"the compile took {end - begin:.3f} s: too short to say anything"
    stopped = max(
        (
            later - earlier
            for earlier, later in zip(ticks, ticks[1:])
            if earlier < end and later > begin
        ),
        default=end - begin,
    )
    assert stopped < MAX_STOP_SHARE * (end - begin), (
        f"another thread was stopped for {stopped:.2f} s of a {end - begin:.2f} s compile"
    )
    assert refused is not None and "in use" in refused, refused
    c.backend_close(lib)
    done.append("backend_build: a compile leaves the other threads running and the backend open")


# the units each builder compiles in the state-counter row, each a distinct text and name
COUNTED_UNITS = 3
# the builders and readers of that row
COUNTED_BUILDERS = 4
COUNTED_READERS = 2
# the asks each reader makes while the builders work
COUNTED_ASKS = 400


def state_counters_follow_their_builds(done, lib_path):
    """The store counters only grow while four threads build, and end at exactly what was built.

    Two readers ask the counters while four builders each build their own units twice. The four
    counters are separate atomic loads, so a single answer may mix moments, but no counter of a
    reader's next answer may be below the one before (a stale or crossed answer would lower one),
    and after the builders end the counters equal what they did: each unit one miss, then one hit.
    Exact values are claimed only at the end, when nothing else runs.
    """
    c = o.Ctx()
    lib = c.backend_open(lib_path)
    root = tempfile.mkdtemp(prefix="aerie_counters_")
    ask = json.dumps({"target": "host", "options": {}, "opt_level": "O0", "root": root})
    machine = json.loads(c.backend_machine(lib, ask))
    assert machine["tools_absent"] is None, machine["tools_absent"]
    before = json.loads(c.backend_state(lib, root))
    start = threading.Barrier(COUNTED_BUILDERS + COUNTED_READERS)
    seen, failures = [[] for _ in range(COUNTED_READERS)], []

    def read(own):
        start.wait()
        for _ in range(COUNTED_ASKS):
            seen[own].append(json.loads(c.backend_state(lib, root)))

    def build(own):
        start.wait()
        for number in range(COUNTED_UNITS):
            name = f"counted_{own}_{number}"
            text = f'extern "C" int {name}() {{ return {number}; }}\n'
            unit = json.dumps({"name": name, "text": text, "machine": json.dumps(machine)})
            for _ in range(2):
                c.backend_build(lib, unit, root)

    def guarded(work, own):
        try:
            work(own)
        except BaseException as failure:  # handed to the caller
            failures.append(failure)

    threads = [threading.Thread(target=guarded, args=(read, n)) for n in range(COUNTED_READERS)]
    threads += [threading.Thread(target=guarded, args=(build, n)) for n in range(COUNTED_BUILDERS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures
    for answers in seen:
        for earlier, later in zip(answers, answers[1:]):
            assert all(later[k] >= earlier[k] for k in earlier), (earlier, later)
    final = json.loads(c.backend_state(lib, root))
    built = COUNTED_BUILDERS * COUNTED_UNITS
    assert final["misses"] - before["misses"] == built, (before, final)
    assert final["hits"] - before["hits"] == built, (before, final)
    c.backend_close(lib)
    done.append("backend_state: counters never fall under four builders and end at what was built")


def door_run(door, runner, refusals):
    """Run the runner; a callable the collector released is refused, which is the right answer."""
    try:
        door.run(runner)
    except BaseException as refusal:  # reported to the caller, which names what it may be
        refusals.append(f"{type(refusal).__name__}: {refusal}")


def replay_in_child(lib_path):
    """Run replay_while_collected in a child interpreter: a freed callable called may crash it."""
    run = subprocess.run(
        [sys.executable, __file__, lib_path],
        capture_output=True,
        text=True,
        check=False,
    )
    # the child's reports (a sanitizer's) go to this error output, which the tsan leg counts
    sys.stderr.write(run.stderr)
    assert run.returncode == 0, (
        f"the replay against the collector ended with {run.returncode}: {run.stderr}"
    )
    for refusal in run.stdout.splitlines():
        assert "released by the garbage collector" in refusal, f"a replay failed: {refusal}"


if __name__ == "__main__":
    opened = o.Ctx().backend_open(sys.argv[1])
    if sys.argv[2:] == ["shutdown"]:
        # module globals: released when the interpreter ends
        left = leave_owners_to_shutdown(opened)
    else:
        for refusal in sorted(set(replay_while_collected(opened, REPLAY_ROUNDS))):
            print(refusal)
