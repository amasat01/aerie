"""Threads on one context and one door give the values one thread gives.

Eight threads run 200 rounds each: on one `Ctx` (build an expression and dump it), on one `Door`
(wrap two arrays, bind and launch the fixture's axpb unit, read the result through NumPy, free the
planes and the plan), and through a backend entry that holds no object (the backend's name). Each
value is compared with the one a single thread computed first. On a free-threaded interpreter the
threads run at once and the binding's own sections and counts are all that orders them; with the
interpreter lock the same rows run with the lock passed between threads at every door call, which
is what a machine without a free-threaded interpreter can check.

Each row that starts threads prints `THREADED <group> <row> <threads>`; ci/binding_tsan.sh runs this
file under ThreadSanitizer and counts those lines by group. The group `counts` holds the rows whose
claim is the binding's atomic counts and the spans it runs without the interpreter lock, which run
in parallel under the lock too, so the sanitizer proves them on any interpreter; the group
`sections` holds the rows whose claim is a critical section, which only a free-threaded interpreter
runs.

Run: PYTHONPATH=<binding>/build HOST_LIB=<cpu library> python test_free_threaded.py
"""

import gc
import os
import sys
import threading

import numpy as np

import _aerie as o
import test_door_threads
from test_door import FIXTURE, digest

THREADS = 8
ROUNDS = 200
LEAF = (
    "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '%s'), ('quantity', None), "
    "('wire_index', 0), ('sorted', False))"
)
ADD = "(('kind', 'add'), ('literal', None))"
# the elements of a race row's plan: a launch long enough that calls queue on the context's lock,
# where a free can overtake a call that read its handle before the free
RACE_COUNT = 1 << 15


def threaded(group, row, work):
    """Run `work(index)` on THREADS threads started together; answer each thread's values."""
    start = threading.Barrier(THREADS)
    values = [None] * THREADS
    failures = []

    def body(index):
        """One thread: wait for the others, then run every round."""
        start.wait()
        try:
            values[index] = work(index)
        except BaseException as failure:  # noqa: BLE001 - every failure is reported with its row
            failures.append(failure)

    workers = [threading.Thread(target=body, args=(i,)) for i in range(THREADS)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    print(f"THREADED {group} {row} {THREADS}", flush=True)
    if failures:
        raise failures[0]
    return values


def context_rows(done):
    """Builds and dumps of one context from eight threads equal one thread's."""
    c = o.Ctx()

    def build(name):
        """Build y = a + name and answer its dump."""
        a = c.make("Leaf", "f64", [], None, [], LEAF % "a")
        b = c.make("Leaf", "f64", [], None, [], LEAF % name)
        s = c.make("Op", "f64", [], None, [a, b], ADD)
        return c.dump([c.make("Assign", "f64", [], None, [s], "(('name', 'y'),)")])

    want = [build(f"b{i}") for i in range(THREADS)]
    got = threaded("sections", "context", lambda index: [build(f"b{index}") for _ in range(ROUNDS)])
    for index, dumps in enumerate(got):
        assert all(dump == want[index] for dump in dumps), f"thread {index}: another dump"
    done.append("eight threads on one context give the single-thread dumps")


def door_rows(done, backend):
    """Launches on one door from eight threads equal one thread's."""
    door = o.Door(backend)
    unit = door.unit_load(FIXTURE, "axpb", digest(0xA1))
    count = 64

    def launch(index):
        """Launch y = a x + b over planes of the thread's own through the shared door; answer y."""
        x, y = np.arange(count, dtype=np.float64) + index, np.zeros(count)
        px, py = door.plane_wrap(x), door.plane_wrap(y)
        plan = door.plan_new(unit, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, count)
        door.bind(plan, [0, 1], [py, px], [2, 3], [2.0, float(index)])
        door.launch(plan)
        door.plan_free(plan)
        door.plane_free(px)
        door.plane_free(py)
        return y

    want = [launch(i) for i in range(THREADS)]
    got = threaded("sections", "door", lambda index: [launch(index) for _ in range(ROUNDS)])
    for index, results in enumerate(got):
        # the same unit over the same values on the same host: bit identity is the door's promise
        assert all(np.array_equal(y, want[index]) for y in results), f"thread {index}: another y"
    door.unit_free(unit)
    done.append("eight threads on one door give the single-thread values")


def bind_arrays_rows(done, backend):
    """Binding arrays from eight threads gives one thread's values; no free races a bind.

    Every thread binds planes of its own into plans of its own on one door, by `plan_bind` and then
    by `bind_arrays` over the same plan. In the race row the odd threads free plans bound
    beforehand, whose arrays each give up the plane the plan held (a deleter that runs on the
    freeing thread), while the even threads bind, launch and free other plans and collect garbage:
    no call touches a plane another call is releasing.
    """
    door = o.Door(backend)
    unit = door.unit_load(FIXTURE, "axpb", digest(0xA1))
    count = 64

    def bound(index):
        """The y a plan makes from the thread's own planes: bound by `plan_bind`, then rebound."""
        x, y = np.arange(count, dtype=np.float64) + index, np.zeros(count)
        plan, found, _, _ = door.plan_bind(
            unit, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, -1, [0, 1], [y, x],
            [2, 3], [2.0, float(index)], votes=[0, 1],
        )  # fmt: skip
        assert found == count
        door.launch(plan)
        first = y.copy()
        x2 = x + 1.0
        door.bind_arrays(plan, [1], [x2])
        door.launch(plan)
        door.plan_free(plan)
        return first, y.copy()

    want = [bound(i) for i in range(THREADS)]
    got = threaded("sections", "bind_arrays", lambda index: [bound(index) for _ in range(ROUNDS)])
    for index, results in enumerate(got):
        assert all(
            np.array_equal(a, want[index][0]) and np.array_equal(b, want[index][1])
            for a, b in results
        ), f"thread {index}: another y"

    def stored(index):
        """A plan bound over arrays of the thread's own, and the y it will make."""
        x, y = np.arange(count, dtype=np.float64) + index, np.zeros(count)
        plan = door.plan_bind(
            unit, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, count, [0, 1], [y, x],
            [2, 3], [2.0, 1.0],
        )[0]  # fmt: skip
        return plan, x

    waiting = {index: [stored(index) for _ in range(ROUNDS)] for index in range(1, THREADS, 2)}

    def race(index):
        """Odd threads free their plans; even threads bind, launch and free others, and collect."""
        if index % 2:
            for plan, _ in waiting[index]:
                door.plan_free(plan)
            return 0
        for round_ in range(ROUNDS):
            first, _ = bound(index)
            assert np.array_equal(first, want[index][0])
            if round_ % 10 == 0:
                gc.collect()
        return ROUNDS

    threaded("counts", "bind_free_race", race)
    door.unit_free(unit)
    done.append(
        "eight threads binding arrays into plans of their own give the single-thread values, and "
        "a free races no bind"
    )


def recording_rows(done, backend):
    """Recordings on one door from eight threads, one at a time, give one thread's node calls.

    The door admits one recording per context and refuses a second by name; the binding keeps the
    open recording's host nodes (`recording`, `recorded`) in the Door's own records, which only the
    Door's section orders on a free-threaded interpreter: without it this row is a race there.
    """
    door = o.Door(backend)
    cell = door.plane_wrap(np.zeros(1))
    calls = []
    node = door.host_node("counted", lambda views: calls.append(1))

    def record_once():
        """Open a recording (retrying while another thread's is open), call the node, replay it."""
        while True:
            try:
                door.record_begin()
                break
            except o.BadRequest as refusal:
                assert str(refusal) == "eg_record_begin: already recording", str(refusal)
        door.host_call(node, [cell], [o.EG_ACCESS_READ])
        graph = door.record_end()
        door.graph_launch(graph)
        door.graph_free(graph)

    record_once()
    per_round = len(calls)
    calls.clear()
    rounds = ROUNDS // 10
    threaded("sections", "recording", lambda index: [record_once() for _ in range(rounds)])
    assert len(calls) == per_round * rounds * THREADS, (len(calls), per_round)
    door.host_node_free(node)
    door.plane_free(cell)
    done.append("recordings on one door from eight threads give the single-thread node calls")


def free_rows(done, backend):
    """A free racing calls on one plan: each call runs whole or is refused as freed, never between.

    One thread frees the plan, retrying while a call uses it (refused by name: a free waits for the
    calls, it is never promised to win against them); the others launch it LAUNCHES times each, or
    until a launch is refused as freed. With the in-use count no launch reads a pointer a free took.
    """
    door = o.Door(backend)
    unit = door.unit_load(FIXTURE, "axpb", digest(0xA1))
    x, y = np.arange(float(RACE_COUNT)), np.zeros(RACE_COUNT)
    px, py = door.plane_wrap(x), door.plane_wrap(y)
    busy = "the plan is in use by a call or a launch recipe"
    launches = 20
    for _ in range(ROUNDS // 10):
        plan = door.plan_new(unit, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, RACE_COUNT)
        door.bind(plan, [0, 1], [py, px], [2, 3], [2.0, 1.0])

        def race(index, plan=plan):
            """Thread 0 frees the plan; the others launch it: answer what each saw, in order."""
            seen = []
            while index == 0 and not seen:
                try:
                    door.plan_free(plan)
                    seen.append("freed")
                except o.BadRequest:
                    raise
                except ValueError as refusal:
                    assert str(refusal).startswith(busy), str(refusal)
            while index != 0 and len(seen) < launches and "refused" not in seen:
                try:
                    door.launch(plan)
                    seen.append("ran")
                except o.BadRequest as refusal:
                    assert str(refusal) == "plan: freed by the caller", str(refusal)
                    # the binding refused it: a launch that reached the door with the freed plan
                    # leaves the door's own reason for this thread, in the same words
                    assert door.error() == "", door.error()
                    seen.append("refused")
            return seen

        outcomes = threaded("counts", "free_race", race)
        assert outcomes[0] == ["freed"], outcomes[0]
        for seen in outcomes[1:]:
            # every launch before the free ran; the first one after it was refused, and was the last
            ran = seen.count("ran")
            assert seen[:ran] == ["ran"] * ran and seen[ran:] in ([], ["refused"]), seen
    assert np.array_equal(y, 2.0 * x + 1.0)
    door.plane_free(px)
    door.plane_free(py)
    door.unit_free(unit)
    done.append(
        "a free racing calls on one plan waits for them, and the calls after it are refused"
    )


def context_free_round(backend, order=None):
    """One round of a free racing calls on one context; return `(x, y, launched)`.

    `order` is None for the race itself, "free first" to free the context before any thread
    launches, or "launch first" to run one launch before the race begins: the two outcomes the
    race may end in, each forced. `launched` says whether any launch reached the door.
    """
    busy = "the context is in use by a call"
    launches = 20
    door = o.Door(backend)
    unit = door.unit_load(FIXTURE, "axpb", digest(0xA1))
    x, y = np.arange(float(RACE_COUNT)), np.zeros(RACE_COUNT)
    px, py = door.plane_wrap(x), door.plane_wrap(y)
    plan = door.plan_new(unit, o.EG_STRUCTURE_HOST_SERIAL, o.EG_REDUCE_COMPENSATED, RACE_COUNT)
    door.bind(plan, [0, 1], [py, px], [2, 3], [2.0, 1.0])
    reached = []  # one entry for each launch that returned
    if order == "launch first":
        door.launch(plan)
        reached.append(True)
    if order == "free first":
        door.ctx_free()

    def race(index):
        """Thread 0 frees the context; the others call it: answer what each saw, in order."""
        seen = ["freed"] if index == 0 and order == "free first" else []
        while index == 0 and not seen:
            try:
                door.ctx_free()
                seen.append("freed")
            except ValueError as refusal:
                assert str(refusal).startswith(busy), str(refusal)
        while index != 0 and len(seen) < launches and "refused" not in seen:
            try:
                door.launch(plan)
                reached.append(True)
                door.ctx_info()
                seen.append("ran")
            except ValueError as refusal:
                assert str(refusal) == "the context is freed", str(refusal)
                seen.append("refused")
        return seen

    outcomes = threaded("counts", "ctx_free_race", race)
    assert outcomes[0] == ["freed"], outcomes[0]
    for seen in outcomes[1:]:
        ran = seen.count("ran")
        assert seen[:ran] == ["ran"] * ran and seen[ran:] in ([], ["refused"]), seen
    return x, y, bool(reached)


def context_free_rows(done, backend):
    """A free racing calls on one context: each call runs or is refused as freed, never between.

    Thread 0 frees the context, retrying while a call uses it (refused by name); the others launch
    a plan and read the context's facts LAUNCHES times each, or until a call is refused as freed. A
    call that read the context before the free and reached the door after it would be refused by
    the door itself (BadRequest) or read a freed context: the context's in-use count makes the free
    wait for the calls and the binding refuse every call after it. The values follow the outcome:
    when no launch reached the door the output is all zeros, and when one did it is exactly
    2x+1. Both outcomes are forced once each round of the race, so both branches run every time.
    """
    forced = {"free first": False, "launch first": True}
    for order, want in forced.items():
        x, y, launched = context_free_round(backend, order)
        assert launched == want, (order, launched)
        assert np.array_equal(y, 2.0 * x + 1.0 if launched else np.zeros_like(y)), order
    for _ in range(ROUNDS // 10):
        x, y, launched = context_free_round(backend)
        assert np.array_equal(y, 2.0 * x + 1.0 if launched else np.zeros_like(y)), launched
    done.append("a free racing calls on one context waits for them; the calls after it are refused")


def backend_rows(done, c, backend):
    """A backend entry from eight threads answers what one thread does."""
    want = c.backend_name(backend)

    def ask(index):
        """Ask the backend's name ROUNDS times."""
        return [c.backend_name(backend) for _ in range(ROUNDS)]

    got = threaded("counts", "backend", ask)
    assert all(name == want for names in got for name in names), got
    done.append("eight threads on one backend entry give the single-thread answer")


def main():
    """Run every row on the cpu library HOST_LIB names (opened by its folder)."""
    done = []
    context_rows(done)
    c = o.Ctx()
    backend = c.backend_open(os.path.dirname(os.environ["HOST_LIB"]))
    door_rows(done, backend)
    bind_arrays_rows(done, backend)
    recording_rows(done, backend)
    free_rows(done, backend)
    context_free_rows(done, backend)
    backend_rows(done, c, backend)
    # the lock order of exports, deleters and host nodes on one context (its own threads)
    test_door_threads.run(done, {"cpu": backend}, os.path.dirname(os.environ["HOST_LIB"]))
    print(
        f"THREADED counts lock_order {test_door_threads.THREADS + test_door_threads.NODE_THREADS}"
    )
    gc.collect()  # the lock-order rows leave host nodes in cycles that hold their door
    c.backend_close(backend)
    free = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
    form = "free-threaded" if free else "with the interpreter lock"
    print(f"test_free_threaded: {len(done)} checks passed ({form})")


if __name__ == "__main__":
    main()
