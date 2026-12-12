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
import threading

import numpy as np

import _aerie as o
from test_door import Export

THREADS = 6
NODE_THREADS = 2
ROUNDS = 3000
# a deadlock fails the run with every thread's stack instead of hanging it
HANG_SECONDS = 120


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


def run(done, backends):
    """Run every row on a context of the cpu library."""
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
