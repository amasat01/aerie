"""The arrays of a bind are wrapped and bound in one crossing: `Door.plan_bind`, `Door.bind_arrays`.

Each row runs the fixture's axpb unit (y = a x + b over two planes and two uniforms) on a host
context. The refusal of every array that breaks a rule of the door is compared with the refusal of
the same arrays taken the long way (`plane_wrap` each, then `bind`): the door's own sentence is
the reference, so the new calls state it unchanged. NumPy is the oracle of the values; the
reference count of every array is the oracle of what a call keeps.
"""

import ctypes
import gc
import sys

import numpy as np
from test_door import FIXTURE, digest

import _aerie as o

COUNT = 64
STRUCTURE = o.EG_STRUCTURE_HOST_SERIAL
REDUCE = o.EG_REDUCE_COMPENSATED
SLOTS = [0, 1]
UNIFORM_SLOTS = [2, 3]
UNIFORM_VALUES = [2.0, 1.0]
HOST = (1, 0)  # DLPack device type and id of host memory


class Counted:
    """An array that counts the exports asked of it."""

    def __init__(self, array):
        """Stand for `array`."""
        self.array = array
        self.exports = 0

    def __dlpack__(self, **options):
        """Count one export and give the array's."""
        self.exports += 1
        return self.array.__dlpack__(**options)

    def __dlpack_device__(self):
        """The array's place."""
        return self.array.__dlpack_device__()


class Elsewhere(Counted):
    """An array whose tensor states another place (device type 2, id 1), as a card's array does."""

    def __dlpack__(self, **options):
        """Give the array's capsule with the place of its tensor changed."""
        capsule = super().__dlpack__(**options)
        api = ctypes.pythonapi
        api.PyCapsule_GetName.restype = ctypes.c_char_p
        api.PyCapsule_GetName.argtypes = [ctypes.py_object]
        api.PyCapsule_GetPointer.restype = ctypes.c_void_p
        api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        name = api.PyCapsule_GetName(capsule)
        # the DLTensor follows the version, context, deleter and flags of a versioned tensor and
        # heads a legacy one
        head = api.PyCapsule_GetPointer(capsule, name) + (40 if name.endswith(b"versioned") else 8)
        ctypes.c_int32.from_address(head).value = 2
        ctypes.c_int32.from_address(head + 4).value = 1
        return capsule


def arrays():
    """Fresh planes of the unit: y (written) then x (read)."""
    return np.zeros(COUNT), np.arange(COUNT, dtype=np.float64)


def run(done, raises, backends):
    """Run every row on a host context of the cpu library."""
    door = o.Door(backends["cpu"])
    unit = door.unit_load(FIXTURE, "axpb", digest(0xA1))

    def new_plan():
        """A plan over the unit for COUNT samples."""
        return door.plan_new(unit, STRUCTURE, REDUCE, COUNT)

    def whole(y, x):
        """What the long way answers for `y`, `x`: the exception it raises, else None."""
        plan, planes = new_plan(), []
        try:
            planes = [door.plane_wrap(a) for a in (y, x)]
            door.bind(plan, SLOTS, planes, UNIFORM_SLOTS, UNIFORM_VALUES)
        except Exception as refusal:  # noqa: BLE001 - the reference is whatever the door answers
            return refusal
        finally:
            for plane in planes:
                door.plane_free(plane)
            door.plan_free(plan)
        return None

    def through_plan_bind(y, x):
        """`plan_bind` of the arrays; the plan is freed. Answers the call's reply."""
        plan, count, kind, which = door.plan_bind(
            unit, STRUCTURE, REDUCE, COUNT, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES
        )
        door.plan_free(plan)
        return count, (kind, which)

    def through_bind_arrays(y, x):
        """`bind_arrays` of the arrays into a plan of its own, freed after; answers the reply."""
        plan = new_plan()
        try:
            return COUNT, door.bind_arrays(plan, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES)
        finally:
            door.plan_free(plan)

    methods = (("plan_bind", through_plan_bind), ("bind_arrays", through_bind_arrays))

    # ---- the values and what each call answers ----
    for name, call in methods:
        y, x = arrays()
        assert call(y, x) == (COUNT, HOST), name
    y, x = arrays()
    plan, count, kind, which = door.plan_bind(
        unit, STRUCTURE, REDUCE, COUNT, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES
    )
    assert (count, kind, which) == (COUNT, 1, 0), (count, kind, which)
    door.launch(plan)
    assert np.array_equal(y, 2.0 * x + 1.0)
    door.plan_free(plan)
    plan = new_plan()
    assert door.bind_arrays(plan, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES) == HOST
    y[:] = 0.0
    door.launch(plan)
    assert np.array_equal(y, 2.0 * x + 1.0)
    door.plan_free(plan)
    done.append(
        "plan_bind and bind_arrays bind the arrays, state their place and the plan runs the unit"
    )

    # ---- each array that breaks a rule of the door: the door's sentence, nothing left held ----
    read_only = np.zeros(COUNT)
    read_only.flags.writeable = False
    hostile = (
        ("a float32 plane in a float64 slot", lambda y, x: (y, x.astype(np.float32)), o.BadRequest),
        ("a strided plane", lambda y, x: (y, np.arange(2.0 * COUNT)[::2]), o.BadRequest),
        ("a read-only plane in a written slot", lambda y, x: (read_only, x), o.BadRequest),
        ("63 samples against 64", lambda y, x: (y, x[:-1]), o.BadRequest),
        ("a list for an array", lambda y, x: (y, [1.0] * COUNT), AttributeError),
        ("an array with no dimension", lambda y, x: (y, np.array(3.0)), o.BadRequest),
    )
    for what, edit, kind in hostile:
        y, x = arrays()
        y, x = edit(y, x)
        reference = whole(y, x)
        assert isinstance(reference, kind), (what, reference)
        for name, call in methods:
            held = [sys.getrefcount(a) for a in (y, x)]
            e = raises(kind, lambda: call(y, x), f"{name}: {what}")
            assert type(e) is type(reference) and str(e) == str(reference), (
                name,
                what,
                str(e),
                str(reference),
            )
            if isinstance(e, o.BadRequest):
                assert str(e) == door.error(), (what, str(e), door.error())
            del e
            assert [sys.getrefcount(a) for a in (y, x)] == held, (
                f"{name}: {what}: a reference outlives the refusal"
            )
    done.append(
        "the planes the door refuses (dtype, stride, read-only, count, no array) are refused "
        "by its own sentence, holding nothing"
    )

    # ---- the call's own refusals ----
    y, x = arrays()

    def owned(make):
        """`make(plan)` over a plan of its own, freed after; the reply is what `make` answers."""
        plan = new_plan()
        try:
            return make(plan)
        finally:
            door.plan_free(plan)

    def planned(s, a, **k):
        """plan_bind over slots `s` and arrays `a`; the plan it makes is freed."""
        reply = door.plan_bind(unit, STRUCTURE, REDUCE, COUNT, s, a, **k)
        door.plan_free(reply[0])
        return reply

    for name, call in (
        ("plan_bind", planned),
        ("bind_arrays", lambda s, a, **k: owned(lambda plan: door.bind_arrays(plan, s, a, **k))),
    ):
        e = raises(
            ValueError, lambda: call([0], [y, x]), f"{name}: slots and arrays of two lengths"
        )
        assert "slots and the values they name must have one length" in str(e), str(e)
        e = raises(o.BadRequest, lambda: call([0, 99], [y, x]), f"{name}: an unknown slot")
        assert "slot 99" in str(e), str(e)
        e = raises(
            ValueError,
            lambda: call(SLOTS, [y, x], uniform_slots=[2], uniform_values=[]),
            f"{name}: a uniform slot without a value",
        )
        assert "one length" in str(e), str(e)
        raises(TypeError, lambda: call(SLOTS, None), f"{name}: arrays None")
        raises(o.BadRequest, lambda: call([0, 0], [y, y]), f"{name}: one slot twice")
        assert call([], []) is not None, f"{name}: no array at all binds nothing"
        e = raises(
            ValueError, lambda: call(SLOTS, [y, Elsewhere(x)]), f"{name}: arrays on two places"
        )
        assert (
            "the arrays of a bind sit on one place: array 1 is on (2, 1), array 0 on (1, 0)"
            == str(e)
        ), str(e)
        del e
    e = raises(
        o.BadRequest,
        lambda: door.plan_bind(unit, STRUCTURE, REDUCE, 0, SLOTS, [y, x]),
        "plan_bind: 0 samples",
    )
    assert "a plane of shape (0) is expected" in str(e), str(e)
    del e
    done.append(
        "the call's own refusals: lengths, unknown or repeated slot, arrays of two places, a count "
        "of 0; no array binds nothing"
    )

    # ---- the sample count of the arrays that vote ----
    def counted(votes, planes, n=-1):
        """plan_bind with count `n`, the planes at `votes` voting; answers the count it states."""
        plan, count, _, _ = door.plan_bind(unit, STRUCTURE, REDUCE, n, SLOTS, planes, votes=votes)
        door.plan_free(plan)
        return count

    y, x = arrays()
    assert counted([0, 1], [y, x]) == COUNT and counted([1], [y, x]) == COUNT
    short = np.zeros(COUNT - 1)
    e = raises(
        ValueError, lambda: counted([0, 1], [y, short]), "plan_bind: voting arrays that disagree"
    )
    assert (
        str(e)
        == "the arrays of a bind state different sample counts: array 0 has 64, array 1 has 63"
    ), str(e)
    e = raises(ValueError, lambda: counted([2], [y, x]), "plan_bind: a vote of no array")
    assert str(e) == "votes: array 2 of 2", str(e)
    e = raises(ValueError, lambda: counted([-1], [y, x]), "plan_bind: a vote below the first array")
    assert str(e) == "votes: array -1 of 2", str(e)
    e = raises(ValueError, lambda: counted(None, [y, x]), "plan_bind: -1 and no vote")
    assert str(e) == "n_samples is -1: name the arrays that vote on the sample count", str(e)
    e = raises(ValueError, lambda: counted([], [y, x]), "plan_bind: -1 and an empty vote")
    assert str(e) == "n_samples is -1: name the arrays that vote on the sample count", str(e)
    e = raises(ValueError, lambda: counted([0], [y, x], n=COUNT), "plan_bind: a count and a vote")
    assert str(e) == "votes name the arrays that state the count: give n_samples -1 with them", str(
        e
    )
    e = raises(
        o.BadRequest,
        lambda: counted([0], [np.array(2.0), x]),
        "plan_bind: a vote of an array of no dimension",
    )
    assert "n_samples -1" in str(e), str(e)
    del e
    raises(TypeError, lambda: counted(["0"], [y, x]), "plan_bind: a vote that is a string")
    done.append(
        "n_samples -1 takes the count of the voting arrays and refuses disagreement, a vote out of "
        "range, no vote and a vote beside a count"
    )

    # ---- what the plan holds ----
    for name, call in methods:
        y, x = arrays()
        base = [sys.getrefcount(a) for a in (y, x)]
        if name == "plan_bind":
            plan = door.plan_bind(
                unit, STRUCTURE, REDUCE, COUNT, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES
            )[0]
        else:
            plan = new_plan()
            door.bind_arrays(plan, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES)
        assert [sys.getrefcount(a) for a in (y, x)] == [b + 1 for b in base], (
            f"{name}: the plan holds each array once"
        )
        door.launch(plan)
        door.plan_free(plan)
        gc.collect()
        assert [sys.getrefcount(a) for a in (y, x)] == base, (
            f"{name}: a freed plan lets every array go"
        )
        # the caller drops its list and its names: the plan keeps the arrays and writes into y
        y, x = arrays()
        want, out = 2.0 * x + 1.0, y
        plan = new_plan()
        door.bind_arrays(plan, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES)
        del y, x
        gc.collect()
        door.launch(plan)
        door.plan_free(plan)
        assert np.array_equal(out, want), name
    done.append(
        "the plan holds each array once, writes into arrays the caller dropped, and lets them go "
        "when it is freed"
    )

    # ---- a rebind of k arrays keeps the other slots ----
    y, x = arrays()
    plan = new_plan()
    door.bind_arrays(plan, SLOTS, [y, x], UNIFORM_SLOTS, UNIFORM_VALUES)
    x2 = x + 10.0
    held = sys.getrefcount(x)
    assert door.bind_arrays(plan, [1], [x2]) == HOST
    assert sys.getrefcount(x) == held - 1, "the replaced plane is released by the rebind"
    door.launch(plan)
    assert np.array_equal(y, 2.0 * x2 + 1.0), "y kept its binding and uniforms; x was replaced"
    y2 = np.zeros(COUNT)
    assert door.bind_arrays(plan, [0, 1], [y2, x]) == HOST
    door.launch(plan)
    assert np.array_equal(y2, 2.0 * x + 1.0)
    assert door.bind_arrays(plan, [], [], [3], [5.0]) is not None
    door.launch(plan)
    assert np.array_equal(y2, 2.0 * x + 5.0), "a uniform alone is rebound by the same call"
    e = raises(
        o.BadRequest,
        lambda: door.bind_arrays(plan, [1], [x[:-1]]),
        "bind_arrays: a rebind of a plane of 63",
    )
    assert str(e) == str(whole(y, x[:-1])), str(e)
    del e
    door.launch(plan)  # a refused rebind changed nothing
    assert np.array_equal(y2, 2.0 * x + 5.0)
    door.plan_free(plan)
    raises(ValueError, lambda: door.bind_arrays(plan, [1], [x]), "bind_arrays: a freed plan")
    done.append(
        "bind_arrays rebinds k arrays and uniforms and keeps every other slot; a refused rebind "
        "changes nothing"
    )

    # ---- one export per array, whatever the call ----
    y, x = arrays()
    py, px = Counted(y), Counted(x)
    for name, call in methods:
        call(py, px)
    plan = new_plan()
    door.bind_arrays(plan, [1], [px])
    door.plan_free(plan)
    assert (py.exports, px.exports) == (2, 3), (py.exports, px.exports)
    e = raises(o.BadRequest, lambda: through_plan_bind(py, Counted(x[:-1])), "plan_bind: a refusal")
    assert py.exports == 3, "an array is exported once even when the call is refused"
    del e
    door.unit_free(unit)
    done.append("every call asks each array for its DLPack export once")
