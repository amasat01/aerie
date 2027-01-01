"""Checks of the backend handle: an object the binding owns, checked on every use.

backend_open answers a `Backend`; an integer, an object of another kind and a backend after
backend_close are refused by name, and the doors made from a closed backend are gone with it. Each
row runs in a child interpreter, because the defect it guards against is a crash or a call into an
unloaded library: the child's exit status and one answer line are what the row checks. Run through
test_binding.py, which names the library (HOST_LIB).
"""

import subprocess
import sys

# the child opens the library named by argv[1] and runs the scenario named by argv[2]
CHILD = """
import sys

import _aerie as o

c = o.Ctx()
path, scenario = sys.argv[1], sys.argv[2]
lib = c.backend_open(path)


# a DLPack producer over one plane of a door, as NumPy asks it
class o_export:

    def __init__(self, door, plane):
        self.door, self.plane = door, plane

    def __dlpack__(self, **kw):
        return self.door.plane_dlpack(self.plane, max_version=kw.get("max_version"))

    def __dlpack_device__(self):
        return (1, 0)


def refused(call):
    try:
        call()
    except (TypeError, ValueError) as e:
        return type(e).__name__ + ": " + str(e)
    return "not refused"


if scenario == "forged":
    # an integer is no backend, whatever address it spells
    print(refused(lambda: c.backend_name(4096)))
    print(refused(lambda: c.backend_name(id(lib))))
    print(refused(lambda: o.door_at(4096)))
    print(refused(lambda: o.library_info(4096)))
    print(refused(lambda: o.Door(4096)))
    print(refused(lambda: c.backend_close(4096)))
elif scenario == "closed":
    c.backend_close(lib)
    print(refused(lambda: c.backend_name(lib)))
    print(refused(lambda: c.backend_close(lib)))
    print(refused(lambda: o.door_at(lib)))
    print(refused(lambda: o.library_info(lib)))
    print(refused(lambda: o.Door(lib)))
elif scenario == "cached door":
    # a close empties the door cache; a cached door the caller still holds keeps the backend open
    first = o.door_at(lib)
    print(refused(lambda: c.backend_close(lib)))
    print(len(o.doors_made(lib)))
    del first
    print(c.backend_close(lib))
elif scenario == "open door":
    # a door made outside door_at keeps the library loaded until it is dropped, its context freed
    # or not
    door = o.Door(lib)
    door.ctx_free()
    print(refused(lambda: c.backend_close(lib)))
    del door
    print(c.backend_close(lib))
elif scenario == "export":
    # an export keeps the library loaded; its deleter runs in the mapped library after a refused
    # close, and the close that follows is accepted
    import numpy as np

    door = o.Door(lib)
    plane = door.plane_new([4], 2, 64, flags=o.EG_PLANE_ZERO)
    array = np.from_dlpack(o_export(door, plane))
    door.plane_free(plane)
    del door, plane  # a handle holds its door
    print(refused(lambda: c.backend_close(lib)))
    print(float(array.sum()))
    del array
    print(c.backend_close(lib))
"""

HELD = (
    "the backend is in use: %d doors, DLPack exports or calls hold it; drop them before closing it"
)
ROWS = {
    "forged": ("TypeError: expected a backend that backend_open answered, not int",) * 6,
    "closed": ("ValueError: the backend is closed",) * 5,
    "cached door": ("ValueError: " + HELD % 1, "0", "None"),
    "open door": ("ValueError: " + HELD % 1, "None"),
    "export": ("ValueError: " + HELD % 1, "0.0", "None"),
}


def child(path, scenario):
    """Run the scenario in a child interpreter; return its exit status and answer lines."""
    run = subprocess.run(
        [sys.executable, "-c", CHILD, path, scenario],
        capture_output=True,
        text=True,
        check=False,
    )
    return run.returncode, run.stdout.splitlines(), run.stderr


def run(done, lib_path):
    """Run every scenario on the library at `lib_path`."""
    for scenario, want in ROWS.items():
        status, lines, err = child(lib_path, scenario)
        assert status == 0, f"backend handle {scenario}: the child ended with {status}: {err}"
        # the first two lines of "forged" differ only by the integer, not by the refusal
        assert tuple(lines) == want, f"backend handle {scenario}: {lines} != {want}"
    done.append(
        "backend handle: an integer, a closed backend and a foreign object are refused by name"
    )
    done.append(
        "backend handle: a close empties the door cache, and a door still held keeps it open"
    )
    done.append("backend handle: a backend whose door or export lives is not closed")
    done.append(
        "backend handle: an export freed after its backend's close was refused runs its deleter "
        "in a mapped library"
    )
