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
elif scenario == "stale door":
    # a door of a closed library is not served to the library opened after it
    first = o.door_at(lib)
    c.backend_close(lib)
    second_lib = c.backend_open(path)
    second = o.door_at(second_lib)
    print("stale" if second is first else "fresh")
    print(refused(lambda: first.ctx_info()))
    print(len(o.doors_made(second_lib)))
    c.backend_close(second_lib)
elif scenario == "open contexts":
    # a context made outside door_at keeps the library loaded until it is freed
    door = o.Door(lib)
    print(refused(lambda: c.backend_close(lib)))
    door.ctx_free()
    print(c.backend_close(lib))
"""

ROWS = {
    "forged": ("TypeError: expected a backend that backend_open answered, not int",) * 6,
    "closed": ("ValueError: the backend is closed",) * 5,
    "stale door": ("fresh", "ValueError: the context is freed", "1"),
    "open contexts": (
        "ValueError: the backend still has 1 open contexts made outside door_at; free them first",
        "None",
    ),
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
    done.append("backend handle: a door of a closed backend is not served to the next one opened")
    done.append(
        "backend handle: a context made outside door_at keeps the library loaded until it is freed"
    )
