"""Check of build.sh: a failing cargo build stops the script at that build and names it.

A library an earlier run left is then never linked. Run from test_binding.py; it needs only a
shell. A stand-in `cargo` that always fails and counts its calls is put first on PATH: the
script has one way to call cargo, so one call made shows that nothing ran after the failure.
"""

import os
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def run(done):
    """Runs build.sh with a failing cargo and records the row in `done`."""
    with tempfile.TemporaryDirectory() as scratch:
        fake = os.path.join(scratch, "cargo")
        with open(fake, "w") as script:
            script.write(
                '#!/bin/sh\necho called >> "$FAKE_CARGO_CALLS"\n'
                "echo 'fake cargo: no build today' >&2\nexit 1\n"
            )
        calls = os.path.join(scratch, "calls")
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
        env = dict(
            os.environ,
            PATH=scratch + os.pathsep + os.environ["PATH"],
            PYTHON=sys.executable,
            AERIE_EAGLE_SRC=scratch,
            RX_LIB=os.path.join(scratch, "libraptor_wings.a"),
            FAKE_CARGO_CALLS=calls,
        )
        done_run = subprocess.run(
            ["sh", os.path.join(HERE, "build.sh")], env=env, capture_output=True, text=True
        )
        with open(calls) as counted:
            made = counted.read().split()
    assert done_run.returncode != 0, done_run
    assert made == ["called"], (
        f"cargo was called {len(made)} times: the script went on after a failed build"
    )
    assert "fake cargo: no build today" in done_run.stderr, done_run.stderr
    assert "build.sh: cargo build" in done_run.stderr and "failed" in done_run.stderr, (
        done_run.stderr
    )
    done.append("build.sh: a failing cargo build stops the script and names the build")


if __name__ == "__main__":
    finished = []
    run(finished)
    print("\n".join(finished))
