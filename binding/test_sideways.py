"""The two libraries are isolated: neither's answers change with the other present or absent.

Each backend is also asked from a copy of its folder: its manifest, library and own documents.
Run through test_binding.py, which names the two libraries (HOST_LIB and CUDA_LIB).
"""

import os
import shutil
import tempfile

HOST_COMPILER = "c++ || Apple clang version 21.0.0 || 0"
HOST_STATED = (
    '{"headers": "roots", "gcc": false, "isa": "arm64", "l1d_bytes": 131072, "l2_bytes": 16777216,'
    ' "cache_source": "stated"}'
)
CUDA_COMPILER = "/usr/local/cuda/bin/nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0"
CUDA_STATED = '{"device_release": "12.6", "device_arch": "sm_80"}'
# for each library: the target it serves, the compiler and stated machine of its facts question,
# and the documents it ships
ASKS = {
    "cpu": ("host", HOST_COMPILER, HOST_STATED, ("build.json", "arm.json", "x86.json")),
    "cuda": ("cuda", CUDA_COMPILER, CUDA_STATED, ("cuda_build.json", "cuda.json")),
}


def answers(o, path):
    """Return the identity, facts answer and shipped documents of the backend folder `path`."""
    c = o.Ctx()
    lib = c.backend_open(path)
    name = c.backend_name(lib)
    target, compiler, stated, cards = ASKS[name]
    record = {
        "name": name,
        "identity": c.backend_identity(lib),
        "facts": c.backend_facts(lib, target, compiler, stated),
        "cards": {card: c.backend_card(lib, card) for card in cards},
    }
    c.backend_close(lib)
    return record


def alone(o, path):
    """Return `answers` read from a copy of the backend folder `path`, documents included."""
    folder = tempfile.mkdtemp(prefix="aerie_alone_")
    try:
        copy = os.path.join(folder, os.path.basename(path))
        shutil.copytree(path, copy)
        return answers(o, copy)
    finally:
        shutil.rmtree(folder)


def refused_by_name(o, raises, libs, name, other):
    """Check that the library `name` refuses a facts question for the target of `other`."""
    c = o.Ctx()
    lib = c.backend_open(libs[name])
    target, compiler, stated, _ = ASKS[other]

    def ask():
        return c.backend_facts(lib, target, compiler, stated)

    e = raises(o.BadRequest, ask, f"{name}: a facts question for the target of {other}")
    assert name in str(e) and target in str(e), str(e)
    c.backend_close(lib)


def run(done, o, raises, libs, host_text):
    """Check the isolation of the libraries `libs` (name to path).

    `host_text(lib)` renders one host unit in an opened library.
    """
    cpu_before = answers(o, libs["cpu"])
    cuda_before = answers(o, libs["cuda"])
    c = o.Ctx()
    cpu = c.backend_open(libs["cpu"])
    text_before = host_text(cpu)
    cuda = c.backend_open(libs["cuda"])
    # both are open now: nothing either answers moves with the other present
    assert answers(o, libs["cpu"]) == cpu_before, "cpu moved, cuda open"
    assert answers(o, libs["cuda"]) == cuda_before, "cuda moved, cpu open"
    assert host_text(cpu) == text_before, "a host text moved, cuda open"
    c.backend_close(cuda)
    c.backend_close(cpu)
    done.append("sideways: with the other library open, every answer of each is unchanged")
    # a folder holding one library and its own documents answers as the two do side by side
    assert alone(o, libs["cpu"]) == cpu_before, "cpu answers differ when it stands alone"
    assert alone(o, libs["cuda"]) == cuda_before, "cuda answers differ when it stands alone"
    done.append("sideways: each library stands alone with its own documents, answers the same")
    refused_by_name(o, raises, libs, "cpu", "cuda")
    refused_by_name(o, raises, libs, "cuda", "cpu")
    done.append("sideways: each library refuses the other's target by name")
