"""Checks of the launch recipes: kernels called through jax's foreign-function interface.

Run from test_binding.py on a host context, only where jax is installed. The kernels are the door's
own fixture units; the oracles are the NumPy formula of each kernel and math.fsum for the sum.
"""

import math
import os
import sys
import threading

# two host devices, so that one jit function can be called on both (jax reads this once, at its
# first use)
if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
    ).strip()

import jax
import jax.numpy as jnp
import numpy as np

import _aerie as o

jax.config.update("jax_enable_x64", True)

EXT = "dylib" if sys.platform == "darwin" else "so"
FIXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "build", f"libfixture_unit.{EXT}"
)
TARGET = "aerie_launch_recipe"
MISPLACED = "aerie_launch_recipe_misplaced"
EPS = np.finfo(np.float64).eps
N = 1000


def digest(byte):
    """The 32-byte digest of a fixture unit: its one byte repeated."""
    return bytes([byte]) * o.EG_DIGEST_BYTES


def call(number, shapes, *operands, target=TARGET, **options):
    """The results of the recipe `number` called through jax's foreign-function interface."""
    types = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in shapes]
    function = jax.ffi.ffi_call(target, types, **options)
    return function(*operands, recipe=np.int64(number))


class Kernel:
    """A fixture unit with its plan on a door, and the slot numbers of its names."""

    def __init__(self, door, name, byte, n_samples, structure=o.EG_STRUCTURE_HOST_TEAM):
        """Load the unit and make a plan over `n_samples` samples."""
        self.door = door
        self.unit = door.unit_load(FIXTURE, name, digest(byte))
        self.slot = {n: i for i, n in enumerate(door.unit_slot_names(self.unit))}
        self.plan = door.plan_new(self.unit, structure, o.EG_REDUCE_COMPENSATED, n_samples)
        self.held = []  # the arrays of planes bound beforehand: alive as long as the plan is

    def bind_beforehand(self, name, array):
        """Bind a plane the calls do not carry; it stays bound between calls."""
        plane = self.door.plane_wrap(array)
        self.door.bind(self.plan, [self.slot[name]], [plane])
        self.held.append((array, plane))

    def close(self):
        """Free the plan, the planes bound beforehand and the unit."""
        self.door.plan_free(self.plan)
        for _, plane in self.held:
            self.door.plane_free(plane)
        self.door.unit_free(self.unit)


def check_formula(door, done):
    """Rows (a) and (b): a kernel called eagerly, under jit and under vmap equals its formula."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    a, b = 2.5, -1.25
    door.bind(kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [a, b])
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["y"]])
    x = np.random.default_rng(3).standard_normal(N)
    want = a * x + b
    # one multiply and one add, fused or not: each rounds at most eps / 2 of its own magnitude
    bound = EPS * (np.abs(a * x) + abs(b))
    (got,) = call(number, [((N,), np.float64)], jnp.asarray(x))
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    done.append("launch_recipe: a kernel called through ffi_call equals a * x + b within eps")
    jitted = jax.jit(lambda v: call(number, [((N,), np.float64)], v)[0] + 0.0)
    assert (np.abs(np.asarray(jitted(jnp.asarray(x))) - want) <= bound).all()
    rows = np.random.default_rng(4).standard_normal((3, N))
    batched = jax.vmap(lambda v: call(number, [((N,), np.float64)], v, vmap_method="sequential")[0])
    assert (
        np.abs(np.asarray(batched(jnp.asarray(rows))) - (a * rows + b))
        <= EPS * (np.abs(a * rows) + abs(b))
    ).all()
    done.append("launch_recipe: the same kernel under jax.jit and jax.vmap (sequential) equals it")
    door.launch_recipe_free(number)
    kernel.close()


def check_plan_after_call(door, done, raises):
    """Row: a call unbinds the buffers the framework took back, so Python cannot reach them.

    The plan keeps its uniforms, a launch from Python is refused naming the unbound slot, and the
    next call binds the new buffers again.
    """
    kernel = Kernel(door, "axpb", 0xA1, N)
    door.bind(kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [2.0, 1.0])
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["y"]])
    x = np.arange(float(N))
    for _ in range(2):
        (got,) = call(number, [((N,), np.float64)], jnp.asarray(x))
        assert (np.asarray(got) == 2.0 * x + 1.0).all()
        error = raises(
            o.BadRequest, lambda: door.launch(kernel.plan), "launch: a plan after a recipe call"
        )
        assert f"slot {kernel.slot['y']} " in str(error), str(error)
        assert door.error() == str(error), (door.error(), str(error))
        error = raises(
            o.BadRequest,
            lambda: door.unbind(kernel.plan, [kernel.slot["x"]]),
            "unbind: a slot the recipe call already unbound",
        )
        assert "is unbound" in str(error), str(error)
    door.launch_recipe_free(number)
    done.append("launch_recipe: a call leaves the framework's buffers unbound, the next call binds")
    kernel.close()


def check_sum(door, done):
    """Row (c): a kernel that sums over samples returns the finished cell."""
    kernel = Kernel(door, "prefixsum", 0xBC, N)
    count = np.zeros(1, dtype=np.uint32)
    kernel.bind_beforehand("index_count", count)
    door.set_count(kernel.plan, N)
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["tot"]])
    x = np.random.default_rng(5).standard_normal(N) * 1e3
    (total,) = call(number, [((1,), np.float64)], jnp.asarray(x))
    # The fixture kernel adds each row of four samples in plain arithmetic, at most 3 additions of
    # unit roundoff eps / 2 on the magnitudes of the row; the door then sums the rows compensated,
    # which adds 2 eps |s| + n eps^2 sum |x| (Higham, Accuracy and Stability, ch. 4).
    exact = math.fsum(x)
    bound = 1.5 * EPS * np.abs(x).sum() + 2 * EPS * abs(exact) + N * EPS**2 * np.abs(x).sum()
    assert abs(float(total[0]) - exact) <= bound, (float(total[0]), exact, bound)
    # the same plan launched directly gives the very bits the call gave
    direct_total = np.zeros(1)
    planes = [door.plane_wrap(array) for array in (direct_total, x, count)]
    direct = door.plan_new(kernel.unit, o.EG_STRUCTURE_HOST_TEAM, o.EG_REDUCE_COMPENSATED, N)
    slot = kernel.slot
    door.bind(direct, [slot["tot"], slot["x"], slot["index_count"]], planes)
    door.set_count(direct, N)
    door.launch(direct)
    assert float(total[0]) == float(direct_total[0])
    door.plan_free(direct)
    for plane in planes:
        door.plane_free(plane)
    done.append("launch_recipe: a sum over samples returns the finished cell, equal to math.fsum")
    door.launch_recipe_free(number)
    kernel.close()


def scatter(idx, jdx, val, table, size):
    """The formula of the fixture's scatter: acc[idx[i]] += val[i] * table[jdx[i]]."""
    acc = np.zeros(size)
    np.add.at(acc, idx, val * table[jdx])
    return acc


def check_state(door, done, raises):
    """Rows (d) and the clear: a carried state, a different result buffer, a flagged result."""
    rng = np.random.default_rng(6)
    size = 16
    # the fixture's scatter adds into its target without atomics: it runs one partition at a time
    kernel = Kernel(door, "scatp", 0x72, N, o.EG_STRUCTURE_HOST_SERIAL)
    table = rng.standard_normal(8)
    kernel.bind_beforehand("tbl", table)
    idx = rng.integers(0, size, N).astype(np.int32)
    jdx = rng.integers(0, 8, N).astype(np.int32)
    val = rng.standard_normal(N)
    state = rng.standard_normal(size)
    slot = kernel.slot
    inputs = [slot["idx"], slot["jdx"], slot["val"], None]
    shape = [((size,), np.float64)]
    operands = (jnp.asarray(idx), jnp.asarray(jdx), jnp.asarray(val), jnp.asarray(state))
    # one accumulation of a sum of up to N products: each rounds at most eps / 2 of the running
    # magnitude, which the sum of the magnitudes bounds
    magnitude = scatter(idx, jdx, np.abs(val), np.abs(table), size)
    bound = N * EPS * (magnitude + np.abs(state))
    want = state + scatter(idx, jdx, val, table, size)
    carried = door.launch_recipe(kernel.plan, inputs, [slot["acc"]], aliases=[(3, 0)])
    # the framework is not told of the alias: it hands the call a result buffer of its own, and
    # the carried state must still be what the kernel accumulates into
    (got,) = call(carried, shape, *operands)
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    assert np.array_equal(np.asarray(operands[3]), state), "the operand is not changed"
    # told of it, the framework hands back the operand's own buffer: nothing moves
    (got,) = call(carried, shape, *operands, input_output_aliases={3: 0})
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    done.append("launch_recipe: an aliased carried state survives a different result buffer")
    # a result no one clears starts from what its buffer held, and a flagged one from zero
    kept = door.launch_recipe(kernel.plan, inputs, [slot["acc"]])
    cleared = door.launch_recipe(kernel.plan, inputs, [slot["acc"]], zero=[0])
    (got,) = call(kept, shape, *operands, input_output_aliases={3: 0})
    assert (np.abs(np.asarray(got) - want) <= bound).all()
    (got,) = call(cleared, shape, *operands, input_output_aliases={3: 0})
    assert (np.abs(np.asarray(got) - scatter(idx, jdx, val, table, size)) <= bound).all()
    done.append("launch_recipe: a result flagged in zero is cleared before the launch")
    e = raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, inputs, [slot["acc"]], zero=[0], aliases=[(3, 0)]),
        "launch_recipe: a cleared result that carries an alias",
    )
    assert "is not cleared" in str(e)
    e = raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, inputs, [slot["acc"]], aliases=[(3, 0), (3, 0)]),
        "launch_recipe: an operand aliased twice",
    )
    assert "operand 3 is aliased twice" in str(e), str(e)
    done.append("launch_recipe: an operand aliased twice is refused by name")
    for number in (carried, kept, cleared):
        door.launch_recipe_free(number)
    kernel.close()


def check_refusals(door, done, raises):
    """Rows (e) and (g): the refusals, each by name, and a freed recipe."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    door.bind(kernel.plan, [], [], [2, 3], [1.0, 0.0])
    slot = kernel.slot
    number = door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]])
    shape = [((N,), np.float64)]
    # the door's own sentence for a float32 plane in a float64 slot
    plane = door.plane_wrap(np.zeros(N, dtype=np.float32))
    refused = raises(
        o.BadRequest,
        lambda: door.bind(kernel.plan, [slot["x"]], [plane]),
        "bind: a float32 plane in a float64 slot",
    )
    door.plane_free(plane)
    sentence = str(refused)
    wrong = jnp.zeros(N, dtype=jnp.float32)
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(number, shape, wrong)[0]),
        "launch_recipe: a float32 operand in a float64 slot",
    )
    assert sentence in str(e), (sentence, str(e))
    done.append("launch_recipe: a wrong element type is refused with the door's own sentence")
    unknown = 1 << 40
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(unknown, shape, jnp.zeros(N))[0]),
        "launch_recipe: an unknown recipe number",
    )
    assert f"launch recipe {unknown} is not registered" in str(e), str(e)
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(number, shape, jnp.zeros(N), jnp.zeros(N))[0]),
        "launch_recipe: two operands for a recipe of one",
    )
    assert "takes 1 operands and 1 results, this call has 2 and 1" in str(e), str(e)
    done.append("launch_recipe: an unknown number and a wrong count of buffers are refused by name")
    e = raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], aliases=[(0, 0)]),
        "launch_recipe: an alias of an operand that takes a slot",
    )
    assert "takes no slot" in str(e)
    e = raises(ValueError, lambda: door.plan_free(kernel.plan), "plan_free: a plan a recipe runs")
    assert "free the recipe first" in str(e)
    e = raises(ValueError, lambda: door.ctx_free(), "ctx_free: a context that serves a recipe")
    assert "free them first" in str(e)
    door.launch_recipe_free(number)
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(number, shape, jnp.zeros(N))[0]),
        "launch_recipe: a freed recipe",
    )
    assert f"launch recipe {number} is not registered" in str(e), str(e)
    e = raises(ValueError, lambda: door.launch_recipe_free(number), "launch_recipe_free: twice")
    assert "is not registered" in str(e)
    done.append("launch_recipe_free: a freed recipe is refused when called and when freed again")
    kernel.close()


def check_call_kind(door, done, raises):
    """A call refuses a recipe of the other kind before it reads a buffer.

    A host family called by the handler of a device platform: the handler is registered here under
    another name for the host platform, so that the host's own buffers reach it.
    """
    kernel = Kernel(door, "axpb", 0xA1, N)
    door.bind(kernel.plan, [], [], [2, 3], [2.0, 1.0])
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["y"]])
    platform = door.ctx_info()["platform"]
    jax.ffi.register_ffi_target(MISPLACED, o.launch_target(True), platform=platform)
    x = jnp.arange(float(N))
    shape = [((N,), np.float64)]
    e = raises(
        jax.errors.JaxRuntimeError,
        lambda: np.asarray(call(number, shape, x, target=MISPLACED)[0]),
        "launch_recipe: a host recipe called by the handler of a device platform",
    )
    assert f"launch recipe {number} runs on a host; a call on a device cannot run it" in str(e), e
    (got,) = call(number, shape, x)
    assert np.array_equal(np.asarray(got), 2.0 * np.asarray(x) + 1.0), "the host handler still runs"
    done.append("launch_recipe: a call refuses a recipe of the other kind before it reads a buffer")
    door.launch_recipe_free(number)
    kernel.close()


def check_key(door, done, raises):
    """Row (h): a recipe registered under the caller's key is called by that key and no other."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    door.bind(kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [2.0, 1.0])
    slot = kernel.slot
    key = (1 << 62) + 5
    assert door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=key) == key
    x = np.random.default_rng(6).standard_normal(N)
    (got,) = call(key, [((N,), np.float64)], jnp.asarray(x))
    assert (np.abs(np.asarray(got) - (2.0 * x + 1.0)) <= EPS * (np.abs(2.0 * x) + 1.0)).all()
    e = raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=key),
        "launch_recipe: a key in use",
    )
    assert f"launch recipe {key} has a member on device -1 already" in str(e), str(e)
    raises(
        ValueError,
        lambda: door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=-1),
        "launch_recipe: a negative key",
    )
    # a number made without a key never lands on a key in use
    made = door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]])
    assert made != key
    door.launch_recipe_free(made)
    door.launch_recipe_free(key)
    assert door.launch_recipe(kernel.plan, [slot["x"]], [slot["y"]], key=key) == key
    door.launch_recipe_free(key)
    done.append(
        "launch_recipe: a key names its recipe, a key in use is refused, a freed key is free"
    )
    kernel.close()


def two_doors_with_kernels(backends):
    """Two doors on host contexts of one opened library, each with the axpb kernel and its plan."""
    doors = [o.Door(backends["cpu"]), o.Door(backends["cpu"])]
    kernels = [Kernel(d, "axpb", 0xA1, N) for d in doors]
    for d, k in zip(doors, kernels, strict=True):
        d.bind(k.plan, [], [], [k.slot["a"], k.slot["b"]], [2.0, 1.0])
    return doors, kernels


def close_all(doors, kernels):
    """Close the kernels and free the contexts."""
    for k in kernels:
        k.close()
    for d in doors:
        d.ctx_free()


def check_family_refusals(backends, done, raises):
    """A key a family holds takes a door's member only on a device it has none on, with the slots
    of the first, of one library; a member is freed by its own door, and the number goes with the
    last one.
    """
    doors, kernels = two_doors_with_kernels(backends)
    (first, second), (k1, k2) = doors, kernels
    key = (1 << 62) + 9

    def member(door, kernel, operands=None, results=None, zero=(), aliases=((1, 0),)):
        """Register `door`'s member under `key`; the default states the family's first convention:
        an operand and a carried one, two results, the second operand aliased to the first result.
        """
        slot = kernel.slot
        operands = operands if operands is not None else [slot["x"], None]
        results = results if results is not None else [slot["y"], slot["a"]]
        return door.launch_recipe(
            kernel.plan, operands, results, zero=zero, aliases=aliases, key=key
        )

    assert member(first, k1) == key
    e = raises(
        ValueError, lambda: member(second, k2), "launch_recipe: a second member, same device"
    )
    assert str(e) == f"launch recipe {key} has a member on device -1 already", str(e)
    done.append("launch_recipe: a second member on a door of the same device is refused by name")
    # the same convention reaches the device check above, so each variation below is refused for
    # the convention alone: the slots, the counts of operands and of results, the cleared results
    # and the aliases each have a refused case
    slot = k2.slot
    variations = {
        "an operand slot": dict(operands=[slot["b"], None]),
        "a result slot": dict(results=[slot["y"], slot["b"]]),
        "the operand count": dict(operands=[slot["x"], None, None]),
        "the result count": dict(results=[slot["y"]]),
        "a cleared result": dict(zero=[1], aliases=()),
        "the alias target": dict(aliases=((1, 1),)),
        "no alias": dict(aliases=()),
    }
    want = f"launch recipe {key} binds other slots: a member binds the slots, cleared results and"
    for what, changed in variations.items():
        e = raises(
            ValueError, lambda c=changed: member(second, k2, **c), f"a member binding {what}"
        )
        assert str(e).startswith(want), (what, str(e))
    done.append("launch_recipe: a member binding other slots is refused by name")
    # the host has one library with a runtime: a second open of its file is another opened library
    # (the check compares opened libraries); a library of another name is a device row
    other = o.Door(backends["second"])
    kernel = Kernel(other, "axpb", 0xA1, N)
    e = raises(ValueError, lambda: member(other, kernel), "launch_recipe: a door of another open")
    assert (
        str(e) == f"launch recipe {key} runs on library cpu; a door of library cpu cannot join it"
    )
    kernel.close()
    other.ctx_free()
    done.append("launch_recipe: a door of another opened library cannot join a family")
    e = raises(
        ValueError,
        lambda: second.launch_recipe_free(key),
        "launch_recipe_free: a door with no member",
    )
    assert str(e) == f"launch recipe {key} has no member on this door", str(e)
    first.launch_recipe_free(key)
    e = raises(
        ValueError, lambda: first.launch_recipe_free(key), "launch_recipe_free: the last gone"
    )
    assert f"launch recipe {key} is not registered" in str(e), str(e)
    x = np.random.default_rng(8).standard_normal(N)
    raises(
        Exception,
        lambda: call(key, [((N,), np.float64)], jnp.asarray(x)),
        "launch_recipe: a number whose last member was freed",
    )
    assert member(second, k2) == key
    second.launch_recipe_free(key)
    done.append("launch_recipe_free: a door frees its own member and the number goes with the last")
    close_all(doors, kernels)


def check_one_function_on_every_device(door, done):
    """One jit function lowers once and its calls on host devices 0, 1, 0 equal the formula.

    It pins what a host family does: its one member serves a call on any host device, the family
    asks no ordinal, and JAX lowers once. It holds before the family existed too, so it is not a
    red-first row of the family; the refusals above are.
    """
    kernel = Kernel(door, "axpb", 0xA1, N)
    door.bind(kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [2.0, 1.0])
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["y"]])
    lowerings = []

    @jax.jit
    def function(v):
        lowerings.append(1)
        return call(number, [((N,), np.float64)], v)[0] + 0.0

    devices = jax.devices("cpu")
    assert len(devices) >= 2, devices
    x = np.random.default_rng(9).standard_normal(N)
    want = 2.0 * x + 1.0
    bound = EPS * (np.abs(2.0 * x) + 1.0)
    for index in (0, 1, 0):
        got = function(jax.device_put(x, devices[index]))
        assert got.devices() == {devices[index]}, (index, got.devices())
        assert (np.abs(np.asarray(got) - want) <= bound).all(), index
    assert len(lowerings) == 1, f"the function lowered {len(lowerings)} times"
    done.append("launch_recipe: one jit function on host devices 0, 1, 0 equals the formula")
    door.launch_recipe_free(number)
    kernel.close()


class DeviceKernel:
    """The device fixture's axpy unit on a card: y = a * x while its vector plane holds zeros."""

    def __init__(self, door, a):
        """Load the unit, make its plan over N samples and bind what the calls do not carry."""
        import test_door

        self.door = door
        self.unit = door.unit_load(test_door.DEVICE_FIXTURE, "axpy", digest(0xC1))
        self.slot = {n: i for i, n in enumerate(door.unit_slot_names(self.unit))}
        self.plan = door.plan_new(self.unit, o.EG_STRUCTURE_DEVICE, o.EG_REDUCE_COMPENSATED, N)
        self.vector = test_door.to_device(door, np.zeros((2, N)))
        door.bind(self.plan, [self.slot["v"]], [self.vector], [self.slot["a"]], [a])

    def member(self, key):
        """Register this card's member under `key`: x in, y out."""
        return self.door.launch_recipe(self.plan, [self.slot["x"]], [self.slot["y"]], key=key)

    def close(self):
        """Free the plan, the vector plane and the unit."""
        self.door.plan_free(self.plan)
        self.door.plane_free(self.vector)
        self.door.unit_free(self.unit)


def device_doors(backends):
    """Return `(doors, why)`: two doors of the cuda library on its cards 0 and 1, or None and the
    reason the rows cannot run here.
    """
    import test_door

    if "cuda" not in backends:
        return None, "no cuda library (no CUDA_LIB)"
    try:
        doors = [o.Door(backends["cuda"], device=k) for k in (0, 1)]
    except (o.NotWritten, o.BadRequest) as refused:
        return None, f"the cuda library has no two cards to open here: {refused}"
    if not os.path.exists(test_door.DEVICE_FIXTURE):
        return None, "no device fixture (binding/build.sh builds it with a CUDA toolkit)"
    return doors, None


def check_device_kinds(doors, backends, key, raises, done):
    """A family holds one kind of context and one library: a host context of the cuda library and
    a door of the cpu library cannot join a family of cards, and a card cannot join a host family.
    """
    kernels = [DeviceKernel(d, 2.0) for d in doors]
    for kernel in kernels:
        assert kernel.member(key) == key
    host = o.Door(backends["cuda"])
    host_kernel = Kernel(host, "axpb", 0xA1, N)
    slots = [host_kernel.slot["x"]], [host_kernel.slot["y"]]
    e = raises(
        ValueError,
        lambda: host.launch_recipe(host_kernel.plan, *slots, key=key),
        "launch_recipe: a host context joining a family of cards",
    )
    assert str(e) == f"launch recipe {key} runs on a device; a door of a host cannot join it", str(
        e
    )
    cpu_door = o.Door(backends["cpu"])
    cpu_kernel = Kernel(cpu_door, "axpb", 0xA1, N)
    e = raises(
        ValueError,
        lambda: cpu_door.launch_recipe(cpu_kernel.plan, *slots, key=key),
        "launch_recipe: a door of another library joining a family of cards",
    )
    assert str(e).startswith(f"launch recipe {key} runs on library cuda; a door of library cpu"), e
    cpu_kernel.close()
    cpu_door.ctx_free()
    host_key = key + 1
    assert host.launch_recipe(host_kernel.plan, *slots, key=host_key) == host_key
    e = raises(
        ValueError,
        lambda: kernels[1].member(host_key),
        "launch_recipe: a card joining a family of a host context",
    )
    assert str(e) == f"launch recipe {host_key} runs on a host; a door of a device cannot join it"
    host.launch_recipe_free(host_key)
    host_kernel.close()
    host.ctx_free()
    done.append("launch_recipe: a family has one kind of context, one library, one member per card")
    return kernels


def check_device_family(backends, done, raises, not_run):
    """A family with a member per card, on the cuda library's cards 0 and 1 (a device machine).

    One jit function runs on each card, in the order 0, 1, 0; freeing one member leaves the family
    answering on the other card; a call on the card whose member was freed is refused naming the
    device.
    """
    doors, why = device_doors(backends)
    if doors is None:
        not_run.append(f"launch_recipe: a family with a member per card: {why}")
        return
    platform = doors[0].ctx_info()["platform"]
    jax.ffi.register_ffi_target(TARGET, o.launch_target(True), platform=platform)
    cards = jax.devices(platform.lower())
    key = (1 << 62) + 11
    kernels = check_device_kinds(doors, backends, key, raises, done)
    x = np.random.default_rng(10).standard_normal(N)
    bound = EPS * (np.abs(2.0 * x) + 1.0)
    function = jax.jit(lambda v: call(key, [((N,), np.float64)], v)[0])
    for index in (0, 1, 0):
        got = function(jax.device_put(x, cards[index]))
        assert got.devices() == {cards[index]}, (index, got.devices())
        assert (np.abs(np.asarray(got) - 2.0 * x) <= bound).all(), index
    done.append("launch_recipe: one jit function on cards 0, 1, 0 runs each card's member")
    doors[0].launch_recipe_free(key)
    got = function(jax.device_put(x, cards[1]))
    assert (np.abs(np.asarray(got) - 2.0 * x) <= bound).all()
    done.append("launch_recipe_free: freeing one member leaves the family answering")
    e = raises(
        Exception,
        lambda: function(jax.device_put(x, cards[0])).block_until_ready(),
        "launch_recipe: a call on a card whose member was freed",
    )
    want = f"launch recipe {key} has no member for device 0: it was prepared for devices 1"
    assert want in str(e), str(e)
    done.append(
        "launch_recipe: a call on a card whose member was freed is refused naming the device"
    )
    jax.ffi.register_ffi_target(MISPLACED, o.launch_target(False), platform=platform)
    misplaced = jax.ffi.ffi_call(MISPLACED, jax.ShapeDtypeStruct((N,), np.float64))
    e = raises(
        Exception,
        lambda: misplaced(jax.device_put(x, cards[1]), recipe=np.int64(key)).block_until_ready(),
        "launch_recipe: a card recipe called by the handler of a host platform",
    )
    assert f"launch recipe {key} runs on a device; a call on a host cannot run it" in str(e), e
    done.append("launch_recipe: a card recipe refuses the handler of a host platform")
    doors[1].launch_recipe_free(key)
    for kernel in kernels:
        kernel.close()


def check_threads(door, done):
    """Row (f): two threads calling one recipe get what each asked for."""
    kernel = Kernel(door, "axpb", 0xA1, N)
    a, b = 3.0, 0.5
    door.bind(kernel.plan, [], [], [kernel.slot["a"], kernel.slot["b"]], [a, b])
    number = door.launch_recipe(kernel.plan, [kernel.slot["x"]], [kernel.slot["y"]])
    shape = [((N,), np.float64)]
    failures = []

    def worker(seed):
        rng = np.random.default_rng(seed)
        for _ in range(200):
            x = rng.standard_normal(N)
            got = np.asarray(call(number, shape, jnp.asarray(x))[0])
            if (np.abs(got - (a * x + b)) > EPS * (np.abs(a * x) + abs(b))).any():
                failures.append(seed)
                return

    threads = [threading.Thread(target=worker, args=(seed,)) for seed in (10, 11)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures
    done.append("launch_recipe: two threads calling one recipe 200 times each get their own values")
    door.launch_recipe_free(number)
    kernel.close()


def run(done, raises, not_run, backends):
    """Run every row on a host context of the cpu library; `raises` is the harness's check."""
    door = o.Door(backends["cpu"])
    # the door states the framework's word for its context's arrays; the binding passes it on
    platform = door.ctx_info()["platform"]
    assert platform == "cpu", platform
    jax.ffi.register_ffi_target(TARGET, o.launch_target(False), platform=platform)
    done.append("ctx_info: the platform word of a host context is the door's own")
    # the target is registered for the host: the arrays the rows make, in every thread, are made
    # on a host device, also where jax's default device is a card (the card rows put theirs on each
    # card); a `jax.default_device` block would hold for this thread only
    previous = jax.config.jax_default_device
    jax.config.update("jax_default_device", jax.devices("cpu")[0])
    try:
        check_formula(door, done)
        check_plan_after_call(door, done, raises)
        check_sum(door, done)
        check_state(door, done, raises)
        check_refusals(door, done, raises)
        check_key(door, done, raises)
        check_call_kind(door, done, raises)
        check_family_refusals(backends, done, raises)
        check_one_function_on_every_device(door, done)
        check_device_family(backends, done, raises, not_run)
        check_threads(door, done)
    finally:
        jax.config.update("jax_default_device", previous)
