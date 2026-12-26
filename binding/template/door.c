/* The runtime's C door (eg_door.h) as Python: one Door object per context and one
 * method per door function, named as the function without its eg_ prefix.
 *
 * The binding holds no policy. It converts arguments, calls the function, turns a status and the
 * door's reason text into an exception and keeps a handle's lifetime as the header states it:
 * the caller frees every handle (a context frees what is left), a plane's DLPack tensor belongs
 * to the door once a wrap succeeded, and a forked child may only free the context.
 *
 * A Door is made from an opened backend library (the handle backend_open answers): the door's
 * functions are looked up by name in that library, so this extension links no runtime, and a
 * library that states no runtime (it exports no eg_ function) refuses with NotWritten. The backend
 * must stay open while its Doors and their handles live. The interpreter lock is released during
 * every call that can wait or run work, because the door admits one calling thread per context and
 * a second thread waits for it: were that wait to hold the interpreter lock, the first thread could
 * never take it back for a host node's Python callable or the deleter of a DLPack tensor, which
 * the door runs on the calling thread; both take the lock again (PyGILState_Ensure) for their own
 * span.
 *
 * The converse holds as well: no thread waits for a door lock while it holds the interpreter lock,
 * because the thread that holds the door's lock may be waiting for the interpreter lock (a host
 * node's callable, a deleter). So every call of the door is made without it, the reason of a
 * refusal and the release of a context included, and so is the release of a tensor the door
 * exported: the consumer calls its deleter with the interpreter lock held (a NumPy array dropped),
 * and the tensor handed out here carries a deleter of this file that lets go of it first. The
 * door's own rule, that it never runs a deleter under its lock, is stated at its lock. */
#include "module.h"

#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
#include "plugin/dlpack.h"
/* the vendored C header of XLA's foreign-function handlers, found by its place beside the template:
 * no build step has to name its folder */
#include "../vendor/xla_ffi/xla/ffi/api/c_api.h"
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The status of a door call made with the interpreter lock released (see the head of this file).
 * The arguments are plain C values: nothing in a call expression may touch a Python object. */
#define WITHOUT_GIL(call)                                                                          \
    ({                                                                                             \
        eg_status status_;                                                                         \
        Py_BEGIN_ALLOW_THREADS status_ = (call);                                                   \
        Py_END_ALLOW_THREADS status_;                                                              \
    })

/* A function taking keywords, as the method table wants it. */
#define KEYWORD_CALL(f) ((PyCFunction)(void (*)(void))(f))

/* Every function of eg_door.h, once: the check of the generator counts them against the header. */
#define DOOR_CALLS(X)                                                                              \
    X(eg_library_info)                                                                             \
    X(eg_ctx_new)                                                                                  \
    X(eg_ctx_free)                                                                                 \
    X(eg_error)                                                                                    \
    X(eg_ctx_info)                                                                                 \
    X(eg_host_threads)                                                                             \
    X(eg_unit_load)                                                                                \
    X(eg_unit_free)                                                                                \
    X(eg_unit_made_slots)                                                                          \
    X(eg_unit_slot_names)                                                                          \
    X(eg_plane_wrap)                                                                               \
    X(eg_plane_free)                                                                               \
    X(eg_plan_new)                                                                                 \
    X(eg_plan_free)                                                                                \
    X(eg_bind)                                                                                     \
    X(eg_plan_unbind)                                                                              \
    X(eg_clear)                                                                                    \
    X(eg_set_count)                                                                                \
    X(eg_launch)                                                                                   \
    X(eg_launch_block)                                                                             \
    X(eg_plan_partitions)                                                                          \
    X(eg_plan_tiles)                                                                               \
    X(eg_plan_device_capacity)                                                                     \
    X(eg_runner_new)                                                                               \
    X(eg_runner_free)                                                                              \
    X(eg_run)                                                                                      \
    X(eg_run_events)                                                                               \
    X(eg_runner_graph)                                                                             \
    X(eg_reverse)                                                                                  \
    X(eg_reduce)                                                                                   \
    X(eg_scan)                                                                                     \
    X(eg_compact)                                                                                  \
    X(eg_order_by_key)                                                                             \
    X(eg_reorder)                                                                                  \
    X(eg_copy)                                                                                     \
    X(eg_record_begin)                                                                             \
    X(eg_record_abort)                                                                             \
    X(eg_record_cond_begin)                                                                        \
    X(eg_record_cond_arm)                                                                          \
    X(eg_record_cond_end)                                                                          \
    X(eg_record_fork_begin)                                                                        \
    X(eg_record_fork_branch)                                                                       \
    X(eg_record_fork_end)                                                                          \
    X(eg_record_wait)                                                                              \
    X(eg_record_end)                                                                               \
    X(eg_record_child_graph)                                                                       \
    X(eg_graph_launch)                                                                             \
    X(eg_graph_reverse)                                                                            \
    X(eg_graph_describe)                                                                           \
    X(eg_graph_member_nodes)                                                                       \
    X(eg_graph_node_toggleable)                                                                    \
    X(eg_graph_node_enabled)                                                                       \
    X(eg_graph_node_enable)                                                                        \
    X(eg_graph_host_table)                                                                         \
    X(eg_graph_driver_graph)                                                                       \
    X(eg_graph_free)                                                                               \
    X(eg_device_count)                                                                             \
    X(eg_device_props)                                                                             \
    X(eg_stream_use)                                                                               \
    X(eg_stream_new)                                                                               \
    X(eg_stream_free)                                                                              \
    X(eg_stream_sync)                                                                              \
    X(eg_stream_blocked)                                                                           \
    X(eg_event_new)                                                                                \
    X(eg_event_free)                                                                               \
    X(eg_event_record)                                                                             \
    X(eg_event_wait)                                                                               \
    X(eg_event_elapsed)                                                                            \
    X(eg_sync)                                                                                     \
    X(eg_plane_new)                                                                                \
    X(eg_plane_dlpack)                                                                             \
    X(eg_emulated_layout)                                                                          \
    X(eg_emulated_pack)                                                                            \
    X(eg_emulated_unpack)                                                                          \
    X(eg_emulated_pack_scalar)                                                                     \
    X(eg_plan_entry_figures)                                                                       \
    X(eg_plan_counters)                                                                            \
    X(eg_runner_reset)                                                                             \
    X(eg_runner_figures)                                                                           \
    X(eg_fft_new)                                                                                  \
    X(eg_fft_run)                                                                                  \
    X(eg_fft_free)                                                                                 \
    X(eg_gemm_new)                                                                                 \
    X(eg_gemm_run)                                                                                 \
    X(eg_gemm_free)                                                                                \
    X(eg_host_node_new)                                                                            \
    X(eg_host_node_free)                                                                           \
    X(eg_host_call)

/* The door's functions of one opened library, typed by their declarations in the header. */
typedef struct {
#define X(name) __typeof__(&name) name;
    DOOR_CALLS(X)
#undef X
} DoorFunctions;

/* An opened backend library, what backend_open answers: the one owner of the library record, so a
 * caller can neither forge one from an integer nor use one after backend_close. */
typedef struct {
    PyObject_HEAD _Atomic(ob_backend*) lib; /* NULL once closed */
    /* What runs code of the library or holds an address in it: each live Door, each DLPack export
     * a Door handed out (until the binding's deleter has run the library's) and each call made with
     * the interpreter lock released (aerie_backend_enter). The gate of its closing, as the recipes
     * are of a context's: COUNT_CLOSED once closed, so a hold and a close are each one
     * compare-exchange and of the two one is refused; no code of an unloaded library runs. */
    _Atomic Py_ssize_t holders;
    /* the backend's name, its manifest's: the loader's copy, valid for the process (ob_name) */
    const char* name;
    /* the word a user reads for the name, the loader's copy (ob_shown) */
    const char* shown;
} Backend;

static PyTypeObject* backend_type = NULL;

/* A list of counted references to host nodes' callables and to child graphs' owners (see the
 * rules at Handle). */
typedef struct {
    PyObject** v;
    Py_ssize_t n;
} Keeps;

typedef struct {
    PyObject_HEAD DoorFunctions fn;
    Backend* backend; /* strong reference: the library the functions of `fn` live in */
    /* The device of the context, which never changes: read once, when the context is made. */
    int32_t device;
    /* NULL once the context is freed. Atomic: a call reads it on its own thread while ctx_free may
     * run on another; the count below orders the two. */
    _Atomic(eg_ctx*) ctx;
    /* The calls using ctx (door_ready takes one, the method's return gives it back): ctx_free
     * closes the count, which only succeeds at zero, before it takes the context away, so a call
     * that is ready keeps a live context until it returns. COUNT_CLOSED once freed. */
    _Atomic Py_ssize_t ctx_users;
    /* Held by the foreign-function handler from adopting a stream to putting the door's own back:
     * the stream scope and a plan's bindings belong to the context, so two calls must not
     * interleave on it. */
    pthread_mutex_t launch_lock;
    /* launch recipes registered on this Door; the context is not freed under them. Atomic: recipes
     * are made and freed from any thread, and the free methods read the count. */
    _Atomic Py_ssize_t recipes;
    /* The exception a host node's Python callable raised, kept for the FAULT the door answers for
     * it; NULL when none is kept. The door runs calls on one context
     * one at a time but not the code between a call's callback and the raise that follows it, so
     * another thread's failing call can reach the stash in between: kept_lock guards the pointer,
     * and kept_thread names the thread whose call stored them, which alone takes them
     * back. */
    pthread_mutex_t kept_lock;
    unsigned long kept_thread;
    PyObject* kept;
    /* The callables of the host nodes the open recording has called, and the owners of the child
     * graphs it has recorded, counted: the recording is one of the things through which the door
     * can run a node, and the graph it ends in takes them over. Dropped at record_begin,
     * record_abort, a record_end that FAULTs, ctx_free and the Door's end, each after the door's
     * call that ends its use. */
    Keeps recorded;
    int recording;
    /* The thread that began the open recording: only it adds to the recording, ends it or aborts
     * it (recording_owned), so a keep and its node always land in the same recording. */
    unsigned long recording_thread;
    /* The object whose critical section guards the Door's Python-side records (the open
     * recording). Its own object, not the Door. */
    PyObject* records;
} Door;

struct HostNode;

typedef enum {
    KIND_UNIT,
    KIND_PLANE,
    KIND_PLAN,
    KIND_RUNNER,
    KIND_GRAPH,
    KIND_FFT,
    KIND_GEMM,
    KIND_HOST_NODE,
    KIND_EVENT,
    KIND_STREAM /* ptr is a malloc'd uint64_t: the door's stream word, which may be any value */
} Kind;
static const char* const kind_names[]
    = { "unit", "plane", "plan", "runner", "graph", "fft", "gemm", "host_node", "event", "stream" };

/* A handle the door made, with the Door that made it; ptr is NULL once the handle is freed.
 *
 * Threads: on a free-threaded interpreter two calls can reach one handle at once, so the two fields
 * a free changes, ptr and node, are atomic and every access to them is an atomic load, store or
 * exchange. The invariant: the door's pointer leaves the handle through ONE exchange, in
 * handle_free, so a handle is released once however many threads free it, and the loser is refused
 * as freed. The count `users` orders every use of the pointer against the free: each call that
 * reads it takes the count first (handle_ptr, given back when the method returns) and so does each
 * launch recipe of a plan (until the recipe is dropped), and the free closes the count, which only
 * succeeds at zero, before it takes the pointer away. So a pointer read after the count is taken
 * stays live until the count is given back: a thread that frees a handle another thread's call is
 * using is refused by name, and a call that starts after the free is refused as freed. A handle
 * nobody frees is freed at its collection, through the same gate.
 *
 * THE RULE for a host node's callables: they belong to whoever can still make the door run them.
 * The callables of a node are one Python object (Callables) that the door reaches only through a
 * weak reference, and every handle through which the door can run the node (the node's own handle,
 * a graph that recorded it, a runner or a runner's graph over such a graph) holds a counted
 * reference to it in `keeps`, which the traverse shows to the garbage collector. So the collector
 * frees a cycle through a node's callables exactly when nothing can start a run of it, and a call
 * the door makes takes its own reference through the weak one (callables_hold) and gets none when
 * the collector has already judged them garbage: it is then refused by name.
 *
 * The owners of a child graph (the objects that hold a graph another library captured, its reverse,
 * and the memory they were captured over) follow the same rule through the same lists: the open
 * recording keeps each with a counted reference from its record_child_graph call, the graph the
 * recording ends in takes the list over in `keeps`, and the reference is dropped once, by
 * keeps_drop when the recording ends without a graph, or with the graph handle at its collection,
 * after the door has freed the graph, on whichever thread drops the handle. */
typedef struct {
    PyObject_HEAD Door* door;
    _Atomic(void*) ptr;
    Kind kind;
    _Atomic Py_ssize_t
        users; /* calls using ptr and launch recipes running the plan; COUNT_CLOSED once freed */
    _Atomic(struct HostNode*) node; /* a host node handle: the node's callables */
    PyObject** keeps;   /* the callables of the nodes the door can run through this handle and the
                           owners of its child graphs (counted) */
    Py_ssize_t n_keeps; /* fixed once the handle is returned: set while it is made, read after */
} Handle;

static PyTypeObject* handle_type = NULL;

static PyObject* callables_hold(struct HostNode* node);
static int keeps_add(Keeps* k, PyObject* callables);
static int keeps_copy(Keeps* to, const Handle* from);
static void keeps_drop(Keeps* k);
/* NotWritten, BadRequest, Fault: the module's classes, indexed by status - 1. */
static PyObject* door_errors[3];

/* The name a consumed capsule takes (the DLPack rule), so its producer does not free the tensor. */
static const char DLPACK_USED[] = "used_dltensor_versioned";
static const char DLPACK_NAME[] = "dltensor_versioned";
static const char DLPACK_LEGACY[]
    = "dltensor"; /* the capsule of a producer from before DLPack 1.0 */
static const char DLPACK_LEGACY_USED[] = "used_dltensor";

/* ---- statuses ------------------------------------------------------------------------------ */

/* The reason the door stored for this thread's last refusal, as NUL-terminated memory the caller
 * frees with free; NULL when none is stored. The memory is raw because the
 * foreign-function handler asks without the interpreter lock. */
static char* door_reason(Door* d)
{
    size_t len = 0;
    if (d->fn.eg_error(d->ctx, NULL, 0, &len) != EG_OK || len == 0)
        return NULL;
    char* text = malloc(len + 1);
    if (text && d->fn.eg_error(d->ctx, text, len + 1, &len) != EG_OK) {
        free(text);
        text = NULL;
    }
    return text;
}

/* Takes back the exception this thread's failed host node stored on `d`: NULL when there is none,
 * or when the stash holds another thread's. The caller owns the reference. */
static PyObject* kept_take(Door* d)
{
    PyObject* exception = NULL;
    pthread_mutex_lock(&d->kept_lock);
    if (d->kept && d->kept_thread == PyThread_get_thread_ident()) {
        exception = d->kept;
        d->kept   = NULL;
    }
    pthread_mutex_unlock(&d->kept_lock);
    return exception;
}

/* Stores the exception being handled by this thread's failed host node on `d`, replacing what was
 * stored. The old reference is dropped after the lock is released: dropping it may run code. */
static void kept_store(Door* d)
{
    PyObject* exception = PyErr_GetRaisedException();
    pthread_mutex_lock(&d->kept_lock);
    PyObject* old  = d->kept;
    d->kept        = exception;
    d->kept_thread = PyThread_get_thread_ident();
    pthread_mutex_unlock(&d->kept_lock);
    Py_XDECREF(old);
}

/* Raises the exception of a non-OK status, carrying the reason the door stored in the context
 * (or, for the FAULT of a failed host node, the exception its callable raised). */
static void door_raise(Door* d, eg_status st)
{
    PyObject* exception = kept_take(d);
    if (st == EG_FAULT && exception) {
        /* the FAULT is a host node's callable failing: the caller gets the callable's own exception
         */
        PyErr_SetRaisedException(exception);
        return;
    }
    Py_XDECREF(exception);
    PyThreadState* saved = PyEval_SaveThread();
    char* text           = door_reason(d);
    PyEval_RestoreThread(saved);
    if (st >= EG_NOT_WRITTEN && st <= EG_FAULT)
        PyErr_SetString(door_errors[st - 1], text ? text : "the door stored no reason");
    else
        PyErr_Format(PyExc_RuntimeError, "door status %d: %s", (int)st, text ? text : "");
    free(text);
}

/* 0 when the status is OK; else -1 with the exception set. */
static int door_check(Door* d, eg_status st)
{
    if (st == EG_OK)
        return 0;
    door_raise(d, st);
    return -1;
}

static int use_take(PyObject* holder, _Atomic Py_ssize_t* count);

/* Takes a use of the Door's context for the method in progress (given back when it returns): 1,
 * or 0 with "the context is freed" (or the memory error) raised. */
static int door_ready(Door* d)
{
    int taken = use_take((PyObject*)d, &d->ctx_users);
    if (taken == 0)
        PyErr_SetString(PyExc_ValueError, "the context is freed");
    return taken == 1;
}

/* Frees the context of the door, once: the library stays open until its last context is freed.
 * The caller has closed the context's count, or holds the last reference to the Door. */
static void door_free_context(Door* d)
{
    eg_ctx* ctx = atomic_exchange(&d->ctx, NULL);
    if (ctx)
        (void)WITHOUT_GIL(d->fn.eg_ctx_free(ctx));
}

/* ---- handles ------------------------------------------------------------------------------- */

/* The handle of a pointer of the door, with `keeps` (filled before the collector can see the
 * handle, so no thread traverses a list that is being grown); NULL with the memory error raised,
 * `ptr` and `keeps` left to the caller. */
static PyObject* handle_alloc(Door* d, Kind kind, void* ptr, Keeps keeps)
{
    Handle* h = (Handle*)PyType_GenericAlloc(handle_type, 0);
    if (!h)
        return NULL;
    Py_INCREF((PyObject*)d);
    h->door = d;
    atomic_store(&h->ptr, ptr);
    h->kind    = kind;
    h->keeps   = keeps.v;
    h->n_keeps = keeps.n;
    return (PyObject*)h;
}

static eg_status handle_release(Door* d, Kind kind, void* ptr);

/* The handle of a pointer of the door through which it can run host nodes or child graphs. It takes
 * over `ptr` and `keeps` (the callables and owners it keeps), also when it fails: the door then
 * frees the pointer first, and the keeps drop after it, so nothing the door still holds loses its
 * owner. */
static PyObject* handle_make_keeping(Door* d, Kind kind, void* ptr, Keeps keeps)
{
    PyObject* h = handle_alloc(d, kind, ptr, keeps);
    if (!h) {
        PyObject* raised = PyErr_GetRaisedException();
        (void)handle_release(d, kind, ptr);
        keeps_drop(&keeps);
        PyErr_SetRaisedException(raised);
    }
    return h;
}

/* The handle of a pointer that runs no host node (check 9 refuses a graph, a runner or a host
 * node made here); `ptr` is left to the caller when it fails. */
static PyObject* handle_make(Door* d, Kind kind, void* ptr)
{
    return handle_alloc(d, kind, ptr, (Keeps){ NULL, 0 });
}

/* The refusal of a handle of another context or a freed one, in the door's own words for the
 * same refusal (BadRequest), so a caller reads one sentence whichever side refused. */
static void handle_refuse_dead(Kind kind)
{
    PyErr_Format(door_errors[EG_BAD_REQUEST - 1], "%s: freed by the caller", kind_names[kind]);
}

static int handle_use(Handle* h);

/* The handle `o` as a handle of the kind and of this Door; else NULL with a TypeError (no handle of
 * the kind) or BadRequest (another context's). */
static Handle* handle_of(Door* d, PyObject* o, Kind kind)
{
    if (!PyObject_TypeCheck(o, handle_type) || ((Handle*)o)->kind != kind) {
        PyErr_Format(PyExc_TypeError, "expected a %s handle", kind_names[kind]);
        return NULL;
    }
    if (((Handle*)o)->door != d) {
        PyErr_Format(door_errors[EG_BAD_REQUEST - 1], "%s is not a live handle of this context",
            kind_names[kind]);
        return NULL;
    }
    return (Handle*)o;
}

/* The door pointer of a live handle of the kind and of this Door, in use by this call until the
 * method returns (see the uses below); else -1 with a TypeError (no handle of the kind) or
 * BadRequest (another context's, or freed). */
static int handle_ptr(Door* d, PyObject* o, Kind kind, void** ptr)
{
    Handle* h = handle_of(d, o, kind);
    if (!h)
        return -1;
    /* the use first: once it is counted no free takes the pointer away */
    if (handle_use(h) < 0)
        return -1;
    void* live = atomic_load(&h->ptr);
    if (!live) {
        handle_refuse_dead(kind);
        return -1;
    }
    *ptr = live;
    return 0;
}

/* As handle_ptr, with None giving NULL (the door's optional handles). */
static int handle_ptr_or_none(Door* d, PyObject* o, Kind kind, void** ptr)
{
    if (o == NULL || o == Py_None) {
        *ptr = NULL;
        return 0;
    }
    return handle_ptr(d, o, kind, ptr);
}

/* Calls the door's free of the kind (every free is NULL-safe and answers OK). */
static eg_status handle_release(Door* d, Kind kind, void* ptr)
{
    switch (kind) {
    case KIND_UNIT:
        return WITHOUT_GIL(d->fn.eg_unit_free(d->ctx, ptr));
    case KIND_PLANE:
        return WITHOUT_GIL(d->fn.eg_plane_free(d->ctx, ptr));
    case KIND_PLAN:
        return WITHOUT_GIL(d->fn.eg_plan_free(d->ctx, ptr));
    case KIND_RUNNER:
        return WITHOUT_GIL(d->fn.eg_runner_free(d->ctx, ptr));
    case KIND_GRAPH:
        return WITHOUT_GIL(d->fn.eg_graph_free(d->ctx, ptr));
    case KIND_FFT:
        return WITHOUT_GIL(d->fn.eg_fft_free(d->ctx, ptr));
    case KIND_HOST_NODE:
        return WITHOUT_GIL(d->fn.eg_host_node_free(d->ctx, ptr));
    case KIND_EVENT:
        return WITHOUT_GIL(d->fn.eg_event_free(d->ctx, ptr));
    case KIND_STREAM: {
        eg_status st = WITHOUT_GIL(d->fn.eg_stream_free(d->ctx, *(uint64_t*)ptr));
        if (st == EG_OK)
            free(ptr);
        return st;
    }
    default:
        return WITHOUT_GIL(d->fn.eg_gemm_free(d->ctx, ptr));
    }
}

/* The count of launch recipes a Door or a plan serves is also the gate of its release: the count
 * is -1 once the Door's context or the plan has been closed to new recipes. Taking a recipe and
 * closing are each one compare-exchange on the count, so a recipe is never created on a plan that
 * a thread is freeing, and a plan or context that serves a recipe is never freed: of the two
 * threads, one is refused. */
#define COUNT_CLOSED (-1)

/* Counts one more on `count`: 1, or 0 when it is closed (nothing raised). */
static int count_hold(_Atomic Py_ssize_t* count)
{
    Py_ssize_t seen = atomic_load(count);
    while (seen != COUNT_CLOSED) {
        if (atomic_compare_exchange_weak(count, &seen, seen + 1))
            return 1;
    }
    return 0;
}

/* Counts one more recipe on `count`; 0 with the refusal raised when it is closed. */
static int count_take(_Atomic Py_ssize_t* count, const char* what)
{
    if (count_hold(count))
        return 1;
    PyErr_Format(PyExc_ValueError, "the %s is freed; no launch recipe can use it", what);
    return 0;
}

/* Closes `count` to new recipes when it holds none, or when it is closed already (a second free of
 * a context is accepted); 0 when a recipe is served. */
static int count_close(_Atomic Py_ssize_t* count)
{
    Py_ssize_t none = 0;
    return atomic_compare_exchange_strong(count, &none, COUNT_CLOSED) || none == COUNT_CLOSED;
}

/* Counts one more holder of an open backend: 0, or -1 with "the backend is closed" raised. */
static int backend_hold(Backend* b)
{
    if (count_hold(&b->holders))
        return 0;
    PyErr_SetString(PyExc_ValueError, "the backend is closed");
    return -1;
}

static void backend_unhold(Backend* b)
{
    atomic_fetch_sub(&b->holders, 1);
}

/* ---- uses of handles by the call in progress ----------------------------------------------- */

/* The uses this thread's door method in progress has taken, each a count it holds one on (a
 * handle's or the Door's context's), given back when the method returns (USES_WRAP).
 * Thread-local: a method's uses are its own thread's, and a host node's callable that calls the
 * door again on the same thread nests its uses above the caller's mark. The first slots are
 * inline, so a call allocates nothing; the overflow is freed when the outermost method returns.
 * Each entry holds a strong reference to the count's holder: the holder outlives its use. */
typedef struct {
    PyObject* holder;
    _Atomic Py_ssize_t* count;
} Use;
#define USES_INLINE 64
static _Thread_local Use uses_inline[USES_INLINE];
static _Thread_local Use* uses_heap;
static _Thread_local size_t uses_count, uses_cap;

static Use* uses_slot(size_t at)
{
    return at < USES_INLINE ? &uses_inline[at] : &uses_heap[at - USES_INLINE];
}

/* Takes a use on `count`, held by `holder`, for the method in progress: 1; 0 when the count is
 * closed (nothing raised); -1 with the memory error raised. */
static int use_take(PyObject* holder, _Atomic Py_ssize_t* count)
{
    if (uses_count >= USES_INLINE && uses_count - USES_INLINE == uses_cap) {
        size_t cap = uses_cap ? 2 * uses_cap : USES_INLINE;
        Use* grown = realloc(uses_heap, cap * sizeof *grown);
        if (!grown) {
            PyErr_NoMemory();
            return -1;
        }
        uses_heap = grown;
        uses_cap  = cap;
    }
    if (!count_hold(count))
        return 0;
    *uses_slot(uses_count++) = (Use){ Py_NewRef(holder), count };
    return 1;
}

/* Takes a use of `h` for the method in progress: 0, or -1 with the dead handle refused (a free
 * closed its count) or the memory error raised. */
static int handle_use(Handle* h)
{
    int taken = use_take((PyObject*)h, &h->users);
    if (taken == 0)
        handle_refuse_dead(h->kind);
    return taken == 1 ? 0 : -1;
}

/* Gives back the uses taken since `mark`. */
static void uses_release(size_t mark)
{
    while (uses_count > mark) {
        Use* use = uses_slot(--uses_count);
        atomic_fetch_sub(use->count, 1);
        Py_DECREF(use->holder);
    }
    if (uses_count == 0 && uses_heap) {
        free(uses_heap);
        uses_heap = NULL;
        uses_cap  = 0;
    }
}

/* Closes a live handle to every use and takes its pointer away; the caller releases it through the
 * door. NULL with the refusal raised when a call or a recipe uses it, or a free took it first. */
static void* handle_close(Handle* h)
{
    if (!count_close(&h->users)) {
        PyErr_Format(PyExc_ValueError,
            "the %s is in use by a call or a launch recipe; free the recipe first or wait for the "
            "call to return",
            kind_names[h->kind]);
        return NULL;
    }
    /* the one exchange that takes the pointer away: of two threads that free the handle, one gets
     * it */
    void* ptr = atomic_exchange(&h->ptr, NULL);
    if (!ptr)
        handle_refuse_dead(h->kind);
    return ptr;
}

/* The free methods: free(handle) releases it; a second free of the same handle is refused. */
static PyObject* handle_free(PyObject* self, PyObject* args, Kind kind)
{
    Door* d = (Door*)self;
    PyObject* o;
    Handle* h;
    void* ptr;
    if (!PyArg_ParseTuple(args, "O", &o) || !door_ready(d) || !(h = handle_of(d, o, kind))
        || !(ptr = handle_close(h)))
        return NULL;
    if (door_check(d, handle_release(d, kind, ptr)) < 0) {
        /* the release was refused: the handle lives on */
        atomic_store(&h->ptr, ptr);
        atomic_store(&h->users, 0);
        return NULL;
    }
    atomic_store(&h->node, NULL);
    Py_RETURN_NONE;
}

static PyObject* m_unit_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_UNIT);
}

static PyObject* m_plane_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_PLANE);
}

static PyObject* m_plan_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_PLAN);
}

static PyObject* m_runner_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_RUNNER);
}

static PyObject* m_graph_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_GRAPH);
}

static PyObject* m_host_node_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_HOST_NODE);
}

/* ---- argument conversion ------------------------------------------------------------------- */

/* The four checked conversions, the only places a Python integer becomes a C integer: each refuses
 * a value outside its member's range with a ValueError naming the argument, so no value is cut to a
 * narrower width (check 7 of the generator refuses any other integer read of the API here).
 * Each answers 0, or -1 with the refusal raised. */
static int arg_i64(PyObject* o, const char* name, int64_t* out)
{
    /* an int, or any object that states its integer value (__index__, as a NumPy integer does) */
    PyObject* number = PyNumber_Index(o);
    if (!number) {
        PyErr_Clear();
        PyObject* type = PyType_GetName(Py_TYPE(o));
        PyErr_Format(PyExc_TypeError, "%s is a %U: an integer is expected", name, type);
        Py_XDECREF(type);
        return -1;
    }
    int overflow    = 0;
    long long value = PyLong_AsLongLongAndOverflow(number, &overflow);
    if (overflow)
        PyErr_Format(PyExc_ValueError, "%s is %S, outside %lld to %lld", name, number,
            (long long)INT64_MIN, (long long)INT64_MAX);
    Py_DECREF(number);
    if (overflow)
        return -1;
    if (value == -1 && PyErr_Occurred())
        return -1;
    *out = value;
    return 0;
}

/* The 64-bit value within [low, high], else the refusal naming the argument. */
static int arg_within(PyObject* o, const char* name, int64_t low, int64_t high, int64_t* out)
{
    if (arg_i64(o, name, out) < 0)
        return -1;
    if (*out < low || *out > high) {
        PyErr_Format(PyExc_ValueError, "%s is %lld, outside %lld to %lld", name, (long long)*out,
            (long long)low, (long long)high);
        return -1;
    }
    return 0;
}

static int arg_i32(PyObject* o, const char* name, int32_t* out)
{
    int64_t value;
    if (arg_within(o, name, INT32_MIN, INT32_MAX, &value) < 0)
        return -1;
    *out = (int32_t)value;
    return 0;
}

static int arg_u32(PyObject* o, const char* name, uint32_t* out)
{
    int64_t value;
    if (arg_within(o, name, 0, UINT32_MAX, &value) < 0)
        return -1;
    *out = (uint32_t)value;
    return 0;
}

/* A count of bytes or elements: never negative. */
static int arg_size(PyObject* o, const char* name, uint64_t* out)
{
    int64_t value;
    if (arg_within(o, name, 0, INT64_MAX, &value) < 0)
        return -1;
    *out = (uint64_t)value;
    return 0;
}

/* A sequence of integers as an array of `width` bytes (4 or 8) each, signed, or unsigned 32-bit
 * words when `words` is set; None or NULL: none. `name` names the sequence in a refusal, an element
 * as name[i]. The array is PyMem memory the caller frees. */
static int seq_numbers(
    PyObject* seq, const char* name, size_t width, int words, void** out, Py_ssize_t* n)
{
    *out = NULL;
    *n   = 0;
    if (seq == NULL || seq == Py_None)
        return 0;
    PyObject* t = PySequence_Tuple(seq);
    if (!t)
        return -1;
    *n               = PyTuple_Size(t);
    unsigned char* v = PyMem_Malloc((size_t)(*n ? *n : 1) * width);
    if (!v) {
        Py_DECREF(t);
        PyErr_NoMemory();
        return -1;
    }
    for (Py_ssize_t i = 0; i < *n; i++) {
        char element[64];
        snprintf(element, sizeof element, "%s[%zd]", name, i);
        if (words) {
            uint32_t word;
            if (arg_u32(PyTuple_GetItem(t, i), element, &word) < 0)
                goto fail;
            memcpy(v + (size_t)i * width, &word, width);
        } else if (width == sizeof(int32_t)) {
            int32_t narrow;
            if (arg_i32(PyTuple_GetItem(t, i), element, &narrow) < 0)
                goto fail;
            memcpy(v + (size_t)i * width, &narrow, width);
        } else {
            int64_t wide;
            if (arg_i64(PyTuple_GetItem(t, i), element, &wide) < 0)
                goto fail;
            memcpy(v + (size_t)i * width, &wide, width);
        }
    }
    Py_DECREF(t);
    *out = v;
    return 0;
fail:
    Py_DECREF(t);
    PyMem_Free(v);
    return -1;
}

/* A sequence of signed integers of `width` bytes (4 or 8) each, as seq_numbers reads it. */
static int seq_ints(PyObject* seq, const char* name, size_t width, void** out, Py_ssize_t* n)
{
    return seq_numbers(seq, name, width, 0, out, n);
}

/* A sequence of unsigned 32-bit words (an access or a role per element), as seq_numbers reads it.
 */
static int seq_words(PyObject* seq, const char* name, void** out, Py_ssize_t* n)
{
    return seq_numbers(seq, name, sizeof(uint32_t), 1, out, n);
}

/* A sequence of live handles of the kind as an array of door pointers (PyMem memory). */
static int seq_handles(Door* d, PyObject* seq, Kind kind, void*** out, Py_ssize_t* n)
{
    *out = NULL;
    *n   = 0;
    if (seq == NULL || seq == Py_None)
        return 0;
    PyObject* t = PySequence_Tuple(seq);
    if (!t)
        return -1;
    *n       = PyTuple_Size(t);
    void** v = PyMem_Malloc((size_t)(*n ? *n : 1) * sizeof(void*));
    if (!v) {
        Py_DECREF(t);
        PyErr_NoMemory();
        return -1;
    }
    for (Py_ssize_t i = 0; i < *n; i++) {
        PyObject* item = PyTuple_GetItem(t, i);
        if (handle_ptr(d, item, kind, &v[i]) < 0) {
            Py_DECREF(t);
            PyMem_Free(v);
            return -1;
        }
    }
    Py_DECREF(t);
    *out = v;
    return 0;
}


/* The arrays behind an eg_bind_desc, and the desc over them. */
typedef struct {
    struct eg_bind_desc desc;
    void* plane_slots;
    void** planes;
    void* uniform_slots;
    eg_value_kind* uniform_kinds;
    eg_value* uniform_values;
} Bind;

static void bind_free(Bind* b)
{
    PyMem_Free(b->plane_slots);
    PyMem_Free(b->planes);
    PyMem_Free(b->uniform_slots);
    PyMem_Free(b->uniform_kinds);
    PyMem_Free(b->uniform_values);
    memset(b, 0, sizeof *b);
}

/* One uniform number as the door takes it: a bool is BOOL, an int INT (refused outside 64 bits), a
 * float REAL. Any other object is refused naming its type; `index` names the uniform. The one
 * place a uniform is converted: the door converts the number to the slot's type or refuses it. */
static int uniform_number(PyObject* item, Py_ssize_t index, eg_value_kind* kind, eg_value* out)
{
    if (PyBool_Check(item)) {
        *kind  = EG_VALUE_BOOL;
        out->i = item == Py_True;
        return 0;
    }
    if (PyLong_Check(item)) {
        char name[48];
        snprintf(name, sizeof name, "uniform value %zd", index);
        int64_t whole;
        if (arg_i64(item, name, &whole) < 0)
            return -1;
        *kind  = EG_VALUE_INT;
        out->i = whole;
        return 0;
    }
    if (PyFloat_Check(item)) {
        *kind  = EG_VALUE_REAL;
        out->r = PyFloat_AsDouble(item);
        return 0;
    }
    PyObject* type = PyType_GetName(Py_TYPE(item));
    PyErr_Format(PyExc_TypeError,
        "uniform value %zd is a %U: a bool, an int or a float is expected", index, type);
    Py_XDECREF(type);
    return -1;
}

/* The uniform numbers as kinds and values; a sequence of `n` numbers (see uniform_number). */
static int bind_uniforms(PyObject* seq, Bind* b, Py_ssize_t n)
{
    if (n == 0)
        return 0;
    PyObject* t = PySequence_Tuple(seq);
    if (!t)
        return -1;
    b->uniform_kinds  = PyMem_Malloc((size_t)n * sizeof *b->uniform_kinds);
    b->uniform_values = PyMem_Malloc((size_t)n * sizeof *b->uniform_values);
    if (!b->uniform_kinds || !b->uniform_values) {
        Py_DECREF(t);
        PyErr_NoMemory();
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        if (uniform_number(PyTuple_GetItem(t, i), i, &b->uniform_kinds[i], &b->uniform_values[i])
            < 0) {
            Py_DECREF(t);
            return -1;
        }
    }
    Py_DECREF(t);
    return 0;
}

/* Fills the desc from sequences of slots, planes, uniform slots and uniform numbers (the last two
 * may be None). Sequences that pair up must have one length. */
static int bind_parse(
    Door* d, Bind* b, PyObject* slots, PyObject* planes, PyObject* uslots, PyObject* uvalues)
{
    Py_ssize_t n_planes, n_slots, n_uslots, n_uvalues = 0;
    memset(b, 0, sizeof *b);
    if (seq_ints(slots, "slots", sizeof(int32_t), &b->plane_slots, &n_slots) < 0
        || seq_handles(d, planes, KIND_PLANE, &b->planes, &n_planes) < 0
        || seq_ints(uslots, "uniform_slots", sizeof(int32_t), &b->uniform_slots, &n_uslots) < 0)
        goto fail;
    if (uvalues != NULL && uvalues != Py_None) {
        n_uvalues = PySequence_Size(uvalues);
        if (n_uvalues < 0)
            goto fail;
    }
    if (n_slots != n_planes || n_uslots != n_uvalues) {
        PyErr_SetString(PyExc_ValueError, "slots and the values they name must have one length");
        goto fail;
    }
    if (bind_uniforms(uvalues, b, n_uvalues) < 0)
        goto fail;
    b->desc.struct_size    = sizeof b->desc;
    b->desc.n_planes       = (int32_t)n_planes;
    b->desc.n_uniforms     = (int32_t)n_uvalues;
    b->desc.plane_slots    = b->plane_slots;
    b->desc.planes         = (eg_plane* const*)b->planes;
    b->desc.uniform_slots  = b->uniform_slots;
    b->desc.uniform_kinds  = b->uniform_kinds;
    b->desc.uniform_values = b->uniform_values;
    return 0;
fail:
    bind_free(b);
    return -1;
}

/* ---- context ------------------------------------------------------------------------------- */

/* The opened library of `backend` (what backend_open answered), or NULL with the refusal raised
 * when it is no backend, is closed, or the library states no runtime. */
static ob_backend* runtime_library(PyObject* backend)
{
    ob_backend* lib;
    if (aerie_backend_lib(backend, &lib) < 0)
        return NULL;
    /* The first function tells a library without a runtime (nothing exported) from a broken one. */
    if (!ob_runtime_symbol(lib, "eg_ctx_new")) {
        PyErr_SetString(door_errors[EG_NOT_WRITTEN - 1],
            "Door: the backend library states no runtime (it exports no eg_ctx_new)");
        return NULL;
    }
    return lib;
}

static PyObject* Door_new(PyTypeObject* type, PyObject* args, PyObject* kw)
{
    static char* names[] = { "backend", "device", NULL };
    PyObject *backend, *device = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|O", names, &backend, &device))
        return NULL;
    ob_backend* lib;
    if (aerie_backend_lib(backend, &lib) < 0)
        return NULL;
    Door* d = (Door*)PyType_GenericAlloc(type, 0);
    if (!d)
        return NULL;
    /* before any refusal: Door_dealloc destroys them */
    pthread_mutex_init(&d->launch_lock, NULL);
    pthread_mutex_init(&d->kept_lock, NULL);
    if (!(d->records = PyObject_CallNoArgs((PyObject*)&PyBaseObject_Type)))
        goto fail;
    /* the Door holds its backend open for as long as it lives: a close is refused meanwhile, so
     * every function looked up below stays mapped */
    if (backend_hold((Backend*)backend) < 0)
        goto fail;
    d->backend = (Backend*)Py_NewRef(backend);
    if (!(lib = runtime_library(backend)))
        goto fail;
#define X(name)                                                                                    \
    d->fn.name = (__typeof__(&name))ob_runtime_symbol(lib, #name);                                 \
    if (!d->fn.name) {                                                                             \
        PyErr_SetString(door_errors[EG_FAULT - 1], "Door: the runtime lacks the function " #name); \
        goto fail;                                                                                 \
    }
    DOOR_CALLS(X)
#undef X
    struct eg_ctx_settings settings
        = { .struct_size = sizeof settings, .abi_major = EG_DOOR_VERSION_MAJOR };
    if (device != Py_None) {
        if (arg_i32(device, "device", &settings.device) < 0)
            goto fail;
        settings.flags = EG_CTX_DEVICE;
    }
    eg_ctx* made = NULL;
    eg_status st = d->fn.eg_ctx_new(&settings, &made);
    atomic_store(&d->ctx, made);
    if (!made) {
        PyErr_SetString(door_errors[EG_FAULT - 1], "the door made no context (out of memory)");
        goto fail;
    }
    if (st != EG_OK) {
        door_raise(d, st);
        goto fail;
    }
    struct eg_ctx_info info = { .struct_size = sizeof info };
    if ((st = d->fn.eg_ctx_info(made, &info)) != EG_OK) {
        door_raise(d, st);
        goto fail;
    }
    d->device = info.device;
    return (PyObject*)d;
fail:
    Py_DECREF((PyObject*)d);
    return NULL;
}

/* A context frees itself, and what is left of its handles, with its Door; in a forked child
 * that frees host memory only, which is the one call the door allows there. A Door never closes
 * the backend library: its handle belongs to the caller of backend_open; the Door's hold on it
 * ends here, after its context is freed. */
/* The Door owns counted references (the callables and owners an open recording keeps), so the
 * collector sees them: a callable or owner that reaches its Door is a cycle it can free. */
static int Door_traverse(PyObject* o, visitproc visit, void* arg)
{
    Door* d = (Door*)o;
    Py_VISIT(Py_TYPE(o));
    for (Py_ssize_t i = 0; i < d->recorded.n; i++)
        Py_VISIT(d->recorded.v[i]);
    return 0;
}

static int Door_clear(PyObject* o)
{
    keeps_drop(&((Door*)o)->recorded);
    return 0;
}

static void Door_dealloc(PyObject* o)
{
    PyObject_GC_UnTrack(o);
    PyTypeObject* t = Py_TYPE(o);
    Door* d         = (Door*)o;
    door_free_context(d);
    if (d->backend) {
        backend_unhold(d->backend);
        Py_DECREF((PyObject*)d->backend);
    }
    pthread_mutex_destroy(&d->launch_lock);
    pthread_mutex_destroy(&d->kept_lock);
    keeps_drop(&d->recorded);
    Py_XDECREF(d->kept);
    Py_XDECREF(d->records);
    ((freefunc)PyType_GetSlot(t, Py_tp_free))(o);
    Py_DECREF((PyObject*)t);
}

static PyObject* m_ctx_free(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, ""))
        return NULL;
    if (!count_close(&d->ctx_users)) {
        PyErr_SetString(
            PyExc_ValueError, "the context is in use by a call; free it after the call returns");
        return NULL;
    }
    if (!count_close(&d->recipes)) {
        /* no call held the context, so none saw it closed but a call racing this refusal */
        atomic_store(&d->ctx_users, 0);
        PyErr_SetString(PyExc_ValueError, "the context serves launch recipes; free them first");
        return NULL;
    }
    /* with a DLPack export outstanding the door only closes the context; the pointer is not used
     * again either way */
    door_free_context(d);
    keeps_drop(&d->recorded);
    d->recording = 0;
    Py_RETURN_NONE;
}

/* The reason of the last refusal: "" when none is stored. */
static PyObject* m_error(PyObject* self, PyObject* args)
{
    Door* d    = (Door*)self;
    size_t len = 0;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_error(d->ctx, NULL, 0, &len))) < 0)
        return NULL;
    char* text = PyMem_Malloc(len + 1);
    if (!text)
        return PyErr_NoMemory();
    PyObject* res = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_error(d->ctx, text, len + 1, &len))) == 0)
        res = PyUnicode_DecodeUTF8(text, (Py_ssize_t)len, "strict");
    PyMem_Free(text);
    return res;
}

/* ctx_info(): the door's eg_ctx_info as a dict, member by member under the struct's own names;
 * `platform` is the array framework's word for the context's arrays, the door's to state.
 * The weight_ members state the class key the dispatch weights were looked up by and the row
 * taken (-1: the built-in row); they are read-only facts of the context. */
static PyObject* m_ctx_info(PyObject* self, PyObject* args)
{
    Door* d                 = (Door*)self;
    struct eg_ctx_info info = { .struct_size = sizeof info };
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_ctx_info(d->ctx, &info))) < 0)
        return NULL;
    return Py_BuildValue("{s:I,s:i,s:K,s:i,s:i,s:L,s:i,s:i,s:i,s:i,s:i,s:s}", "abi_major",
        info.abi_major, "device", info.device, "capabilities",
        (unsigned long long)info.capabilities, "host_threads", info.host_threads, "device_type",
        info.device_type, "stream", (long long)info.stream, "weight_vendor", info.weight_vendor,
        "weight_family", info.weight_family, "weight_model", info.weight_model, "weight_row",
        info.weight_row, "member", info.member, "platform", info.platform);
}

static PyObject* m_host_threads(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    int threads;
    if (!PyArg_ParseTuple(args, "i", &threads) || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_host_threads(d->ctx, threads))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* ---- units and planes ---------------------------------------------------------------------- */

/* unit_load(path, name, digest, deps=()): the unit of that name and 32-byte digest from the
 * library at path; deps are the loaded unit handles its stages name. */
static PyObject* m_unit_load(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "path", "name", "digest", "deps", NULL };
    Door* d              = (Door*)self;
    const char *path, *name, *digest;
    Py_ssize_t digest_len;
    PyObject* odeps = NULL;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "sss#|O", names, &path, &name, &digest, &digest_len, &odeps)
        || !door_ready(d))
        return NULL;
    if (digest_len != EG_DIGEST_BYTES) {
        PyErr_Format(PyExc_ValueError, "a unit digest is %d bytes", EG_DIGEST_BYTES);
        return NULL;
    }
    void** deps;
    Py_ssize_t n_deps;
    if (seq_handles(d, odeps, KIND_UNIT, &deps, &n_deps) < 0)
        return NULL;
    struct eg_unit_ref ref = { .struct_size = sizeof ref, .name = name };
    memcpy(ref.digest, digest, EG_DIGEST_BYTES);
    struct eg_unit_load_desc desc = { .struct_size = sizeof desc,
        .path                                      = path,
        .unit                                      = &ref,
        .deps                                      = (eg_unit* const*)deps,
        .n_deps                                    = (int32_t)n_deps };
    eg_unit* unit                 = NULL;
    PyObject* res                 = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_unit_load(d->ctx, &desc, &unit))) == 0)
        res = handle_make(d, KIND_UNIT, unit);
    PyMem_Free(deps);
    return res;
}

/* unit_made_slots(unit): the slot indices of the unit the library makes, in increasing order, as a
 * tuple of ints. */
static PyObject* m_unit_made_slots(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* ounit;
    void* unit;
    int32_t n = 0;
    if (!PyArg_ParseTuple(args, "O", &ounit) || !door_ready(d)
        || handle_ptr(d, ounit, KIND_UNIT, &unit) < 0
        || door_check(d, WITHOUT_GIL(d->fn.eg_unit_made_slots(d->ctx, unit, 0, NULL, &n))) < 0)
        return NULL;
    int32_t* slots = n > 0 ? PyMem_Malloc((size_t)n * sizeof *slots) : NULL;
    if (n > 0 && !slots)
        return PyErr_NoMemory();
    if (n > 0
        && door_check(d, WITHOUT_GIL(d->fn.eg_unit_made_slots(d->ctx, unit, n, slots, &n))) < 0) {
        PyMem_Free(slots);
        return NULL;
    }
    PyObject* made = PyTuple_New(n);
    for (int32_t i = 0; made && i < n; ++i)
        PyTuple_SetItem(made, i, PyLong_FromLong(slots[i]));
    PyMem_Free(slots);
    return made;
}

/* unit_slot_names(unit): the names of the unit's slots in slot order (the index
 * of a slot in bind and in unit_made_slots), as a tuple of str. */
static PyObject* m_unit_slot_names(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* ounit;
    void* unit;
    int32_t n = 0;
    if (!PyArg_ParseTuple(args, "O", &ounit) || !door_ready(d)
        || handle_ptr(d, ounit, KIND_UNIT, &unit) < 0
        || door_check(d, WITHOUT_GIL(d->fn.eg_unit_slot_names(d->ctx, unit, 0, NULL, &n))) < 0)
        return NULL;
    const char** names = n > 0 ? PyMem_Malloc((size_t)n * sizeof *names) : NULL;
    if (n > 0 && !names)
        return PyErr_NoMemory();
    if (n > 0
        && door_check(d, WITHOUT_GIL(d->fn.eg_unit_slot_names(d->ctx, unit, n, names, &n))) < 0) {
        PyMem_Free(names);
        return NULL;
    }
    PyObject* table = PyTuple_New(n);
    for (int32_t i = 0; table && i < n; ++i)
        PyTuple_SetItem(table, i, PyUnicode_FromString(names[i]));
    PyMem_Free(names);
    return table;
}

/* The array's DLPack capsule (a new reference), asked with max_version (1, 0) and the stream when
 * one is given. A producer from before DLPack 1.0 answers that call with TypeError and is asked
 * once more without max_version; every other error passes through. NULL with a Python error set. */
static PyObject* dlpack_capsule(PyObject* array, PyObject* stream)
{
    PyObject* producer = PyObject_GetAttrString(array, "__dlpack__");
    PyObject* none     = PyTuple_New(0);
    PyObject* options  = PyDict_New();
    PyObject* version  = Py_BuildValue("(ii)", 1, 0);
    PyObject* capsule  = NULL;
    if (producer && none && options && version
        && PyDict_SetItemString(options, "max_version", version) == 0
        && (stream == Py_None || PyDict_SetItemString(options, "stream", stream) == 0)) {
        capsule = PyObject_Call(producer, none, options);
        if (!capsule && PyErr_ExceptionMatches(PyExc_TypeError)) {
            PyErr_Clear();
            if (PyDict_DelItemString(options, "max_version") == 0)
                capsule = PyObject_Call(producer, none, options);
        }
    }
    Py_XDECREF(version);
    Py_XDECREF(options);
    Py_XDECREF(none);
    Py_XDECREF(producer);
    return capsule;
}

/* A legacy tensor presented as a versioned one. It states no flags, so it reads as writable. */
typedef struct {
    struct DLManagedTensorVersioned tensor; /* first: the deleter's argument is the record */
    DLManagedTensor* legacy;
} LegacyRecord;

static void legacy_record_release(struct DLManagedTensorVersioned* tensor)
{
    LegacyRecord* record = (LegacyRecord*)tensor;
    if (record->legacy->deleter)
        record->legacy->deleter(record->legacy);
    free(record);
}

/* One array's tensor as its producer offered it, in either capsule form; `tensor` reads both. */
typedef struct {
    PyObject* capsule;
    struct DLManagedTensorVersioned* tensor;
    LegacyRecord* record; /* the versioned form of a legacy tensor, else NULL */
} Offer;

/* 0 with `offer` filled, else -1 with a Python error set. */
static int offer_open(PyObject* array, PyObject* stream, Offer* offer)
{
    *offer         = (Offer){ NULL, NULL, NULL };
    offer->capsule = dlpack_capsule(array, stream);
    if (!offer->capsule)
        return -1;
    if (PyCapsule_IsValid(offer->capsule, DLPACK_NAME)) {
        offer->tensor = PyCapsule_GetPointer(offer->capsule, DLPACK_NAME);
        return 0;
    }
    if (!PyCapsule_IsValid(offer->capsule, DLPACK_LEGACY)) {
        PyErr_SetString(
            PyExc_TypeError, "the array gave no DLPack capsule (dltensor_versioned or dltensor)");
    } else if (!(offer->record = malloc(sizeof *offer->record))) {
        PyErr_NoMemory();
    } else {
        offer->record->legacy = PyCapsule_GetPointer(offer->capsule, DLPACK_LEGACY);
        offer->record->tensor = (struct DLManagedTensorVersioned){ .version = { 1, 0 },
            .deleter                                                        = legacy_record_release,
            .dl_tensor = offer->record->legacy->dl_tensor };
        offer->tensor         = &offer->record->tensor;
        return 0;
    }
    Py_CLEAR(offer->capsule);
    return -1;
}

/* Ends an offer. `taken`: the door owns the tensor now, so the capsule is marked used and its
 * producer does not free it too; else the capsule keeps it and the producer frees it. */
static void offer_close(Offer* offer, int taken)
{
    if (taken)
        PyCapsule_SetName(offer->capsule, offer->record ? DLPACK_LEGACY_USED : DLPACK_USED);
    else
        free(offer->record);
    Py_DECREF(offer->capsule);
}

/* plane_wrap(array, stream=None): takes the array's DLPack tensor as a plane. */
static PyObject* m_plane_wrap(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "array", "stream", NULL };
    Door* d              = (Door*)self;
    PyObject *array, *stream = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|O", names, &array, &stream) || !door_ready(d))
        return NULL;
    Offer offer;
    if (offer_open(array, stream, &offer) < 0)
        return NULL;
    eg_plane* plane = NULL;
    const int taken
        = door_check(d, WITHOUT_GIL(d->fn.eg_plane_wrap(d->ctx, offer.tensor, &plane))) == 0;
    PyObject* res = taken ? handle_make(d, KIND_PLANE, plane) : NULL;
    offer_close(&offer, taken);
    return res;
}

/* A new tuple of `count` integers read from `values`; NULL with a Python error set. */
static PyObject* tuple_of_int64(const int64_t* values, int32_t count)
{
    PyObject* tuple = PyTuple_New(count);
    for (int32_t i = 0; tuple && i < count; ++i) {
        PyObject* number = PyLong_FromLongLong(values[i]);
        if (!number || PyTuple_SetItem(tuple, i, number) < 0)
            Py_CLEAR(tuple);
    }
    return tuple;
}

/* array_layout(array[, stream]): what the array's DLPack tensor states, without taking it,
 * the array asked to export itself with `stream` when one is given: `data` (the
 * address of the first element: the tensor's pointer plus its byte offset), `shape`,
 * `strides` in elements (None when the array is compact in C order), `dtype` as (code, bits,
 * lanes), `device` as (type, id) and `read_only` (False for a tensor from before DLPack 1.0,
 * which states no flag). The tensor goes back to its producer. */
static PyObject* m_array_layout(PyObject* self, PyObject* args)
{
    (void)self;
    PyObject* array;
    PyObject* stream = Py_None;
    if (!PyArg_ParseTuple(args, "O|O", &array, &stream))
        return NULL;
    Offer offer;
    if (offer_open(array, stream, &offer) < 0)
        return NULL;
    const struct DLManagedTensorVersioned* tensor = offer.tensor;
    const DLTensor* t                             = &tensor->dl_tensor;
    PyObject* shape                               = tuple_of_int64(t->shape, t->ndim);
    PyObject* strides = t->strides ? tuple_of_int64(t->strides, t->ndim) : NULL;
    PyObject* res     = NULL;
    if (shape && (strides || !t->strides))
        res = Py_BuildValue("{s:K,s:O,s:O,s:(iii),s:(ii),s:O}", "data",
            (unsigned long long)((uintptr_t)t->data + t->byte_offset), "shape", shape, "strides",
            strides ? strides : Py_None, "dtype", (int)t->dtype.code, (int)t->dtype.bits,
            (int)t->dtype.lanes, "device", (int)t->device.device_type, (int)t->device.device_id,
            "read_only", tensor->flags & DLPACK_FLAG_BITMASK_READ_ONLY ? Py_True : Py_False);
    Py_XDECREF(strides);
    Py_XDECREF(shape);
    offer_close(&offer, 0);
    return res;
}

/* ---- plans and launches -------------------------------------------------------------------- */

/* plan_new(unit, structure, policy, n_samples, part_base=None, part_count=None, split_evenly=0):
 * the partitions are given by base and count, or the range is split evenly into `split_evenly`
 * parts; not both. */
static PyObject* m_plan_new(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "unit", "structure", "policy", "n_samples", "part_base", "part_count",
        "split_evenly", NULL };
    Door* d              = (Door*)self;
    PyObject *ounit, *obase = NULL, *ocount = NULL;
    int structure, policy;
    long long n_samples, split_evenly = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OiiL|OOL", names, &ounit, &structure, &policy,
            &n_samples, &obase, &ocount, &split_evenly)
        || !door_ready(d))
        return NULL;
    void* unit;
    void *base, *count;
    Py_ssize_t n_base, n_count;
    if (handle_ptr(d, ounit, KIND_UNIT, &unit) < 0)
        return NULL;
    if (seq_ints(obase, "base", sizeof(int64_t), &base, &n_base) < 0)
        return NULL;
    if (seq_ints(ocount, "count", sizeof(int64_t), &count, &n_count) < 0) {
        PyMem_Free(base);
        return NULL;
    }
    PyObject* res = NULL;
    if (n_base != n_count) {
        PyErr_SetString(PyExc_ValueError, "part_base and part_count must have one length");
    } else if (split_evenly != 0 && n_base != 0) {
        PyErr_SetString(
            PyExc_ValueError, "split_evenly and part_base / part_count are two ways to partition");
    } else {
        struct eg_plan_desc desc = { .struct_size = sizeof desc,
            .unit                                 = unit,
            .structure                            = structure,
            .policy                               = policy,
            .n_samples                            = n_samples,
            .flags                                = split_evenly != 0 ? EG_PLAN_SPLIT_EVENLY : 0,
            .n_partitions                         = split_evenly != 0 ? split_evenly : n_base,
            .part_base                            = base,
            .part_count                           = count };
        eg_plan* plan            = NULL;
        if (door_check(d, WITHOUT_GIL(d->fn.eg_plan_new(d->ctx, &desc, &plan))) == 0)
            res = handle_make(d, KIND_PLAN, plan);
    }
    PyMem_Free(base);
    PyMem_Free(count);
    return res;
}

/* bind(plan, plane_slots, planes, uniform_slots=None, uniform_values=None): planes and uniforms by
 * slot; a uniform value is a bool, an int or a float, which the door converts to the slot's dtype
 * or refuses by name. */
static PyObject* m_bind(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[]
        = { "plan", "plane_slots", "planes", "uniform_slots", "uniform_values", NULL };
    Door* d = (Door*)self;
    PyObject *oplan, *slots, *planes, *uslots = NULL, *uvalues = NULL;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "OOO|OO", names, &oplan, &slots, &planes, &uslots, &uvalues)
        || !door_ready(d))
        return NULL;
    void* plan;
    Bind b;
    if (handle_ptr(d, oplan, KIND_PLAN, &plan) < 0
        || bind_parse(d, &b, slots, planes, uslots, uvalues) < 0)
        return NULL;
    int bad = door_check(d, WITHOUT_GIL(d->fn.eg_bind(d->ctx, plan, &b.desc))) < 0;
    bind_free(&b);
    if (bad)
        return NULL;
    Py_RETURN_NONE;
}

/* ---- the arrays of a bind, wrapped and bound in one crossing ------------------------------- */

/* The arrays of one call: the arrays held, the planes made over them (the call's own reference to
 * each), the slots and uniforms they are bound with, the number each states for the sample count,
 * and the place they sit on. */
typedef struct {
    Bind bind;
    PyObject* held;
    Py_ssize_t n;
    int64_t* leads;
    int device_type;
    int device_id;
} ArrayBind;

/* The call's own reference to each plane, dropped: what was bound is held by the plan. */
static void arrays_close(Door* d, ArrayBind* a)
{
    for (Py_ssize_t i = 0; i < a->n && a->bind.planes; ++i)
        if (a->bind.planes[i])
            (void)WITHOUT_GIL(d->fn.eg_plane_free(d->ctx, a->bind.planes[i]));
    bind_free(&a->bind);
    PyMem_Free(a->leads);
    Py_XDECREF(a->held);
    *a = (ArrayBind){ 0 };
}

/* Wraps array `i` once (its export is read once, and its leading extent and place with it); the
 * place of array 0 is the place of the bind. */
static int arrays_wrap_one(Door* d, ArrayBind* a, PyObject* stream, Py_ssize_t i)
{
    Offer offer;
    if (offer_open(PyTuple_GetItem(a->held, i), stream, &offer) < 0)
        return -1;
    const DLTensor* t = &offer.tensor->dl_tensor;
    if (i == 0) {
        a->device_type = (int)t->device.device_type;
        a->device_id   = (int)t->device.device_id;
    } else if ((int)t->device.device_type != a->device_type
        || (int)t->device.device_id != a->device_id) {
        PyErr_Format(PyExc_ValueError,
            "the arrays of a bind sit on one place: array %zd is on (%d, %d), array 0 on (%d, %d)",
            i, (int)t->device.device_type, (int)t->device.device_id, a->device_type, a->device_id);
        offer_close(&offer, 0);
        return -1;
    }
    a->leads[i]     = t->ndim > 0 ? t->shape[0] : -1;
    eg_plane* plane = NULL;
    const int taken
        = door_check(d, WITHOUT_GIL(d->fn.eg_plane_wrap(d->ctx, offer.tensor, &plane))) == 0;
    offer_close(&offer, taken);
    if (!taken)
        return -1;
    a->bind.planes[i] = plane;
    return 0;
}

/* Reads the call's sequences and wraps each array; 0, or -1 with the exception raised and
 * nothing held. `slots` and `arrays` pair up. */
static int arrays_open(Door* d, ArrayBind* a, PyObject* sequences[4], PyObject* stream)
{
    PyObject *slots = sequences[0], *arrays = sequences[1];
    Bind* b = &a->bind;
    Py_ssize_t n_slots, n_uslots, n_uvalues = 0;
    *a      = (ArrayBind){ 0 };
    a->held = PySequence_Tuple(arrays);
    if (!a->held)
        return -1;
    a->n = PyTuple_Size(a->held);
    if (seq_ints(slots, "slots", sizeof(int32_t), &b->plane_slots, &n_slots) < 0
        || seq_ints(sequences[2], "uniform_slots", sizeof(int32_t), &b->uniform_slots, &n_uslots)
            < 0)
        goto fail;
    if (sequences[3] != NULL && sequences[3] != Py_None
        && (n_uvalues = PySequence_Size(sequences[3])) < 0)
        goto fail;
    if (n_slots != a->n || n_uslots != n_uvalues) {
        PyErr_SetString(PyExc_ValueError, "slots and the values they name must have one length");
        goto fail;
    }
    b->planes = PyMem_Calloc((size_t)a->n + 1, sizeof *b->planes);
    a->leads  = PyMem_Calloc((size_t)a->n + 1, sizeof *a->leads);
    if (!b->planes || !a->leads) {
        PyErr_NoMemory();
        goto fail;
    }
    if (bind_uniforms(sequences[3], b, n_uvalues) < 0)
        goto fail;
    for (Py_ssize_t i = 0; i < a->n; ++i)
        if (arrays_wrap_one(d, a, stream, i) < 0)
            goto fail;
    b->desc = (struct eg_bind_desc){ .struct_size = sizeof b->desc,
        .n_planes                                 = (int32_t)a->n,
        .n_uniforms                               = (int32_t)n_uvalues,
        .plane_slots                              = b->plane_slots,
        .planes                                   = (eg_plane* const*)b->planes,
        .uniform_slots                            = b->uniform_slots,
        .uniform_kinds                            = b->uniform_kinds,
        .uniform_values                           = b->uniform_values };
    return 0;
fail:
    arrays_close(d, a);
    return -1;
}

/* The sample count the arrays at `votes` state alike (the leading extent of each); 0 with `count`
 * set, or -1 with a refusal raised when none is named, one is not an array of the bind, or two
 * differ. */
static int arrays_count(const ArrayBind* a, PyObject* votes, int64_t* count)
{
    void* at        = NULL;
    Py_ssize_t m    = 0;
    const char* why = "n_samples is -1: name the arrays that vote on the sample count";
    if (votes == NULL || votes == Py_None) {
        PyErr_SetString(PyExc_ValueError, why);
        return -1;
    }
    if (seq_ints(votes, "votes", sizeof(int32_t), &at, &m) < 0)
        return -1;
    int status = 0;
    if (m == 0) {
        PyErr_SetString(PyExc_ValueError, why);
        status = -1;
    }
    for (Py_ssize_t k = 0; k < m && status == 0; ++k) {
        const int32_t index = ((const int32_t*)at)[k];
        if (index < 0 || index >= a->n) {
            PyErr_Format(PyExc_ValueError, "votes: array %d of %zd", (int)index, a->n);
            status = -1;
        } else if (k == 0) {
            *count = a->leads[index];
        } else if (a->leads[index] != *count) {
            PyErr_Format(PyExc_ValueError,
                "the arrays of a bind state different sample counts: array %d has %lld, array %d "
                "has "
                "%lld",
                (int)((const int32_t*)at)[0], (long long)*count, (int)index,
                (long long)a->leads[index]);
            status = -1;
        }
    }
    PyMem_Free(at);
    return status;
}

/* The plan's sample count: `n_samples` as given, or -1 for the count the arrays at `votes` state
 * (votes beside a given count are refused: they would be ignored). */
static int plan_count(const ArrayBind* a, long long n_samples, PyObject* votes, int64_t* count)
{
    *count = n_samples;
    if (n_samples == -1)
        return arrays_count(a, votes, count);
    if (votes != NULL && votes != Py_None) {
        PyErr_SetString(PyExc_ValueError,
            "votes name the arrays that state the count: give n_samples -1 with them");
        return -1;
    }
    return 0;
}

/* bind_arrays(plan, slots, arrays, uniform_slots=None, uniform_values=None, stream=None): wraps
 * each array once and binds them (and the uniforms) in one crossing; the plan holds the planes.
 * Answers the place the arrays sit on, (device type, device id). */
static PyObject* m_bind_arrays(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[]
        = { "plan", "slots", "arrays", "uniform_slots", "uniform_values", "stream", NULL };
    Door* d = (Door*)self;
    PyObject *oplan, *stream = Py_None, *sequences[4] = { NULL, NULL, NULL, NULL };
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OOO|OOO", names, &oplan, &sequences[0],
            &sequences[1], &sequences[2], &sequences[3], &stream)
        || !door_ready(d))
        return NULL;
    void* plan;
    ArrayBind a;
    PyObject* res = NULL;
    if (handle_ptr(d, oplan, KIND_PLAN, &plan) == 0 && arrays_open(d, &a, sequences, stream) == 0) {
        if (door_check(d, WITHOUT_GIL(d->fn.eg_bind(d->ctx, plan, &a.bind.desc))) == 0)
            res = Py_BuildValue("(ii)", a.device_type, a.device_id);
        arrays_close(d, &a);
    }
    return res;
}

/* plan_bind(unit, structure, policy, n_samples, slots, arrays, uniform_slots=None,
 * uniform_values=None, stream=None, votes=None): a plan over the unit with the arrays bound, in one
 * crossing. `n_samples` is the plan's count, or -1: the count the arrays at `votes` state. Answers
 * (plan, n_samples, device type, device id). */
static PyObject* m_plan_bind(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "unit", "structure", "policy", "n_samples", "slots", "arrays",
        "uniform_slots", "uniform_values", "stream", "votes", NULL };
    Door* d              = (Door*)self;
    PyObject *ounit, *stream = Py_None, *votes = NULL, *sequences[4] = { NULL, NULL, NULL, NULL };
    int structure, policy;
    long long n_samples;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OiiLOO|OOOO", names, &ounit, &structure, &policy,
            &n_samples, &sequences[0], &sequences[1], &sequences[2], &sequences[3], &stream, &votes)
        || !door_ready(d))
        return NULL;
    void* unit;
    ArrayBind a;
    PyObject* res = NULL;
    if (handle_ptr(d, ounit, KIND_UNIT, &unit) < 0 || arrays_open(d, &a, sequences, stream) < 0)
        return NULL;
    int64_t count;
    if (plan_count(&a, n_samples, votes, &count) == 0) {
        eg_plan* plan            = NULL;
        struct eg_plan_desc desc = { .struct_size = sizeof desc,
            .unit                                 = unit,
            .structure                            = structure,
            .policy                               = policy,
            .n_samples                            = count };
        if (door_check(d, WITHOUT_GIL(d->fn.eg_plan_new(d->ctx, &desc, &plan))) == 0) {
            PyObject* handle = NULL;
            if (door_check(d, WITHOUT_GIL(d->fn.eg_bind(d->ctx, plan, &a.bind.desc))) == 0
                && (handle = handle_make(d, KIND_PLAN, plan)) != NULL)
                res = Py_BuildValue("(NLii)", handle, (long long)count, a.device_type, a.device_id);
            if (!handle)
                (void)WITHOUT_GIL(d->fn.eg_plan_free(d->ctx, plan));
        }
    }
    arrays_close(d, &a);
    return res;
}

/* unbind(plan, slots): drops the planes of the named slots; every refusal is the door's. */
static PyObject* m_unbind(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *oplan, *oslots;
    if (!PyArg_ParseTuple(args, "OO", &oplan, &oslots) || !door_ready(d))
        return NULL;
    if (oslots == Py_None) {
        PyErr_SetString(PyExc_TypeError, "unbind: the slots are a sequence of integers, not None");
        return NULL;
    }
    void* plan;
    void* slots;
    Py_ssize_t n;
    if (handle_ptr(d, oplan, KIND_PLAN, &plan) < 0
        || seq_ints(oslots, "slots", sizeof(int32_t), &slots, &n) < 0)
        return NULL;
    int bad = door_check(d, WITHOUT_GIL(d->fn.eg_plan_unbind(d->ctx, plan, (int32_t)n, slots))) < 0;
    PyMem_Free(slots);
    if (bad)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_clear(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *oplan, *oslots;
    if (!PyArg_ParseTuple(args, "OO", &oplan, &oslots) || !door_ready(d))
        return NULL;
    void* plan;
    void* slots;
    Py_ssize_t n;
    if (handle_ptr(d, oplan, KIND_PLAN, &plan) < 0
        || seq_ints(oslots, "slots", sizeof(int32_t), &slots, &n) < 0)
        return NULL;
    int bad = door_check(d, WITHOUT_GIL(d->fn.eg_clear(d->ctx, plan, (int32_t)n, slots))) < 0;
    PyMem_Free(slots);
    if (bad)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_set_count(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    PyObject* ocount;
    uint32_t count;
    void* plan;
    if (!PyArg_ParseTuple(args, "OO", &oplan, &ocount) || arg_u32(ocount, "count", &count) < 0
        || !door_ready(d) || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_set_count(d->ctx, plan, count))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* launch(plan): the host tiles run (0 on a device). */
static PyObject* m_launch(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    void* plan;
    uint64_t tiles = 0;
    if (!PyArg_ParseTuple(args, "O", &oplan) || !door_ready(d)
        || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_launch(d->ctx, plan, &tiles))) < 0)
        return NULL;
    return PyLong_FromUnsignedLongLong(tiles);
}

/* launch_block(plan, block): launch of a device plan with `block` threads per block for this launch
 * only; the host tiles run (0 on a device). */
static PyObject* m_launch_block(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    void* plan;
    PyObject* oblock;
    uint32_t block;
    uint64_t tiles = 0;
    if (!PyArg_ParseTuple(args, "OO", &oplan, &oblock) || arg_u32(oblock, "block", &block) < 0
        || !door_ready(d) || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_launch_block(d->ctx, plan, block, &tiles))) < 0)
        return NULL;
    return PyLong_FromUnsignedLongLong(tiles);
}

/* plan_partitions(plan): the plan's partitions as a tuple of (base, count) pairs. */
static PyObject* m_plan_partitions(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    void* plan;
    int32_t n = 0;
    if (!PyArg_ParseTuple(args, "O", &oplan) || !door_ready(d)
        || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0
        || door_check(d, WITHOUT_GIL(d->fn.eg_plan_partitions(d->ctx, plan, 0, NULL, NULL, &n)))
            < 0)
        return NULL;
    int64_t* span = PyMem_Malloc((size_t)(n > 0 ? 2 * n : 1) * sizeof *span);
    if (!span)
        return PyErr_NoMemory();
    int64_t *base = span, *count = span + n;
    PyObject* parts = NULL;
    if (n == 0
        || door_check(d, WITHOUT_GIL(d->fn.eg_plan_partitions(d->ctx, plan, n, base, count, &n)))
            == 0) {
        parts = PyTuple_New(n);
        for (int32_t i = 0; parts && i < n; ++i) {
            PyObject* pair = Py_BuildValue("(LL)", (long long)base[i], (long long)count[i]);
            if (!pair)
                Py_CLEAR(parts);
            else
                PyTuple_SetItem(parts, i, pair);
        }
    }
    PyMem_Free(span);
    return parts;
}

/* plan_tiles(plan): (tiles, tile_size) of one launch of a host plan, read before it runs. */
static PyObject* m_plan_tiles(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    void* plan;
    uint64_t tiles = 0, tile_size = 0;
    if (!PyArg_ParseTuple(args, "O", &oplan) || !door_ready(d)
        || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_plan_tiles(d->ctx, plan, &tiles, &tile_size))) < 0)
        return NULL;
    return Py_BuildValue("(KK)", (unsigned long long)tiles, (unsigned long long)tile_size);
}

/* plan_device_capacity(plan): (resident, wave) samples of a device plan. */
static PyObject* m_plan_device_capacity(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    void* plan;
    int64_t resident = 0, wave = 0;
    if (!PyArg_ParseTuple(args, "O", &oplan) || !door_ready(d)
        || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_plan_device_capacity(d->ctx, plan, &resident, &wave)))
        < 0)
        return NULL;
    return Py_BuildValue("(LL)", (long long)resident, (long long)wave);
}

/* ---- runners ------------------------------------------------------------------------------- */

/* runner_new(plans, max_steps, flags=0, derived_roles=None, derived_units=None, every=0,
 * window=0, memory_budget=0, reorder_theta=0.0, steps_reverse=0, events=0, on_no_event=0,
 * steps=None): the fields of eg_runner_desc, a field left out being its zero. `steps` is a sequence
 * of (graph, before_plan) pairs, passed as given: the door checks their order and the
 * recorded-runner rules. */
static int seq_steps(
    Door* d, PyObject* osteps, struct eg_step_graph** out, Py_ssize_t* n, PyObject*** graphs)
{
    *out    = NULL;
    *n      = 0;
    *graphs = NULL;
    if (osteps == NULL || osteps == Py_None)
        return 0;
    Py_ssize_t count = PySequence_Size(osteps);
    if (count < 0)
        return -1;
    struct eg_step_graph* steps = PyMem_Malloc(((size_t)count + 1) * sizeof *steps);
    PyObject** held             = PyMem_Calloc((size_t)count + 1, sizeof *held);
    if (steps == NULL || held == NULL) {
        PyMem_Free(steps);
        PyMem_Free(held);
        PyErr_NoMemory();
        return -1;
    }
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject* pair = PySequence_GetItem(osteps, i);
        void* graph    = NULL;
        int32_t before = 0;
        int ok         = pair != NULL && PyTuple_Check(pair) && PyTuple_Size(pair) == 2;
        if (pair != NULL && !ok)
            PyErr_SetString(PyExc_TypeError, "each step is a (graph, before_plan) pair");
        ok = ok && handle_ptr(d, PyTuple_GetItem(pair, 0), KIND_GRAPH, &graph) == 0;
        ok = ok && arg_i32(PyTuple_GetItem(pair, 1), "before_plan", &before) == 0;
        if (ok) {
            held[i] = PyTuple_GetItem(pair, 0);
            Py_INCREF(
                held[i]); /* this one read of the sequence is the only one: see m_runner_new */
        }
        Py_XDECREF(pair);
        if (!ok) {
            for (Py_ssize_t j = 0; j < i; j++)
                Py_DECREF(held[j]);
            PyMem_Free(steps);
            PyMem_Free(held);
            return -1;
        }
        steps[i] = (struct eg_step_graph){
            .struct_size = sizeof steps[i], .graph = graph, .before_plan = (int32_t)before
        };
    }
    *out    = steps;
    *n      = count;
    *graphs = held;
    return 0;
}

static PyObject* m_runner_new(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "plans", "max_steps", "flags", "derived_roles", "derived_units",
        "every", "window", "memory_budget", "reorder_theta", "steps_reverse", "events",
        "on_no_event", "steps", NULL };
    Door* d              = (Door*)self;
    PyObject *oplans, *oroles = NULL, *ounits = NULL, *osteps = NULL, *oflags = NULL,
                      *obudget = NULL;
    uint32_t flags             = 0;
    long long max_steps, every = 0, window = 0;
    uint64_t budget   = 0;
    double theta      = 0.0;
    int steps_reverse = 0, events = 0, on_no_event = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OL|OOOLLOdiiiO", names, &oplans, &max_steps,
            &oflags, &oroles, &ounits, &every, &window, &obudget, &theta, &steps_reverse, &events,
            &on_no_event, &osteps)
        || (oflags && arg_u32(oflags, "flags", &flags) < 0)
        || (obudget && arg_size(obudget, "memory_budget", &budget) < 0) || !door_ready(d))
        return NULL;
    void **plans = NULL, **units = NULL;
    struct eg_step_graph* steps = NULL;
    void* roles                 = NULL;
    Py_ssize_t n_plans, n_units, n_roles, n_steps;
    PyObject** step_handles = NULL;
    PyObject* res           = NULL;
    if (seq_handles(d, oplans, KIND_PLAN, &plans, &n_plans) < 0
        || seq_handles(d, ounits, KIND_UNIT, &units, &n_units) < 0
        || seq_ints(oroles, "derived_roles", sizeof(int32_t), &roles, &n_roles) < 0
        || seq_steps(d, osteps, &steps, &n_steps, &step_handles) < 0)
        goto done;
    if (n_roles != n_units) {
        PyErr_SetString(PyExc_ValueError, "derived_roles and derived_units must have one length");
        goto done;
    }
    struct eg_runner_desc desc = { .struct_size = sizeof desc,
        .flags                                  = flags,
        .n_plans                                = (int32_t)n_plans,
        .n_derived                              = (int32_t)n_units,
        .plans                                  = (eg_plan* const*)plans,
        .derived_roles                          = roles,
        .derived_units                          = (eg_unit* const*)units,
        .max_steps                              = max_steps,
        .every                                  = every,
        .window                                 = window,
        .memory_budget                          = budget,
        .reorder_theta                          = theta,
        .steps_reverse                          = steps_reverse,
        .events                                 = events,
        .on_no_event                            = on_no_event,
        .step_graphs                            = steps,
        .n_step_graphs                          = (int32_t)n_steps };
    eg_runner* runner          = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_runner_new(d->ctx, &desc, &runner))) == 0) {
        /* the runner can run the nodes of its step graphs: it keeps their callables, taken from the
         * handles the one read of `steps` validated */
        Keeps keeps = { NULL, 0 };
        int bad     = 0;
        for (Py_ssize_t i = 0; !bad && i < n_steps; i++)
            bad = keeps_copy(&keeps, (Handle*)step_handles[i]) < 0;
        if (bad) {
            keeps_drop(&keeps);
            WITHOUT_GIL(d->fn.eg_runner_free(d->ctx, runner));
        } else {
            res = handle_make_keeping(d, KIND_RUNNER, runner, keeps);
        }
    }
done:
    for (Py_ssize_t i = 0; step_handles && i < n_steps; i++)
        Py_DECREF(step_handles[i]);
    PyMem_Free(step_handles);
    PyMem_Free(plans);
    PyMem_Free(units);
    PyMem_Free(roles);
    PyMem_Free(steps);
    return res;
}

/* The @p n counts as a list of Python ints; NULL with the exception set on failure. */
static PyObject* counts_list(const int64_t* counts, int n)
{
    PyObject* list = PyList_New(n);
    if (!list)
        return NULL;
    for (int i = 0; i < n; i++) {
        /* PyList_SetItem steals the count, also when it refuses */
        PyObject* count = PyLong_FromLongLong((long long)counts[i]);
        if (!count || PyList_SetItem(list, i, count) < 0) {
            Py_DECREF(list);
            return NULL;
        }
    }
    return list;
}

/* run(runner): runs to done or max_steps; the report as a dict of eg_run_report's fields;
 * launches_by_k and dispatch_mix are the lists of its EG_K_BINS and EG_DISPATCH_MAX_BRANCHES
 * counts. */
static PyObject* m_run(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* orunner;
    void* runner;
    struct eg_run_report r = { .struct_size = sizeof r };
    if (!PyArg_ParseTuple(args, "O", &orunner) || !door_ready(d)
        || handle_ptr(d, orunner, KIND_RUNNER, &runner) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_run(d->ctx, runner, &r))) < 0)
        return NULL;
    /* the launches by steps per launch and the live samples per branch at the last look only, as
     * the door counts them: bin i of the first holds 2^i <= k < 2^(i+1) */
    PyObject* by_k = counts_list(r.launches_by_k, EG_K_BINS);
    PyObject* mix  = counts_list(r.dispatch_mix, EG_DISPATCH_MAX_BRANCHES);
    if (!by_k || !mix) {
        Py_XDECREF(by_k);
        Py_XDECREF(mix);
        return NULL;
    }
    return Py_BuildValue(
        "{s:I,s:i,s:L,s:L,s:L,s:L,s:L,s:L,s:L,s:d,s:d,s:N,s:i,s:d,s:L,s:N,s:L,s:L}", "flags",
        r.flags, "mode", r.mode, "n", (long long)r.n, "finished", (long long)r.finished, "launches",
        (long long)r.launches, "steps", (long long)r.steps, "compactions", (long long)r.compactions,
        "reorders", (long long)r.reorders, "mapped", (long long)r.mapped, "build_s", r.build_s,
        "slot_fill", r.slot_fill, "launches_by_k", by_k, "dispatch_policy", r.dispatch_policy,
        "dispatch_gain", r.dispatch_gain, "class_sorts", (long long)r.class_sorts, "dispatch_mix",
        mix, "dispatch_entries", (long long)r.dispatch_entries, "dispatch_leaves",
        (long long)r.dispatch_leaves);
}

/* run_events(runner, t_stop=None, status=None): the last refine run's per-sample results. */
static PyObject* m_run_events(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *orunner, *ot = Py_None, *os = Py_None;
    void *runner, *t_stop, *status;
    if (!PyArg_ParseTuple(args, "O|OO", &orunner, &ot, &os) || !door_ready(d)
        || handle_ptr(d, orunner, KIND_RUNNER, &runner) < 0
        || handle_ptr_or_none(d, ot, KIND_PLANE, &t_stop) < 0
        || handle_ptr_or_none(d, os, KIND_PLANE, &status) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_run_events(d->ctx, runner, t_stop, status))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* runner_graph(runner): one run of the runner recorded as a graph. The caller owns the new graph
 * handle and frees it with graph_free; it does not own the runner's planes. */
static PyObject* m_runner_graph(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* orunner;
    void* runner;
    eg_graph* graph = NULL;
    if (!PyArg_ParseTuple(args, "O", &orunner) || !door_ready(d)
        || handle_ptr(d, orunner, KIND_RUNNER, &runner) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_runner_graph(d->ctx, runner, &graph))) < 0)
        return NULL;
    /* one run of the runner replays its step graphs' nodes: the graph keeps what the runner does */
    Keeps keeps = { NULL, 0 };
    if (keeps_copy(&keeps, (Handle*)orunner) < 0) {
        WITHOUT_GIL(d->fn.eg_graph_free(d->ctx, graph));
        return NULL;
    }
    return handle_make_keeping(d, KIND_GRAPH, graph, keeps);
}

/* A pair (slots, planes) as the cotangent or gradient binding of a reverse. */
static int reverse_side(Door* d, PyObject* side, Bind* b)
{
    PyObject *slots, *planes;
    if (!PyArg_ParseTuple(side, "OO", &slots, &planes))
        return -1;
    return bind_parse(d, b, slots, planes, NULL, NULL);
}

/* reverse(runner, seeds, grads): each a pair (slots, planes) by the primal unit's slots. */
static PyObject* m_reverse(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *orunner, *oseeds, *ograds;
    void* runner;
    if (!PyArg_ParseTuple(args, "OOO", &orunner, &oseeds, &ograds) || !door_ready(d)
        || handle_ptr(d, orunner, KIND_RUNNER, &runner) < 0)
        return NULL;
    Bind seeds, grads;
    if (reverse_side(d, oseeds, &seeds) < 0)
        return NULL;
    if (reverse_side(d, ograds, &grads) < 0) {
        bind_free(&seeds);
        return NULL;
    }
    int bad = door_check(d, WITHOUT_GIL(d->fn.eg_reverse(d->ctx, runner, &seeds.desc, &grads.desc)))
        < 0;
    bind_free(&seeds);
    bind_free(&grads);
    if (bad)
        return NULL;
    Py_RETURN_NONE;
}

/* ---- graph operations and recording -------------------------------------------------------- */

/* reduce(source, out, op, policy, comp=None, flags=0, index=None): index receives the sample of a
 * min or max. */
static PyObject* m_reduce(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "source", "out", "op", "policy", "comp", "flags", "index", NULL };
    Door* d              = (Door*)self;
    PyObject *osource, *oout, *ocomp = Py_None, *oindex = Py_None, *oflags = NULL;
    int op, policy;
    uint32_t flags = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "OOii|OOO", names, &osource, &oout, &op, &policy, &ocomp, &oflags, &oindex)
        || (oflags && arg_u32(oflags, "flags", &flags) < 0) || !door_ready(d))
        return NULL;
    void *source, *out, *comp, *index;
    if (handle_ptr(d, osource, KIND_PLANE, &source) < 0 || handle_ptr(d, oout, KIND_PLANE, &out) < 0
        || handle_ptr_or_none(d, ocomp, KIND_PLANE, &comp) < 0
        || handle_ptr_or_none(d, oindex, KIND_PLANE, &index) < 0)
        return NULL;
    struct eg_reduce_desc desc = { .struct_size = sizeof desc,
        .flags                                  = flags,
        .in                                     = source,
        .out                                    = out,
        .comp                                   = comp,
        .op                                     = op,
        .policy                                 = policy,
        .index                                  = index };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_reduce(d->ctx, &desc))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* scan(source, out, op, flags=0, index=None): the running sum, minimum or maximum of source into
 * out; index receives the running winner's sample of a min or max. */
static PyObject* m_scan(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "source", "out", "op", "flags", "index", NULL };
    Door* d              = (Door*)self;
    PyObject *osource, *oout, *oindex = Py_None, *oflags = NULL;
    int op;
    uint32_t flags = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "OOi|OO", names, &osource, &oout, &op, &oflags, &oindex)
        || (oflags && arg_u32(oflags, "flags", &flags) < 0) || !door_ready(d))
        return NULL;
    void *source, *out, *index;
    if (handle_ptr(d, osource, KIND_PLANE, &source) < 0 || handle_ptr(d, oout, KIND_PLANE, &out) < 0
        || handle_ptr_or_none(d, oindex, KIND_PLANE, &index) < 0)
        return NULL;
    struct eg_scan_desc desc = { .struct_size = sizeof desc,
        .flags                                = flags,
        .in                                   = source,
        .out                                  = out,
        .op                                   = op,
        .index                                = index };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_scan(d->ctx, &desc))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* compact(keep, kept, count): the ascending samples a bool plane keeps into kept, and their number
 * into count. */
static PyObject* m_compact(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *okeep, *okept, *ocount;
    if (!PyArg_ParseTuple(args, "OOO", &okeep, &okept, &ocount) || !door_ready(d))
        return NULL;
    void *keep, *kept, *count;
    if (handle_ptr(d, okeep, KIND_PLANE, &keep) < 0 || handle_ptr(d, okept, KIND_PLANE, &kept) < 0
        || handle_ptr(d, ocount, KIND_PLANE, &count) < 0)
        return NULL;
    struct eg_compact_desc desc
        = { .struct_size = sizeof desc, .keep = keep, .kept = kept, .count = count };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_compact(d->ctx, &desc))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* order_by_key(keys, order, starts, bound): the stable permutation of the samples by integer key
 * into order, and the first place of each key into starts. */
static PyObject* m_order_by_key(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *okeys, *oorder, *ostarts;
    long long bound;
    if (!PyArg_ParseTuple(args, "OOOL", &okeys, &oorder, &ostarts, &bound) || !door_ready(d))
        return NULL;
    void *keys, *order, *starts;
    if (handle_ptr(d, okeys, KIND_PLANE, &keys) < 0 || handle_ptr(d, oorder, KIND_PLANE, &order) < 0
        || handle_ptr(d, ostarts, KIND_PLANE, &starts) < 0)
        return NULL;
    struct eg_order_desc desc = {
        .struct_size = sizeof desc, .keys = keys, .order = order, .starts = starts, .bound = bound
    };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_order_by_key(d->ctx, &desc))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* reorder(planes, order): every plane of the sequence permuted in place so that p[j] holds what
 * p[order[j]] held. */
static PyObject* m_reorder(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *oplanes, *oorder;
    if (!PyArg_ParseTuple(args, "OO", &oplanes, &oorder) || !door_ready(d))
        return NULL;
    void* order;
    if (handle_ptr(d, oorder, KIND_PLANE, &order) < 0)
        return NULL;
    Py_ssize_t count = PySequence_Size(oplanes);
    if (count < 0)
        return NULL;
    // every element below `count` is written before the call reads the array, so the block needs no
    // zero fill
    eg_plane** planes = PyMem_Malloc((count > 0 ? (size_t)count : 1) * sizeof *planes);
    if (planes == NULL)
        return PyErr_NoMemory();
    Py_ssize_t i = 0;
    for (; i < count; ++i) {
        PyObject* item = PySequence_GetItem(oplanes, i);
        void* plane    = NULL;
        int bad        = item == NULL || handle_ptr(d, item, KIND_PLANE, &plane) < 0;
        Py_XDECREF(item);
        if (bad)
            break;
        planes[i] = plane;
    }
    PyObject* result = NULL;
    if (i == count) {
        struct eg_reorder_desc desc = { .struct_size = sizeof desc,
            .n_planes                                = (uint32_t)count,
            .planes                                  = planes,
            .order                                   = order };
        if (door_check(d, WITHOUT_GIL(d->fn.eg_reorder(d->ctx, &desc))) == 0) {
            Py_INCREF(Py_None);
            result = Py_None;
        }
    }
    PyMem_Free(planes);
    return result;
}

static PyObject* m_copy(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *osrc, *odst;
    void *src, *dst;
    if (!PyArg_ParseTuple(args, "OO", &osrc, &odst) || !door_ready(d)
        || handle_ptr(d, osrc, KIND_PLANE, &src) < 0 || handle_ptr(d, odst, KIND_PLANE, &dst) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_copy(d->ctx, src, dst))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* 1 when no recording is open or the calling thread began it; else 0 with the refusal of `call`
 * raised. A recording is one thread's, open until its end or abort has returned from the door and
 * its keeps have moved or dropped: another thread's node could otherwise land in a recording begun
 * after the one that kept its owner had ended. Read in the records section. */
static int recording_owned(Door* d, const char* call)
{
    if (!d->recording || d->recording_thread == PyThread_get_thread_ident())
        return 1;
    PyErr_Format(PyExc_RuntimeError,
        "%s: a recording is ended, aborted and added to by the thread that began it", call);
    return 0;
}

static PyObject* m_record_abort(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d) || !recording_owned(d, "record_abort"))
        return NULL;
    /* whatever the door answers: a recording a failed record_end closed door-side is refused here
     * as not open, and the binding's own record of it ends all the same */
    int refused = door_check(d, WITHOUT_GIL(d->fn.eg_record_abort(d->ctx))) < 0;
    keeps_drop(&d->recorded);
    d->recording = 0;
    if (refused)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_record_begin(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    /* A recording stays open until its end or abort has returned from the door: another thread's
     * begin in that span would open a recording whose state the returning call then clears. It is
     * refused as the door refuses a second recording, so threads that take turns on one door retry
     * on the one refusal they know. */
    if (d->recording && d->recording_thread != PyThread_get_thread_ident()) {
        PyErr_SetString(door_errors[EG_BAD_REQUEST - 1], "eg_record_begin: already recording");
        return NULL;
    }
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_begin(d->ctx))) < 0)
        return NULL;
    d->recording        = 1;
    d->recording_thread = PyThread_get_thread_ident();
    keeps_drop(&d->recorded);
    Py_RETURN_NONE;
}

/* record_cond_begin(kind, cell, n_arms=0, negate=False, max_iters=0, cell_index=0, baseline=None,
 * baseline_index=0, counter=None, limit=None, limit_index=0, brk=None, brk_index=0): opens a
 * conditional on the int32 cell plane (None only for a WHILE with a limit or a brk); the defaults
 * are the header's: no counter, limit or break. */
static PyObject* m_record_cond_begin(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "kind", "cell", "n_arms", "negate", "max_iters", "cell_index",
        "baseline", "baseline_index", "counter", "limit", "limit_index", "brk", "brk_index", NULL };
    Door* d              = (Door*)self;
    PyObject *ocell, *obaseline = Py_None, *ocounter = Py_None, *olimit = Py_None, *obrk = Py_None;
    int kind, n_arms = 0, negate = 0;
    long long max_iters = 0, cell_index = 0, baseline_index = 0, limit_index = 0, brk_index = 0;
    void *cell, *baseline, *counter, *limit, *brk;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "iO|ipLLOLOOLOL", names, &kind, &ocell, &n_arms,
            &negate, &max_iters, &cell_index, &obaseline, &baseline_index, &ocounter, &olimit,
            &limit_index, &obrk, &brk_index)
        || !door_ready(d) || handle_ptr_or_none(d, ocell, KIND_PLANE, &cell) < 0
        || handle_ptr_or_none(d, obaseline, KIND_PLANE, &baseline) < 0
        || handle_ptr_or_none(d, ocounter, KIND_PLANE, &counter) < 0
        || handle_ptr_or_none(d, olimit, KIND_PLANE, &limit) < 0
        || handle_ptr_or_none(d, obrk, KIND_PLANE, &brk) < 0)
        return NULL;
    struct eg_cond_desc desc = { .struct_size = sizeof desc,
        .flags                                = negate ? EG_COND_NEGATE : 0,
        .kind                                 = kind,
        .n_arms                               = n_arms,
        .cell                                 = cell,
        .max_iters                            = max_iters,
        .cell_index                           = cell_index,
        .baseline                             = baseline,
        .baseline_index                       = baseline_index,
        .counter                              = counter,
        .limit                                = limit,
        .limit_index                          = limit_index,
        .brk                                  = brk,
        .brk_index                            = brk_index };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_cond_begin(d->ctx, &desc))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_record_cond_arm(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_cond_arm(d->ctx))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_record_cond_end(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_cond_end(d->ctx))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_record_fork_begin(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_fork_begin(d->ctx))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_record_fork_branch(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_fork_branch(d->ctx))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_record_fork_end(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_fork_end(d->ctx))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* record_wait(planes): the rest of the current branch runs after the sibling branches that write
 * the planes. */
static PyObject* m_record_wait(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplanes;
    void** planes;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "O", &oplanes) || !door_ready(d)
        || seq_handles(d, oplanes, KIND_PLANE, &planes, &n) < 0)
        return NULL;
    int bad = door_check(d,
                  WITHOUT_GIL(d->fn.eg_record_wait(d->ctx, (int32_t)n, (eg_plane* const*)planes)))
        < 0;
    PyMem_Free(planes);
    if (bad)
        return NULL;
    Py_RETURN_NONE;
}

/* A sequence of (plane, plane) pairs as two arrays of door pointers, one per member. None or
 * NULL: none. Both arrays are PyMem memory the caller frees. */
static int seq_plane_pairs(Door* d, PyObject* seq, void*** a, void*** b, Py_ssize_t* n)
{
    *a = *b = NULL;
    *n      = 0;
    if (seq == NULL || seq == Py_None)
        return 0;
    PyObject* t = PySequence_Tuple(seq);
    if (!t)
        return -1;
    *n     = PyTuple_Size(t);
    *a     = PyMem_Malloc((size_t)(*n ? *n : 1) * sizeof(void*));
    *b     = PyMem_Malloc((size_t)(*n ? *n : 1) * sizeof(void*));
    int rc = (*a && *b) ? 0 : (PyErr_NoMemory(), -1);
    for (Py_ssize_t i = 0; rc == 0 && i < *n; i++) {
        PyObject* pair = PySequence_Tuple(PyTuple_GetItem(t, i));
        if (!pair) {
            rc = -1;
        } else if (PyTuple_Size(pair) != 2) {
            PyErr_SetString(PyExc_TypeError, "expected a pair");
            rc = -1;
        } else if (handle_ptr(d, PyTuple_GetItem(pair, 0), KIND_PLANE, &(*a)[i]) < 0
            || handle_ptr(d, PyTuple_GetItem(pair, 1), KIND_PLANE, &(*b)[i]) < 0) {
            rc = -1;
        }
        Py_XDECREF(pair);
    }
    Py_DECREF(t);
    if (rc < 0) {
        PyMem_Free(*a);
        PyMem_Free(*b);
        *a = *b = NULL;
    }
    return rc;
}

/* The handle of the graph a recording ended in. It takes over the callables of every host node the
 * recording called, since the door can run them through it. */
static PyObject* graph_made(Door* d, eg_graph* graph)
{
    Keeps keeps      = d->recorded;
    d->recorded      = (Keeps){ NULL, 0 };
    PyObject* handle = handle_make_keeping(d, KIND_GRAPH, graph, keeps);
    d->recording     = 0; /* only once the keeps have moved to the graph or dropped */
    return handle;
}

/* What record_end answers for the door's status `st`: the graph, or the refusal raised. A refusal
 * leaves the recording open; a FAULT has ended it with no graph, so its keeps drop (after the door
 * ended its use of them, and with the reason already taken). */
static PyObject* record_end_answer(Door* d, eg_status st, eg_graph* graph)
{
    if (st == EG_OK)
        return graph_made(d, graph);
    door_raise(d, st);
    if (st == EG_FAULT) {
        PyObject* raised = PyErr_GetRaisedException();
        keeps_drop(&d->recorded);
        d->recording = 0;
        PyErr_SetRaisedException(raised);
    }
    return NULL;
}

/* record_end(diff=None, constants=()): the graph that replays the recording. diff is a sequence of
 * (launch ordinal, vjp unit): the graph is then planned for graph_reverse. constants is a sequence
 * of launch ordinals the reverse holds constant (with diff only). */
static PyObject* m_record_end(PyObject* self, PyObject* args)
{
    Door* d              = (Door*)self;
    eg_graph* graph      = NULL;
    PyObject* odiff      = Py_None;
    PyObject* oconstants = Py_None;
    if (!PyArg_ParseTuple(args, "|OO", &odiff, &oconstants) || !door_ready(d)
        || !recording_owned(d, "record_end"))
        return NULL;
    if (odiff == Py_None && oconstants != Py_None) {
        PyErr_SetString(PyExc_TypeError,
            "constants need diff: a launch is held constant in a graph planned for graph_reverse");
        return NULL;
    }
    if (odiff == Py_None) {
        eg_status st = WITHOUT_GIL(d->fn.eg_record_end(d->ctx, NULL, &graph));
        return record_end_answer(d, st, graph);
    }
    PyObject* t = PySequence_Tuple(odiff);
    if (!t)
        return NULL;
    PyObject* tc = oconstants == Py_None ? PyTuple_New(0) : PySequence_Tuple(oconstants);
    if (!tc) {
        Py_DECREF(t);
        return NULL;
    }
    Py_ssize_t n            = PyTuple_Size(t);
    Py_ssize_t n_constants  = PyTuple_Size(tc);
    struct eg_node_vjp* vjp = PyMem_Malloc((size_t)(n ? n : 1) * sizeof *vjp);
    int32_t* constants = PyMem_Malloc((size_t)(n_constants ? n_constants : 1) * sizeof *constants);
    if (!vjp || !constants) {
        PyMem_Free(vjp);
        PyMem_Free(constants);
        Py_DECREF(t);
        Py_DECREF(tc);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n_constants; i++) {
        char name[48];
        snprintf(name, sizeof name, "constants[%zd]", i);
        if (arg_i32(PyTuple_GetItem(tc, i), name, &constants[i]) < 0)
            goto fail;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* pair  = PySequence_Tuple(PyTuple_GetItem(t, i));
        int32_t ordinal = -1;
        char name[48];
        snprintf(name, sizeof name, "diff[%zd]", i);
        if (!pair)
            goto fail;
        if (PyTuple_Size(pair) != 2) {
            PyErr_SetString(PyExc_TypeError, "expected a (launch ordinal, vjp unit) pair");
            Py_DECREF(pair);
            goto fail;
        }
        if (arg_i32(PyTuple_GetItem(pair, 0), name, &ordinal) < 0) {
            Py_DECREF(pair);
            goto fail;
        }
        vjp[i] = (struct eg_node_vjp){ .struct_size = sizeof vjp[i], .launch = ordinal };
        void* unit;
        int bad = handle_ptr(d, PyTuple_GetItem(pair, 1), KIND_UNIT, &unit) < 0;
        Py_DECREF(pair);
        if (bad)
            goto fail;
        vjp[i].vjp = unit;
    }
    struct eg_record_end_desc desc = { .struct_size = sizeof desc,
        .flags                                      = EG_RECORD_DIFF,
        .n_vjps                                     = (int32_t)n,
        .vjps                                       = vjp,
        .n_constants                                = (int32_t)n_constants,
        .constants                                  = constants };
    eg_status st                   = WITHOUT_GIL(d->fn.eg_record_end(d->ctx, &desc, &graph));
    PyMem_Free(vjp);
    PyMem_Free(constants);
    Py_DECREF(t);
    Py_DECREF(tc);
    return record_end_answer(d, st, graph);
fail:
    PyMem_Free(vjp);
    PyMem_Free(constants);
    Py_DECREF(t);
    Py_DECREF(tc);
    return NULL;
}

/* A sequence of (launch ordinal, slot, plane) triples as an array of ordinals, one of slots and one
 * of door plane pointers. None or NULL: none. The three are PyMem memory the caller frees. */
static int seq_value_grads(
    Door* d, PyObject* seq, int32_t** launches, int32_t** slots, void*** planes, Py_ssize_t* n)
{
    *launches = *slots = NULL;
    *planes            = NULL;
    *n                 = 0;
    if (seq == NULL || seq == Py_None)
        return 0;
    PyObject* t = PySequence_Tuple(seq);
    if (!t)
        return -1;
    *n        = PyTuple_Size(t);
    *launches = PyMem_Malloc((size_t)(*n ? *n : 1) * sizeof(int32_t));
    *slots    = PyMem_Malloc((size_t)(*n ? *n : 1) * sizeof(int32_t));
    *planes   = PyMem_Malloc((size_t)(*n ? *n : 1) * sizeof(void*));
    int rc    = (*launches && *slots && *planes) ? 0 : (PyErr_NoMemory(), -1);
    for (Py_ssize_t i = 0; rc == 0 && i < *n; i++) {
        PyObject* triple = PySequence_Tuple(PyTuple_GetItem(t, i));
        if (!triple) {
            rc = -1;
        } else if (PyTuple_Size(triple) != 3) {
            PyErr_SetString(PyExc_TypeError, "expected a (launch, slot, plane) triple");
            rc = -1;
        } else {
            if (arg_i32(PyTuple_GetItem(triple, 0), "launch", &(*launches)[i]) < 0
                || arg_i32(PyTuple_GetItem(triple, 1), "slot", &(*slots)[i]) < 0
                || handle_ptr(d, PyTuple_GetItem(triple, 2), KIND_PLANE, &(*planes)[i]) < 0)
                rc = -1;
        }
        Py_XDECREF(triple);
    }
    Py_DECREF(t);
    if (rc < 0) {
        PyMem_Free(*launches);
        PyMem_Free(*slots);
        PyMem_Free(*planes);
        *launches = *slots = NULL;
        *planes            = NULL;
    }
    return rc;
}

/* graph_reverse(graph, seeds, grads, strict=False, values=()): seeds are (output plane, seed plane)
 * pairs and grads are (input plane, gradient plane) pairs; the door matches the planes by handle.
 * values are (launch ordinal, by-value slot, one-cell plane) triples: the gradient of that
 * parameter of that launch goes into the plane, and triples naming one plane add. Returns the
 * door's report: (bitwise per gradient, then per value triple; memory passes). */
static PyObject* m_graph_reverse(PyObject* self, PyObject* args, PyObject* kw)
{
    Door* d              = (Door*)self;
    static char* names[] = { "graph", "seeds", "grads", "strict", "values", NULL };
    PyObject *ograph, *oseeds, *ograds, *ovalues = NULL;
    int strict = 0;
    void* graph;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "OOO|pO", names, &ograph, &oseeds, &ograds, &strict, &ovalues)
        || !door_ready(d) || handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0)
        return NULL;
    void **outputs = NULL, **seeds = NULL, **inputs = NULL, **grads = NULL, **cells = NULL;
    int32_t *launches = NULL, *slots = NULL;
    uint8_t *bitwise = NULL, *value_bitwise = NULL;
    Py_ssize_t n_seeds = 0, n_grads = 0, n_values = 0;
    PyObject *report = NULL, *flags;
    int32_t passes   = 0;
    if (seq_plane_pairs(d, oseeds, &outputs, &seeds, &n_seeds) < 0
        || seq_plane_pairs(d, ograds, &inputs, &grads, &n_grads) < 0
        || seq_value_grads(d, ovalues, &launches, &slots, &cells, &n_values) < 0)
        goto done;
    bitwise       = PyMem_Malloc((size_t)(n_grads ? n_grads : 1));
    value_bitwise = PyMem_Malloc((size_t)(n_values ? n_values : 1));
    if (!bitwise || !value_bitwise) {
        PyErr_NoMemory();
        goto done;
    }
    struct eg_graph_reverse_desc desc = { .struct_size = sizeof desc,
        .flags                                         = strict ? EG_REVERSE_STRICT : 0,
        .n_seeds                                       = (int32_t)n_seeds,
        .outputs                                       = (eg_plane* const*)outputs,
        .seeds                                         = (eg_plane* const*)seeds,
        .n_grads                                       = (int32_t)n_grads,
        .inputs                                        = (eg_plane* const*)inputs,
        .grads                                         = (eg_plane* const*)grads,
        .bitwise                                       = bitwise,
        .passes                                        = &passes,
        .n_value_grads                                 = (int32_t)n_values,
        .value_launches                                = launches,
        .value_slots                                   = slots,
        .value_grads                                   = (eg_plane* const*)cells,
        .value_bitwise                                 = value_bitwise };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_graph_reverse(d->ctx, graph, &desc))) < 0)
        goto done;
    flags = PyTuple_New(n_grads + n_values);
    for (Py_ssize_t i = 0; flags && i < n_grads + n_values; i++)
        PyTuple_SetItem(
            flags, i, PyBool_FromLong(i < n_grads ? bitwise[i] : value_bitwise[i - n_grads]));
    if (flags) {
        report = Py_BuildValue("(Oi)", flags, passes);
        Py_DECREF(flags);
    }
done:
    PyMem_Free(outputs);
    PyMem_Free(seeds);
    PyMem_Free(inputs);
    PyMem_Free(grads);
    PyMem_Free(launches);
    PyMem_Free(slots);
    PyMem_Free(cells);
    PyMem_Free(bitwise);
    PyMem_Free(value_bitwise);
    return report;
}

/* A tuple of ints from an array of n values of the given element type. */
#define INT_TUPLE(name, type)                                                                      \
    static PyObject* name(const type* v, int32_t n)                                                \
    {                                                                                              \
        PyObject* t = PyTuple_New(n);                                                              \
        for (int32_t i = 0; t && i < n; i++) {                                                     \
            PyObject* x = PyLong_FromLongLong((long long)v[i]);                                    \
            if (!x) {                                                                              \
                Py_CLEAR(t);                                                                       \
            } else {                                                                               \
                PyTuple_SetItem(t, i, x);                                                          \
            }                                                                                      \
        }                                                                                          \
        return t;                                                                                  \
    }
INT_TUPLE(access_tuple, uint8_t)
INT_TUPLE(slot_tuple, int32_t)
INT_TUPLE(dtype_tuple, uint32_t)

/* The planes the caller listed, as the door knows them: a description names a plane by its index
 * in this list, or -1 when the caller did not list it. */
typedef struct {
    void** ptr;
    Py_ssize_t n;
} PlaneList;

static long plane_index(const PlaneList* known, const eg_plane* plane)
{
    for (Py_ssize_t i = 0; i < known->n; i++)
        if (known->ptr[i] == plane)
            return (long)i;
    return -1;
}

/* The planes of a node as their indices in the caller's list. */
static PyObject* plane_tuple(const PlaneList* known, eg_plane* const* v, int32_t n)
{
    PyObject* t = PyTuple_New(n);
    for (int32_t i = 0; t && i < n; i++) {
        PyObject* x = PyLong_FromLong(plane_index(known, v[i]));
        if (!x)
            Py_CLEAR(t);
        else
            PyTuple_SetItem(t, i, x);
    }
    return t;
}

/* The names of a node's planes as a tuple of str. */
static PyObject* plane_texts(const char* const* v, int32_t n)
{
    PyObject* t = PyTuple_New(n);
    for (int32_t i = 0; t && i < n; i++) {
        PyObject* x = PyUnicode_FromString(v[i]);
        if (!x)
            Py_CLEAR(t);
        else
            PyTuple_SetItem(t, i, x);
    }
    return t;
}

/* Each plane's shape as a tuple of extents. */
static PyObject* plane_shapes(const int64_t* const* v, const int32_t* ndim, int32_t n)
{
    PyObject* t = PyTuple_New(n);
    for (int32_t i = 0; t && i < n; i++) {
        PyObject* x = tuple_of_int64(v[i], ndim[i]);
        if (!x)
            Py_CLEAR(t);
        else
            PyTuple_SetItem(t, i, x);
    }
    return t;
}

static PyObject* node_dict(const PlaneList* known, const struct eg_graph_node* n)
{
    PyObject* unit   = n->unit ? PyUnicode_FromString(n->unit) : (Py_INCREF(Py_None), Py_None);
    PyObject* planes = plane_tuple(known, n->planes, n->n_planes);
    PyObject* access = access_tuple(n->access, n->n_planes);
    PyObject* slot   = slot_tuple(n->slot, n->n_planes);
    PyObject* names  = plane_texts(n->plane_names, n->n_planes);
    PyObject* dtype  = dtype_tuple(n->plane_dtype, n->n_planes);
    PyObject* ndim   = slot_tuple(n->plane_ndim, n->n_planes);
    PyObject* shape  = plane_shapes(n->plane_shape, n->plane_ndim, n->n_planes);
    PyObject* node   = NULL;
    if (unit && planes && access && slot && names && dtype && ndim && shape)
        node = Py_BuildValue("{s:i,s:i,s:i,s:i,s:O,s:O,s:O,s:O,s:I,s:O,s:L,s:L,s:i,s:i,s:O,s:O,s:O,"
                             "s:O,s:i,s:L}",
            "kind", n->kind, "parent", n->parent, "level", n->level, "arm", n->arm, "unit", unit,
            "planes", planes, "access", access, "slot", slot, "cond_flags", n->cond_flags,
            "has_baseline", n->has_baseline ? Py_True : Py_False, "max_iters",
            (long long)n->max_iters, "cell_index", (long long)n->cell_index, "n_plans", n->n_plans,
            "launch", n->launch, "plane_names", names, "plane_dtype", dtype, "plane_ndim", ndim,
            "plane_shape", shape, "side", n->side, "n_samples", (long long)n->n_samples);
    Py_XDECREF(unit);
    Py_XDECREF(planes);
    Py_XDECREF(access);
    Py_XDECREF(slot);
    Py_XDECREF(names);
    Py_XDECREF(dtype);
    Py_XDECREF(ndim);
    Py_XDECREF(shape);
    return node;
}

static PyObject* edge_dict(const PlaneList* known, const struct eg_graph_edge* e)
{
    PyObject* plane
        = e->plane ? PyLong_FromLong(plane_index(known, e->plane)) : (Py_INCREF(Py_None), Py_None);
    if (!plane)
        return NULL;
    PyObject* edge = Py_BuildValue("{s:i,s:i,s:i,s:i,s:i,s:O}", "from", e->from, "to", e->to,
        "kind", e->kind, "from_slot", e->from_slot, "to_slot", e->to_slot, "plane", plane);
    Py_DECREF(plane);
    return edge;
}

/* A list of the dictionaries a builder makes for each of n array elements. The door lays an array
 * out at its own sizeof and states it in every element's struct_size; element 0 is checked against
 * this file's sizeof before any other element is addressed. */
#define DICT_LIST(name, type, build)                                                               \
    static PyObject* name(const PlaneList* known, const type* v, int32_t n)                        \
    {                                                                                              \
        if (n > 0 && v[0].struct_size != sizeof(type)) {                                           \
            PyErr_Format(door_errors[EG_FAULT - 1], #type "[0]: size %u, this binding's is %zu",   \
                (unsigned)v[0].struct_size, sizeof(type));                                         \
            return NULL;                                                                           \
        }                                                                                          \
        PyObject* list = PyList_New(n);                                                            \
        for (int32_t i = 0; list && i < n; i++) {                                                  \
            PyObject* item = build(known, &v[i]);                                                  \
            if (!item)                                                                             \
                Py_CLEAR(list);                                                                    \
            else                                                                                   \
                PyList_SetItem(list, i, item);                                                     \
        }                                                                                          \
        return list;                                                                               \
    }
DICT_LIST(node_list, struct eg_graph_node, node_dict)
DICT_LIST(edge_list, struct eg_graph_edge, edge_dict)

/* graph_describe(graph, planes): the recorded graph's nodes and edges, copied out of the door's
 * arrays; graph None describes the recording still open. A plane appears as its index in `planes`,
 * or -1 when the door names one not listed. */
static PyObject* m_graph_describe(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *ograph, *oplanes;
    void* graph = NULL;
    PlaneList known;
    struct eg_graph_description desc = { .struct_size = sizeof desc };
    if (!PyArg_ParseTuple(args, "OO", &ograph, &oplanes) || !door_ready(d)
        || (ograph != Py_None && handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0)
        || seq_handles(d, oplanes, KIND_PLANE, &known.ptr, &known.n) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_graph_describe(d->ctx, graph, &desc))) < 0) {
        PyMem_Free(known.ptr);
        return NULL;
    }
    PyObject* nodes = node_list(&known, desc.nodes, desc.n_nodes);
    PyObject* edges = nodes ? edge_list(&known, desc.edges, desc.n_edges) : NULL;
    PyMem_Free(known.ptr);
    PyObject* out = NULL;
    if (edges)
        out = Py_BuildValue("{s:I,s:i,s:O,s:O}", "flags", desc.flags, "n_levels", desc.n_levels,
            "nodes", nodes, "edges", edges);
    Py_XDECREF(nodes);
    Py_XDECREF(edges);
    return out;
}

static PyObject* m_graph_launch(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* ograph;
    void* graph;
    if (!PyArg_ParseTuple(args, "O", &ograph) || !door_ready(d)
        || handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_graph_launch(d->ctx, graph))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* graph_member_nodes(graph, name): the node indices (of graph_describe) that launch the unit or
 * call the host node called `name`, in recording order. */
static PyObject* m_graph_member_nodes(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* ograph;
    void* graph;
    const char* name;
    int32_t n = 0;
    if (!PyArg_ParseTuple(args, "Os", &ograph, &name) || !door_ready(d)
        || handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0
        || door_check(d, WITHOUT_GIL(d->fn.eg_graph_member_nodes(d->ctx, graph, name, 0, NULL, &n)))
            < 0)
        return NULL;
    int32_t* nodes = PyMem_Malloc((size_t)(n > 0 ? n : 1) * sizeof *nodes);
    if (!nodes)
        return PyErr_NoMemory();
    PyObject* found = NULL;
    if (n == 0
        || door_check(
               d, WITHOUT_GIL(d->fn.eg_graph_member_nodes(d->ctx, graph, name, n, nodes, &n)))
            == 0) {
        found = PyTuple_New(n);
        for (int32_t i = 0; found && i < n; ++i)
            PyTuple_SetItem(found, i, PyLong_FromLong(nodes[i]));
    }
    PyMem_Free(nodes);
    return found;
}

/* graph_node_toggleable(graph, node) and graph_node_enabled(graph, node): a bool each. */
static PyObject* node_flag(PyObject* self, PyObject* args, int which)
{
    Door* d = (Door*)self;
    PyObject* ograph;
    void* graph;
    int node;
    int32_t flag = 0;
    if (!PyArg_ParseTuple(args, "Oi", &ograph, &node) || !door_ready(d)
        || handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0)
        return NULL;
    eg_status st = which ? WITHOUT_GIL(d->fn.eg_graph_node_enabled(d->ctx, graph, node, &flag))
                         : WITHOUT_GIL(d->fn.eg_graph_node_toggleable(d->ctx, graph, node, &flag));
    if (door_check(d, st) < 0)
        return NULL;
    return PyBool_FromLong(flag);
}

static PyObject* m_graph_node_toggleable(PyObject* self, PyObject* args)
{
    return node_flag(self, args, 0);
}

static PyObject* m_graph_node_enabled(PyObject* self, PyObject* args)
{
    return node_flag(self, args, 1);
}

/* graph_node_enable(graph, node, on): switches a toggleable node; the door refuses any other. */
static PyObject* m_graph_node_enable(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* ograph;
    void* graph;
    int node, on;
    if (!PyArg_ParseTuple(args, "Oip", &ograph, &node, &on) || !door_ready(d)
        || handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_graph_node_enable(d->ctx, graph, node, on))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* graph_host_table(graph): the address of the graph's host table, as an int. The table is the
 * graph's: it lives as long as the graph and the caller never frees it. */
static PyObject* m_graph_host_table(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* ograph;
    void* graph;
    const void* table = NULL;
    if (!PyArg_ParseTuple(args, "O", &ograph) || !door_ready(d)
        || handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_graph_host_table(d->ctx, graph, &table))) < 0)
        return NULL;
    return PyLong_FromVoidPtr((void*)table);
}

/* graph_driver_graph(graph): the driver graph of a device graph, as an int. It is borrowed: it
 * is valid while the graph lives and the caller never frees it. */
static PyObject* m_graph_driver_graph(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* ograph;
    void* graph;
    uint64_t handle = 0;
    if (!PyArg_ParseTuple(args, "O", &ograph) || !door_ready(d)
        || handle_ptr(d, ograph, KIND_GRAPH, &graph) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_graph_driver_graph(d->ctx, graph, &handle))) < 0)
        return NULL;
    return PyLong_FromUnsignedLongLong(handle);
}

/* ---- device group -------------------------------------------------------------------------- */

static PyObject* m_device_count(PyObject* self, PyObject* args)
{
    Door* d       = (Door*)self;
    int32_t count = 0;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_device_count(d->ctx, &count))) < 0)
        return NULL;
    return PyLong_FromLong(count);
}

static PyObject* m_device_props(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    int device;
    struct eg_device_props p = { .struct_size = sizeof p };
    if (!PyArg_ParseTuple(args, "i", &device) || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_device_props(d->ctx, device, &p))) < 0)
        return NULL;
    return Py_BuildValue(
        "{s:i,s:i,s:i,s:i,s:i,s:i,s:L,s:L,s:s,s:i,s:i,s:i,s:d,s:d,s:d,s:d,s:d,s:d}", "cc_major",
        p.cc_major, "cc_minor", p.cc_minor, "sm_count", p.sm_count, "warp_size", p.warp_size,
        "regs_per_sm", p.regs_per_sm, "regs_per_block", p.regs_per_block, "shared_mem_per_block",
        (long long)p.shared_mem_per_block, "shared_mem_per_sm", (long long)p.shared_mem_per_sm,
        "name", p.name, "clock_rate_khz", p.clock_rate_khz, "memory_clock_rate_khz",
        p.memory_clock_rate_khz, "memory_bus_width_bits", p.memory_bus_width_bits,
        "peak_bytes_per_s", p.peak_bytes_per_s, "peak_flops_sp", p.peak_flops_sp, "peak_flops_dp",
        p.peak_flops_dp, "fp64_ratio", p.fp64_ratio, "ridge_flops_per_byte_sp",
        p.ridge_flops_per_byte_sp, "ridge_flops_per_byte_dp", p.ridge_flops_per_byte_dp);
}

/* stream_use(stream): puts the context's work on `stream`: a stream handle stream_new made, or the
 * number of a raw stream of the device the caller made and keeps (0: the context's own stream). */
static PyObject* m_stream_use(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* o;
    uint64_t word;
    void* box;
    if (!PyArg_ParseTuple(args, "O", &o) || !door_ready(d))
        return NULL;
    if (PyObject_TypeCheck(o, handle_type)) {
        if (handle_ptr(d, o, KIND_STREAM, &box) < 0)
            return NULL;
        word = *(uint64_t*)box;
    } else if (arg_size(o, "stream", &word) < 0) {
        return NULL;
    }
    if (door_check(d, WITHOUT_GIL(d->fn.eg_stream_use(d->ctx, word))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* stream_new(device=None): the handle of a queue the library owns, on the device the text names. */
static PyObject* m_stream_new(PyObject* self, PyObject* args)
{
    Door* d            = (Door*)self;
    const char* device = NULL;
    if (!PyArg_ParseTuple(args, "|z", &device) || !door_ready(d))
        return NULL;
    uint64_t* box = malloc(sizeof *box);
    if (!box)
        return PyErr_NoMemory();
    if (door_check(d, WITHOUT_GIL(d->fn.eg_stream_new(d->ctx, device, box))) < 0) {
        free(box);
        return NULL;
    }
    PyObject* handle = handle_make(d, KIND_STREAM, box);
    if (!handle) {
        (void)WITHOUT_GIL(d->fn.eg_stream_free(d->ctx, *box));
        free(box);
    }
    return handle;
}

static PyObject* m_stream_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_STREAM);
}

static PyObject* m_stream_sync(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* o;
    void* box;
    if (!PyArg_ParseTuple(args, "O", &o) || !door_ready(d)
        || handle_ptr(d, o, KIND_STREAM, &box) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_stream_sync(d->ctx, *(uint64_t*)box))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* stream_blocked(): what a stream capture on the context's device means for the calling thread's
 * stream at this moment, as one of the EG_STREAM_FREE, EG_STREAM_BLOCKED, EG_STREAM_CAPTURED and
 * EG_STREAM_BESIDE_CAPTURE constants. Asking queues nothing; a host context answers
 * EG_STREAM_FREE. */
static PyObject* m_stream_blocked(PyObject* self, PyObject* args)
{
    Door* d         = (Door*)self;
    int32_t blocked = 0;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_stream_blocked(d->ctx, &blocked))) < 0)
        return NULL;
    return PyLong_FromLong(blocked);
}

static PyObject* m_sync(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_sync(d->ctx))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* event_new(): a handle of an event that is not yet recorded. */
static PyObject* m_event_new(PyObject* self, PyObject* args)
{
    Door* d         = (Door*)self;
    eg_event* event = NULL;
    if (!PyArg_ParseTuple(args, "") || !door_ready(d))
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_event_new(d->ctx, &event))) < 0)
        return NULL;
    return handle_make(d, KIND_EVENT, event);
}

static PyObject* m_event_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_EVENT);
}

/* event_record(event) and event_wait(event): mark the stream in scope, or make it wait for the
 * mark. */
static PyObject* event_call(PyObject* self, PyObject* args, int record)
{
    Door* d = (Door*)self;
    PyObject* o;
    void* event;
    if (!PyArg_ParseTuple(args, "O", &o) || !door_ready(d)
        || handle_ptr(d, o, KIND_EVENT, &event) < 0)
        return NULL;
    eg_status st = record ? WITHOUT_GIL(d->fn.eg_event_record(d->ctx, event))
                          : WITHOUT_GIL(d->fn.eg_event_wait(d->ctx, event));
    if (door_check(d, st) < 0)
        return NULL;
    Py_RETURN_NONE;
}

static PyObject* m_event_record(PyObject* self, PyObject* args)
{
    return event_call(self, args, 1);
}

static PyObject* m_event_wait(PyObject* self, PyObject* args)
{
    return event_call(self, args, 0);
}

/* event_elapsed(start, stop): the milliseconds from the mark of start to the mark of stop. */
static PyObject* m_event_elapsed(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *ostart, *ostop;
    void *start, *stop;
    double ms = 0.0;
    if (!PyArg_ParseTuple(args, "OO", &ostart, &ostop) || !door_ready(d)
        || handle_ptr(d, ostart, KIND_EVENT, &start) < 0
        || handle_ptr(d, ostop, KIND_EVENT, &stop) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_event_elapsed(d->ctx, start, stop, &ms))) < 0)
        return NULL;
    return PyFloat_FromDouble(ms);
}

/* ---- planes the door makes, emulated cells, figures and reset -------------------------------- */

/* plane_new(shape, dtype_code, dtype_bits, kind=EG_MEM_HOST, flags=0, device=EG_DEVICE_DEFAULT): a
 * plane the door owns on the member `device` names; the dtype is the DLPack code (kDLInt 0, kDLUInt
 * 1, kDLFloat 2, kDLBool 6) and bit width. */
static PyObject* m_plane_new(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "shape", "dtype_code", "dtype_bits", "kind", "flags", "device", NULL };
    Door* d              = (Door*)self;
    PyObject *oshape, *ocode, *obits, *oflags = NULL;
    uint32_t code, bits, flags = 0;
    int kind = EG_MEM_HOST, device = EG_DEVICE_DEFAULT;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "OOO|iOi", names, &oshape, &ocode, &obits, &kind, &oflags, &device)
        || arg_u32(ocode, "dtype_code", &code) < 0 || arg_u32(obits, "dtype_bits", &bits) < 0
        || (oflags && arg_u32(oflags, "flags", &flags) < 0) || !door_ready(d))
        return NULL;
    void* shape;
    Py_ssize_t ndim;
    if (seq_ints(oshape, "shape", sizeof(int64_t), &shape, &ndim) < 0)
        return NULL;
    struct eg_plane_desc desc = { .struct_size = sizeof desc,
        .flags                                 = flags,
        .kind                                  = kind,
        .ndim                                  = (int32_t)ndim,
        .dtype_code                            = code,
        .dtype_bits                            = bits,
        .shape                                 = shape,
        .device                                = device };
    eg_plane* plane           = NULL;
    PyObject* res             = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_plane_new(d->ctx, &desc, &plane))) == 0)
        res = handle_make(d, KIND_PLANE, plane);
    PyMem_Free(shape);
    return res;
}

/* The release of an export, without the interpreter lock: the door's deleter waits for a call in
 * progress on the context, and that call may be waiting for the interpreter lock. The caller may
 * hold it (a consumer's array dropped), may have released it (inside a door call, which runs the
 * deleter of a tensor it wrapped) or may be a thread of the framework with no Python state; taking
 * it first, which nests when this thread holds it, makes the three alike. */
static void export_drop(struct DLManagedTensorVersioned* tensor)
{
    PyGILState_STATE held   = PyGILState_Ensure();
    PyThreadState* released = PyEval_SaveThread();
    tensor->deleter(tensor);
    PyEval_RestoreThread(released);
    PyGILState_Release(held);
}

/* An export as its consumer holds it: the door's tensor behind a deleter that goes through
 * export_drop, whichever deleter the consumer's code calls. */
typedef struct {
    struct DLManagedTensorVersioned form; /* first: the deleter's argument is the record */
    struct DLManagedTensorVersioned* tensor;
    Backend* backend; /* held, with a strong reference: the library of tensor's deleter */
} ExportRecord;

/* The library's deleter runs first, in its library, which the record's hold keeps mapped; the
 * hold ends after it returns. */
static void export_record_release(struct DLManagedTensorVersioned* form)
{
    ExportRecord* record = (ExportRecord*)form;
    export_drop(record->tensor);
    PyGILState_STATE held = PyGILState_Ensure();
    backend_unhold(record->backend);
    Py_DECREF((PyObject*)record->backend);
    PyGILState_Release(held);
    free(record);
}

/* The record over `tensor`, an export of a context of `d`, which it takes: released here when no
 * record is made. The record holds the Door's backend until its deleter has run. */
static struct DLManagedTensorVersioned* export_record(
    Door* d, struct DLManagedTensorVersioned* tensor)
{
    ExportRecord* record = malloc(sizeof *record);
    if (!record || backend_hold(d->backend) < 0) {
        if (!record)
            PyErr_NoMemory();
        free(record);
        export_drop(tensor);
        return NULL;
    }
    record->form             = *tensor;
    record->form.manager_ctx = record;
    record->form.deleter     = export_record_release;
    record->tensor           = tensor;
    record->backend          = (Backend*)Py_NewRef((PyObject*)d->backend);
    return &record->form;
}

/* Frees the tensor of a capsule nobody consumed (a consumer renames the capsule and owns it). */
static void dlpack_capsule_destructor(PyObject* capsule)
{
    if (!PyCapsule_IsValid(capsule, DLPACK_NAME))
        return;
    struct DLManagedTensorVersioned* tensor = PyCapsule_GetPointer(capsule, DLPACK_NAME);
    tensor->deleter(tensor);
}

/* A versioned export presented in the form from before DLPack 1.0: `form` views the same memory,
 * shape and strides, and its deleter releases the export. */
typedef struct {
    DLManagedTensor form; /* first: the deleter's argument is the record */
    struct DLManagedTensorVersioned* tensor;
} LegacyExport;

static void legacy_export_release(DLManagedTensor* form)
{
    LegacyExport* record = (LegacyExport*)form;
    record->tensor->deleter(record->tensor);
    free(record);
}

static void legacy_capsule_destructor(PyObject* capsule)
{
    if (!PyCapsule_IsValid(capsule, DLPACK_LEGACY))
        return;
    DLManagedTensor* form = PyCapsule_GetPointer(capsule, DLPACK_LEGACY);
    form->deleter(form);
}

/* The `dltensor` capsule over `tensor`, which it takes: released here when no capsule is made.
 * The legacy form states no flags, so a read-only tensor is refused rather than shown writable. */
static PyObject* legacy_capsule(struct DLManagedTensorVersioned* tensor)
{
    LegacyExport* record = NULL;
    if (tensor->flags & DLPACK_FLAG_BITMASK_READ_ONLY) {
        PyErr_SetString(PyExc_BufferError,
            "plane_dlpack: the plane is read-only and a DLPack capsule from before 1.0 cannot say "
            "so; ask with max_version=(1, 0) or above");
    } else if (!(record = malloc(sizeof *record))) {
        PyErr_NoMemory();
    } else {
        *record           = (LegacyExport){ .form
            = { .dl_tensor = tensor->dl_tensor, .deleter = legacy_export_release },
            .tensor = tensor };
        PyObject* capsule = PyCapsule_New(&record->form, DLPACK_LEGACY, legacy_capsule_destructor);
        if (capsule)
            return capsule;
        free(record);
    }
    tensor->deleter(tensor);
    return NULL;
}

/* Whether a consumer that states `max_version` (None: none) reads the versioned capsule:
 * 1 or 0, or -1 with a Python error set. */
static int reads_versioned(PyObject* max_version)
{
    int major = 0, minor = 0;
    if (max_version == Py_None)
        return 0;
    if (!PyTuple_Check(max_version)) {
        PyErr_SetString(PyExc_TypeError, "max_version is a (major, minor) tuple or None");
        return -1;
    }
    if (!PyArg_ParseTuple(max_version, "ii", &major, &minor))
        return -1;
    return major >= 1;
}

/* plane_dlpack(plane, max_version=None): a capsule over the plane's memory in the form the
 * consumer asked for: `dltensor_versioned` for a max_version of (1, 0) or above, else `dltensor`.
 * The tensor holds its own reference, so the plane handle may be freed at once; its deleter runs
 * once, from the consumer or from the capsule if it is dropped unconsumed. */
static PyObject* m_plane_dlpack(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "plane", "max_version", NULL };
    Door* d              = (Door*)self;
    PyObject *oplane, *max_version = Py_None;
    void* plane;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|O", names, &oplane, &max_version)
        || !door_ready(d) || handle_ptr(d, oplane, KIND_PLANE, &plane) < 0)
        return NULL;
    int versioned = reads_versioned(max_version);
    if (versioned < 0)
        return NULL;
    struct DLManagedTensorVersioned* tensor = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_plane_dlpack(d->ctx, plane, &tensor))) < 0)
        return NULL;
    if (!(tensor = export_record(d, tensor)))
        return NULL;
    if (!versioned)
        return legacy_capsule(tensor);
    PyObject* capsule = PyCapsule_New(tensor, DLPACK_NAME, dlpack_capsule_destructor);
    if (!capsule)
        tensor->deleter(tensor);
    return capsule;
}

/* ---- host nodes ---------------------------------------------------------------------------- */

/* A host node's callables, one Python object the collector can see: `fn(views)` and, when given,
 * `vjp(primals, adjoints_in, adjoints_out)`. The door reaches it only through a weak reference
 * (HostNode::weak); the handles through which it can run the node hold it in `keeps` (the rule at
 * Handle). The collector clears the members of an unreachable one, and `release` clears them when
 * the door drops the node. Nothing reads `fn` or `vjp` of one it does not hold a counted reference
 * to (check 9 of the generator keeps the reads to the functions below). */
typedef struct {
    PyObject_HEAD PyObject* fn;
    PyObject* vjp;
    PyObject* weaklist;
} Callables;

static PyTypeObject* callables_type = NULL;

static int Callables_traverse(PyObject* o, visitproc visit, void* arg)
{
    Callables* c = (Callables*)o;
    Py_VISIT(Py_TYPE(o));
    Py_VISIT(c->fn);
    Py_VISIT(c->vjp);
    return 0;
}

/* The members are dropped after both are taken out: dropping one may run Python code. */
static int Callables_clear(PyObject* o)
{
    Callables* c  = (Callables*)o;
    PyObject* fn  = c->fn;
    PyObject* vjp = c->vjp;
    c->fn         = NULL;
    c->vjp        = NULL;
    Py_XDECREF(fn);
    Py_XDECREF(vjp);
    return 0;
}

static void Callables_dealloc(PyObject* o)
{
    PyTypeObject* t = Py_TYPE(o);
    PyObject_GC_UnTrack(o);
    PyObject_ClearWeakRefs(o);
    Callables_clear(o);
    ((freefunc)PyType_GetSlot(t, Py_tp_free))(o);
    Py_DECREF((PyObject*)t);
}

static PyMemberDef callables_members[] = {
    { "__weaklistoffset__", Py_T_PYSSIZET, offsetof(Callables, weaklist), Py_READONLY, NULL },
    { NULL, 0, 0, 0, NULL },
};
static PyType_Slot callables_slots[]
    = { { Py_tp_dealloc, (void*)Callables_dealloc }, { Py_tp_traverse, (void*)Callables_traverse },
          { Py_tp_clear, (void*)Callables_clear }, { Py_tp_members, callables_members }, { 0, 0 } };
static PyType_Spec callables_spec = { "_aerie.Callables", sizeof(Callables), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION
        | Py_TPFLAGS_HAVE_GC,
    callables_slots };

/* The callables of a node made of `fn` and `vjp` (borrowed; vjp may be NULL), or NULL with the
 * exception set. */
static PyObject* callables_make(PyObject* fn, PyObject* vjp)
{
    Callables* c = (Callables*)PyType_GenericAlloc(callables_type, 0);
    if (!c)
        return NULL;
    Py_INCREF(fn);
    c->fn = fn;
    Py_XINCREF(vjp);
    c->vjp = vjp;
    return (PyObject*)c;
}

/* What the door holds of a host node, handed to it as the node's `user`. The door runs the
 * callables on the thread that called it, which takes the interpreter lock for their span, and
 * drops the node, so runs `release`, on any thread. Plain malloc memory: `release` may run where
 * PyMem is not usable until the lock is taken. */
typedef struct HostNode {
    PyObject* weak; /* a weak reference to the node's Callables: the door owns none of them */
    PyObject* name; /* the node's name, for the refusal of a stale view */
    Door* door;     /* where a failure of a callable is kept, during a call on it; not owned */
} HostNode;

/* A counted reference to the node's callables, or NULL when the collector has already judged
 * them garbage (or the door released the node): the weak reference is cleared first, so no thread
 * takes a reference to an object the collector is clearing. The caller holds the interpreter
 * state. */
static PyObject* callables_hold(HostNode* node)
{
    /* calling a weak reference answers the referent with a reference taken for the caller, or None
     */
    PyObject* held = PyObject_CallNoArgs(node->weak);
    if (!held) {
        PyErr_Clear();
        return NULL;
    }
    if (held == Py_None) {
        Py_DECREF(held);
        return NULL;
    }
    return held;
}

/* Adds the counted reference `callables` (taken over, also when it is refused) to `k`, once. */
static int keeps_add(Keeps* k, PyObject* callables)
{
    for (Py_ssize_t i = 0; i < k->n; i++) {
        if (k->v[i] == callables) {
            Py_DECREF(callables);
            return 0;
        }
    }
    PyObject** grown = realloc(k->v, (size_t)(k->n + 1) * sizeof *grown);
    if (!grown) {
        Py_DECREF(callables);
        PyErr_NoMemory();
        return -1;
    }
    k->v         = grown;
    k->v[k->n++] = callables;
    return 0;
}

/* The runner or graph `to` can run what the handle `from` can: it keeps the same callables. */
static int keeps_copy(Keeps* to, const Handle* from)
{
    for (Py_ssize_t i = 0; i < from->n_keeps; i++) {
        Py_INCREF(from->keeps[i]);
        if (keeps_add(to, from->keeps[i]) < 0)
            return -1;
    }
    return 0;
}

/* Drops every reference of `k`; the list is empty after. */
static void keeps_drop(Keeps* k)
{
    PyObject** v = k->v;
    Py_ssize_t n = k->n;
    k->v         = NULL;
    k->n         = 0;
    for (Py_ssize_t i = 0; i < n; i++)
        Py_DECREF(v[i]);
    free(v);
}

/* A borrowed DLPack tensor of a plane, as the object a callable receives. It owns no memory and
 * is valid only while the callable runs: afterwards `tensor` is NULL and every use is refused. */
typedef struct {
    PyObject_HEAD struct DLManagedTensorVersioned* tensor;
    PyObject* node_name;
} HostView;

static PyTypeObject* host_view_type = NULL;

/* The deleter of the copy a `__dlpack__` call hands out: the copy is the whole allocation, and the
 * borrowed tensor it was made from is never touched. */
static void host_view_copy_free(struct DLManagedTensorVersioned* copy)
{
    free(copy);
}

/* The view as an exported DLPack 1.0 capsule: a copy of the borrowed tensor, shape and strides
 * included, that the consumer frees through its own deleter. */
static PyObject* HostView_dlpack(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "stream", "max_version", "dl_device", "copy", NULL };
    HostView* v          = (HostView*)self;
    PyObject *stream = Py_None, *max_version = Py_None, *dl_device = Py_None, *copy = Py_None;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "|$OOOO", names, &stream, &max_version, &dl_device, &copy))
        return NULL;
    if (!v->tensor) {
        PyErr_Format(PyExc_ValueError,
            "host node %S: this view is valid only during the call of the node's function",
            v->node_name);
        return NULL;
    }
    int versioned = reads_versioned(max_version);
    if (versioned == 0)
        PyErr_SetString(PyExc_BufferError, "a host node view is exported as DLPack 1.0 only");
    if (versioned < 1)
        return NULL;
    const DLTensor* t = &v->tensor->dl_tensor;
    if (dl_device != Py_None) {
        int type, id;
        if (!PyArg_ParseTuple(dl_device, "ii", &type, &id))
            return NULL;
        if (type != (int)t->device.device_type || id != t->device.device_id) {
            PyErr_SetString(PyExc_BufferError, "a host node view cannot move to another device");
            return NULL;
        }
    }
    if (copy == Py_True) {
        PyErr_SetString(PyExc_BufferError, "a host node view is lent, never copied");
        return NULL;
    }
    size_t dims                          = (size_t)t->ndim * (t->strides ? 2 : 1);
    struct DLManagedTensorVersioned* out = malloc(sizeof *out + dims * sizeof(int64_t));
    if (!out)
        return PyErr_NoMemory();
    *out             = *v->tensor;
    out->manager_ctx = NULL;
    out->deleter     = host_view_copy_free;
    int64_t* axes    = (int64_t*)(out + 1);
    memcpy(axes, t->shape, (size_t)t->ndim * sizeof(int64_t));
    out->dl_tensor.shape = axes;
    if (t->strides) {
        memcpy(axes + t->ndim, t->strides, (size_t)t->ndim * sizeof(int64_t));
        out->dl_tensor.strides = axes + t->ndim;
    }
    PyObject* capsule = PyCapsule_New(out, DLPACK_NAME, dlpack_capsule_destructor);
    if (!capsule)
        free(out);
    (void)stream;
    return capsule;
}

static PyObject* HostView_device(PyObject* self, PyObject* unused)
{
    (void)unused;
    HostView* v = (HostView*)self;
    if (!v->tensor) {
        PyErr_Format(PyExc_ValueError,
            "host node %S: this view is valid only during the call of the node's function",
            v->node_name);
        return NULL;
    }
    return Py_BuildValue("(ii)", (int)v->tensor->dl_tensor.device.device_type,
        (int)v->tensor->dl_tensor.device.device_id);
}

static PyMethodDef host_view_methods[] = {
    { "__dlpack__", KEYWORD_CALL(HostView_dlpack), METH_VARARGS | METH_KEYWORDS, NULL },
    { "__dlpack_device__", HostView_device, METH_NOARGS, NULL },
    { NULL, NULL, 0, NULL },
};

static void HostView_dealloc(PyObject* o)
{
    PyTypeObject* t = Py_TYPE(o);
    Py_XDECREF(((HostView*)o)->node_name);
    ((freefunc)PyType_GetSlot(t, Py_tp_free))(o);
    Py_DECREF((PyObject*)t);
}

static PyType_Slot host_view_slots[] = { { Py_tp_dealloc, (void*)HostView_dealloc },
    { Py_tp_methods, host_view_methods }, { 0, 0 } };
static PyType_Spec host_view_spec    = { "_aerie.HostView", sizeof(HostView), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    host_view_slots };

/* The list of the views of `n` borrowed tensors (None for a NULL entry); every view made is also
 * appended to `made`, which the caller invalidates after the call. */
static PyObject* host_view_list(
    HostNode* node, int32_t n, struct DLManagedTensorVersioned* const* tensors, PyObject* made)
{
    PyObject* list = PyList_New(n);
    for (int32_t i = 0; list && i < n; i++) {
        PyObject* item = Py_None;
        Py_INCREF(item);
        if (tensors[i]) {
            Py_DECREF(item);
            HostView* v = (HostView*)PyType_GenericAlloc(host_view_type, 0);
            item        = (PyObject*)v;
            if (v) {
                v->tensor = tensors[i];
                Py_INCREF(node->name);
                v->node_name = node->name;
                if (PyList_Append(made, item) < 0)
                    Py_CLEAR(item);
            }
        }
        if (!item || PyList_SetItem(list, i, item) < 0)
            Py_CLEAR(list);
    }
    return list;
}

/* Calls the node's callable (`vjp` selects the reverse's, else the forward's) with `lists` (each a
 * list of n borrowed tensors, or NULL entries) as views, under the interpreter lock its caller
 * took; the views are invalidated afterwards. Zero when it returned; else 1, with the exception it
 * raised kept on the node's Door for the FAULT the door answers. The callables are held for the
 * call through the weak reference (callables_hold): a collector that judged them garbage cleared
 * it first, and the call is refused by name instead of running what is being cleared. */
static int32_t host_call_python(HostNode* node, int vjp, int32_t n,
    struct DLManagedTensorVersioned* const* const* lists, int n_lists)
{
    PyObject* held     = callables_hold(node);
    PyObject* callable = held ? (vjp ? ((Callables*)held)->vjp : ((Callables*)held)->fn) : NULL;
    if (!callable) {
        Py_XDECREF(held);
        PyErr_Format(PyExc_RuntimeError,
            "host node '%U': its callables were released by the garbage collector with the cycle "
            "they were part of",
            node->name);
        kept_store(node->door);
        return 1;
    }
    /* the call's own reference: the callables may be cleared while the callable runs */
    Py_INCREF(callable);
    Py_DECREF(held);
    PyObject* made      = PyList_New(0);
    PyObject* call_args = PyTuple_New(n_lists);
    for (int i = 0; made && call_args && i < n_lists; i++) {
        PyObject* list = host_view_list(node, n, lists[i], made);
        if (!list)
            Py_CLEAR(call_args);
        else
            PyTuple_SetItem(call_args, i, list);
    }
    PyObject* result = call_args ? PyObject_CallObject(callable, call_args) : NULL;
    for (Py_ssize_t i = 0; made && i < PyList_Size(made); i++)
        ((HostView*)PyList_GetItem(made, i))->tensor = NULL;
    Py_XDECREF(made);
    Py_XDECREF(call_args);
    int32_t status = 0;
    if (!result) {
        kept_store(node->door);
        status = 1;
    }
    Py_XDECREF(result);
    Py_DECREF(callable);
    return status;
}

/* The door's callbacks of a host node run on whatever thread calls the door: each takes the
 * interpreter lock in its first statement, before anything of the node is read. */
static int32_t host_fn_trampoline(
    void* user, int32_t n, struct DLManagedTensorVersioned* const* planes)
{
    PyGILState_STATE gil = PyGILState_Ensure();
    int32_t status       = host_call_python(user, 0, n, &planes, 1);
    PyGILState_Release(gil);
    return status;
}

static int32_t host_vjp_trampoline(void* user, int32_t n,
    struct DLManagedTensorVersioned* const* primals,
    struct DLManagedTensorVersioned* const* adjoints_in,
    struct DLManagedTensorVersioned* const* adjoints_out)
{
    PyGILState_STATE gil                                   = PyGILState_Ensure();
    struct DLManagedTensorVersioned* const* const lists[3] = { primals, adjoints_in, adjoints_out };
    int32_t status                                         = host_call_python(user, 1, n, lists, 3);
    PyGILState_Release(gil);
    return status;
}

/* Drops the node, once, when the door drops its last reference to it: at a free, or at the end of
 * the last graph that recorded it, on whatever thread. The door can never run it again, so its
 * callables are released here, whoever still holds the object. */
static void host_release_trampoline(void* user)
{
    PyGILState_STATE gil = PyGILState_Ensure();
    HostNode* node       = user;
    PyObject* held       = callables_hold(node);
    if (held) {
        Callables_clear(held);
        Py_DECREF(held);
    }
    Py_DECREF(node->weak);
    Py_DECREF(node->name);
    PyGILState_Release(gil);
    free(node);
}

/* host_node(name, fn, vjp=None, flags=0): a node that runs the Python callable `fn(views)` where a
 * launch would run (`views`: a list with one view per plane declared at host_call), and, when `vjp`
 * is given, reverses through it as `vjp(primals, adjoints_in, adjoints_out)` (three such lists, an
 * entry None where the door gives none). `flags` is the door's own: EG_HOST_NODE_NOT_BITWISE says
 * the reverse is not bit-reproducible. A view is a DLPack producer valid only during the call. */
static PyObject* m_host_node(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "name", "fn", "vjp", "flags", NULL };
    Door* d              = (Door*)self;
    const char* text;
    PyObject *fn, *vjp = Py_None, *oflags = NULL;
    uint32_t flags = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "sO|OO", names, &text, &fn, &vjp, &oflags)
        || (oflags && arg_u32(oflags, "flags", &flags) < 0) || !door_ready(d))
        return NULL;
    if (!PyCallable_Check(fn) || (vjp != Py_None && !PyCallable_Check(vjp))) {
        PyErr_SetString(PyExc_TypeError, "host_node: fn and vjp must be callable");
        return NULL;
    }
    PyObject* name      = PyUnicode_FromString(text);
    PyObject* callables = name ? callables_make(fn, vjp == Py_None ? NULL : vjp) : NULL;
    PyObject* weak      = callables ? PyWeakref_NewRef(callables, NULL) : NULL;
    HostNode* node      = weak ? calloc(1, sizeof *node) : NULL;
    if (weak && !node)
        PyErr_NoMemory();
    if (!node) {
        Py_XDECREF(weak);
        Py_XDECREF(callables);
        Py_XDECREF(name);
        return NULL;
    }
    node->weak                    = weak;
    node->name                    = name;
    node->door                    = d;
    struct eg_host_node_desc desc = { .struct_size = sizeof desc,
        .flags                                     = flags,
        .name                                      = text,
        .fn                                        = host_fn_trampoline,
        .vjp                                       = vjp != Py_None ? host_vjp_trampoline : NULL,
        .user                                      = node,
        .release                                   = host_release_trampoline };
    eg_host_node* made            = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_host_node_new(d->ctx, &desc, &made))) < 0) {
        Py_DECREF(weak);
        Py_DECREF(callables);
        Py_DECREF(name);
        free(node);
        return NULL;
    }
    /* the node's own handle keeps the callables (the reference of `callables` is given to it) */
    Keeps keeps = { NULL, 0 };
    if (keeps_add(&keeps, callables) < 0) {
        WITHOUT_GIL(d->fn.eg_host_node_free(d->ctx, made));
        return NULL;
    }
    PyObject* handle = handle_make_keeping(d, KIND_HOST_NODE, made, keeps);
    if (handle)
        atomic_store(&((Handle*)handle)->node, node);
    return handle;
}

/* The open recording keeps the callables of the node it has just called: the recording is one of
 * the things through which the door can run the node, so it holds them until the graph it ends in
 * takes them. 0, or -1 with the refusal raised. */
static int host_call_records(Door* d, Handle* node_handle)
{
    HostNode* node = atomic_load(&node_handle->node);
    PyObject* held = node ? callables_hold(node) : NULL;
    if (!held) {
        PyErr_SetString(PyExc_RuntimeError,
            "host_call: the callables of the node were released before the recording could keep "
            "them");
        return -1;
    }
    return keeps_add(&d->recorded, held);
}

/* host_call(node, planes, access): runs the node now, or records it inside a recording; `access`
 * has one entry per plane: EG_ACCESS_READ, EG_ACCESS_WRITE, or both added. A callable that raised
 * leaves its own exception as the result. */
static PyObject* m_host_call(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *onode, *oplanes, *oaccess;
    void* node;
    void** planes = NULL;
    void* access  = NULL;
    Py_ssize_t n_planes, n_access;
    PyObject* res = NULL;
    if (!PyArg_ParseTuple(args, "OOO", &onode, &oplanes, &oaccess) || !door_ready(d)
        || handle_ptr(d, onode, KIND_HOST_NODE, &node) < 0
        || seq_handles(d, oplanes, KIND_PLANE, &planes, &n_planes) < 0
        || seq_ints(oaccess, "access", sizeof(uint32_t), &access, &n_access) < 0)
        goto done;
    if (n_planes != n_access) {
        PyErr_SetString(PyExc_ValueError, "host_call: planes and access differ in length");
        goto done;
    }
    /* The recording keeps the callables BEFORE the door call: the call runs without the section,
     * and another thread's record_end in that span would take the list without them. When the call
     * is refused the keep stays until the recording ends (a graph keeping a callable it cannot run
     * is harmless). */
    if (!recording_owned(d, "host_call")
        || (d->recording && host_call_records(d, (Handle*)onode) < 0))
        goto done;
    if (door_check(d,
            WITHOUT_GIL(d->fn.eg_host_call(d->ctx, node, (int32_t)n_planes,
                (eg_plane* const*)planes, (const uint32_t*)access)))
        == 0) {
        Py_INCREF(Py_None);
        res = Py_None;
    }
done:
    PyMem_Free(planes);
    PyMem_Free(access);
    return res;
}

/* record_child_graph(name, graph, planes, access, owner, *, vjp=0, vjp_planes=(), vjp_of=(),
 * vjp_role=(), vjp_owner=None, flags=0): records `graph`, a driver graph another library captured,
 * as one child node of the open recording, with `vjp` its reverse; `access` has one entry per
 * plane, `vjp_of` and `vjp_role` one per vjp plane. owner, and vjp_owner (given exactly when vjp
 * is), are kept by the recording, then by its graph (the rule at Handle). Only the thread that
 * began the recording adds to it. None, or the refusal raised. */
static PyObject* m_record_child_graph(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "name", "graph", "planes", "access", "owner", "vjp", "vjp_planes",
        "vjp_of", "vjp_role", "vjp_owner", "flags", NULL };
    Door* d              = (Door*)self;
    const char* name;
    PyObject *ograph, *oplanes, *oaccess, *owner, *ovjp = NULL, *ovjp_planes = NULL;
    PyObject *ovjp_of = NULL, *ovjp_role = NULL, *vjp_owner = Py_None, *oflags = NULL;
    uint64_t graph, vjp = 0;
    uint32_t flags = 0;
    void **planes = NULL, **vjp_planes = NULL;
    void *access = NULL, *vjp_of = NULL, *vjp_role = NULL;
    Py_ssize_t n_planes = 0, n_access = 0, n_vjp_planes = 0, n_vjp_of = 0, n_vjp_role = 0;
    PyObject* res = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "sOOOO|$OOOOOO", names, &name, &ograph, &oplanes,
            &oaccess, &owner, &ovjp, &ovjp_planes, &ovjp_of, &ovjp_role, &vjp_owner, &oflags)
        || arg_size(ograph, "graph", &graph) < 0 || (ovjp && arg_size(ovjp, "vjp", &vjp) < 0)
        || (oflags && arg_u32(oflags, "flags", &flags) < 0))
        goto done;
    if (owner == Py_None) {
        PyErr_SetString(
            PyExc_TypeError, "record_child_graph: owner is the object that keeps the graph alive");
        goto done;
    }
    if ((vjp != 0) != (vjp_owner != Py_None)) {
        PyErr_SetString(PyExc_TypeError,
            vjp ? "record_child_graph: vjp_owner is the object that keeps the vjp graph alive"
                : "record_child_graph: vjp_owner without vjp; pass it with the vjp graph it keeps "
                  "alive");
        goto done;
    }
    if (!door_ready(d) || seq_handles(d, oplanes, KIND_PLANE, &planes, &n_planes) < 0
        || seq_handles(d, ovjp_planes, KIND_PLANE, &vjp_planes, &n_vjp_planes) < 0
        || seq_words(oaccess, "access", &access, &n_access) < 0
        || seq_ints(ovjp_of, "vjp_of", sizeof(int32_t), &vjp_of, &n_vjp_of) < 0
        || seq_words(ovjp_role, "vjp_role", &vjp_role, &n_vjp_role) < 0)
        goto done;
    if (n_planes != n_access) {
        PyErr_SetString(PyExc_ValueError, "record_child_graph: planes and access differ in length");
        goto done;
    }
    if (n_vjp_planes != n_vjp_of || n_vjp_planes != n_vjp_role) {
        PyErr_SetString(PyExc_ValueError,
            "record_child_graph: vjp_planes, vjp_of and vjp_role differ in length");
        goto done;
    }
    if (!d->recording) {
        PyErr_SetString(PyExc_RuntimeError, "record_child_graph: no recording is open");
        goto done;
    }
    if (!recording_owned(d, "record_child_graph"))
        goto done;
    /* The recording keeps both owners BEFORE the door call, as host_call keeps a node's callables:
     * the call runs without the section, and another thread's record_end in that span would take
     * the list without them. When the call is refused the keeps stay until the recording ends. */
    if (keeps_add(&d->recorded, Py_NewRef(owner)) < 0
        || (vjp_owner != Py_None && keeps_add(&d->recorded, Py_NewRef(vjp_owner)) < 0))
        goto done;
    struct eg_child_graph_desc desc = { .struct_size = sizeof desc,
        .flags                                       = flags,
        .graph                                       = graph,
        .vjp                                         = vjp,
        .name                                        = name,
        .planes                                      = (eg_plane* const*)planes,
        .access                                      = (const uint32_t*)access,
        .vjp_planes                                  = (eg_plane* const*)vjp_planes,
        .vjp_of                                      = (const int32_t*)vjp_of,
        .vjp_role                                    = (const uint32_t*)vjp_role,
        .n_planes                                    = (int32_t)n_planes,
        .n_vjp_planes                                = (int32_t)n_vjp_planes };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_record_child_graph(d->ctx, &desc))) == 0)
        res = Py_NewRef(Py_None);
done:
    PyMem_Free(planes);
    PyMem_Free(vjp_planes);
    PyMem_Free(access);
    PyMem_Free(vjp_of);
    PyMem_Free(vjp_role);
    return res;
}

/* The bytes of an emulated conversion's input: whole items of `item` bytes, aligned as the door
 * reads them. On a refusal an exception is set and the buffer is not held. */
static int emulated_input(PyObject* obj, Py_buffer* view, const char* name, uint32_t item)
{
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) < 0)
        return -1;
    if (view->len % item != 0 || (uintptr_t)view->buf % 8 != 0) {
        PyErr_Format(PyExc_ValueError,
            "%s: the input is whole %u-byte items at an 8-byte aligned address; got %zd bytes",
            name, (unsigned)item, view->len);
        PyBuffer_Release(view);
        return -1;
    }
    return 0;
}

/* The bytes of one emulated real and of one emulated partial sum, as the door states them. */
static int emulated_layout(Door* d, uint32_t* cell, uint32_t* partial)
{
    return door_check(d, WITHOUT_GIL(d->fn.eg_emulated_layout(d->ctx, cell, partial)));
}

/* emulated_layout(): (the bytes of one emulated real, the bytes of one emulated partial sum). */
static PyObject* m_emulated_layout(PyObject* self, PyObject* args)
{
    Door* d       = (Door*)self;
    uint32_t cell = 0, partial = 0;
    (void)args;
    if (!door_ready(d) || emulated_layout(d, &cell, &partial) < 0)
        return NULL;
    return Py_BuildValue("(II)", (unsigned)cell, (unsigned)partial);
}

/* emulated_pack(values): the bytes of the emulated cells of the float64 values, given as the
 * bytes of an array of float64 (any object with the buffer protocol). The result holds
 * cell-bytes per value, as the door states it. */
static PyObject* m_emulated_pack(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* source;
    Py_buffer view;
    uint32_t cell = 0, partial = 0;
    if (!PyArg_ParseTuple(args, "O", &source) || !door_ready(d)
        || emulated_layout(d, &cell, &partial) < 0
        || emulated_input(source, &view, "emulated_pack", 8) < 0)
        return NULL;
    uint64_t n         = (uint64_t)(view.len / 8);
    uint64_t out_bytes = n * cell;
    PyObject* res      = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)out_bytes);
    if (res
        && door_check(d,
               WITHOUT_GIL(d->fn.eg_emulated_pack(
                   d->ctx, (const double*)view.buf, n, PyBytes_AsString(res), out_bytes)))
            < 0)
        Py_CLEAR(res);
    PyBuffer_Release(&view);
    return res;
}

/* emulated_unpack(cells): the bytes of the float64 of each emulated cell, given as the bytes of
 * an array of cells (any object with the buffer protocol). */
static PyObject* m_emulated_unpack(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* source;
    Py_buffer view;
    uint32_t cell = 0, partial = 0;
    if (!PyArg_ParseTuple(args, "O", &source) || !door_ready(d)
        || emulated_layout(d, &cell, &partial) < 0
        || emulated_input(source, &view, "emulated_unpack", cell) < 0)
        return NULL;
    uint64_t n    = (uint64_t)view.len / cell;
    PyObject* res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n * 8));
    if (res
        && door_check(d,
               WITHOUT_GIL(d->fn.eg_emulated_unpack(
                   d->ctx, view.buf, (uint64_t)view.len, (double*)PyBytes_AsString(res), n)))
            < 0)
        Py_CLEAR(res);
    PyBuffer_Release(&view);
    return res;
}

/* emulated_pack_scalar(x): the bytes of the emulated cell of one float64 value. */
static PyObject* m_emulated_pack_scalar(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    double x;
    uint32_t cell = 0, partial = 0;
    if (!PyArg_ParseTuple(args, "d", &x) || !door_ready(d)
        || emulated_layout(d, &cell, &partial) < 0)
        return NULL;
    PyObject* res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)cell);
    if (res
        && door_check(d,
               WITHOUT_GIL(d->fn.eg_emulated_pack_scalar(d->ctx, x, PyBytes_AsString(res), cell)))
            < 0)
        Py_CLEAR(res);
    return res;
}

/* plan_entry_figures(plan): what the driver reported for the plan's device function. */
static PyObject* m_plan_entry_figures(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    void* plan;
    struct eg_entry_figures f = { .struct_size = sizeof f };
    if (!PyArg_ParseTuple(args, "O", &oplan) || !door_ready(d)
        || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_plan_entry_figures(d->ctx, plan, &f))) < 0)
        return NULL;
    return Py_BuildValue("{s:I,s:i,s:i,s:i,s:i,s:i,s:i,s:i}", "flags", f.flags, "regs", f.regs,
        "max_threads", f.max_threads, "persist_regs", f.persist_regs, "persist_max_threads",
        f.persist_max_threads, "local_bytes", f.local_bytes, "shared_bytes", f.shared_bytes,
        "const_bytes", f.const_bytes);
}

/* Sets dict[key] to the integer `value`; -1 with a Python error set when that fails. */
static int dict_set_int64(PyObject* dict, const char* key, int64_t value)
{
    PyObject* number = PyLong_FromLongLong(value);
    if (!number)
        return -1;
    int status = PyDict_SetItemString(dict, key, number);
    Py_DECREF(number);
    return status;
}

/* plan_counters(plan): the plan's counters now: `finished` and `steps` (None when the unit has
 * none) and `mix`, the mix counters of every dispatch group that picks its branch at run time, in
 * the unit's dispatch order. */
static PyObject* m_plan_counters(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* oplan;
    void* plan;
    struct eg_plan_counters c = { .struct_size = sizeof c };
    int32_t n_mix             = 0;
    if (!PyArg_ParseTuple(args, "O", &oplan) || !door_ready(d)
        || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_plan_counters(d->ctx, plan, &c, NULL, 0, &n_mix))) < 0)
        return NULL;
    uint32_t* mix = n_mix > 0 ? PyMem_Malloc((size_t)n_mix * sizeof *mix) : NULL;
    if (n_mix > 0 && !mix)
        return PyErr_NoMemory();
    if (n_mix > 0
        && door_check(d, WITHOUT_GIL(d->fn.eg_plan_counters(d->ctx, plan, &c, mix, n_mix, &n_mix)))
            < 0) {
        PyMem_Free(mix);
        return NULL;
    }
    PyObject* counts = PyTuple_New(n_mix);
    for (int32_t i = 0; counts && i < n_mix; ++i)
        PyTuple_SetItem(counts, i, PyLong_FromUnsignedLong(mix[i]));
    PyMem_Free(mix);
    if (!counts)
        return NULL;
    /* "O" takes its own reference of None; "N" hands over the one PyLong_FromLongLong made. */
    PyObject* res
        = Py_BuildValue("{s:O,s:O,s:N}", "finished", Py_None, "steps", Py_None, "mix", counts);
    if (res && c.finished >= 0 && dict_set_int64(res, "finished", c.finished) < 0)
        Py_CLEAR(res);
    if (res && c.steps >= 0 && dict_set_int64(res, "steps", c.steps) < 0)
        Py_CLEAR(res);
    return res;
}

/* runner_figures(runner): the mode and resolved launch of the runner's last run. */
static PyObject* m_runner_figures(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* orunner;
    void* runner;
    struct eg_runner_figures f = { .struct_size = sizeof f };
    if (!PyArg_ParseTuple(args, "O", &orunner) || !door_ready(d)
        || handle_ptr(d, orunner, KIND_RUNNER, &runner) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_runner_figures(d->ctx, runner, &f))) < 0)
        return NULL;
    return Py_BuildValue("{s:i,s:i,s:i,s:i,s:L,s:i,s:i}", "mode", f.mode, "block", f.block, "chunk",
        f.chunk, "steps_reverse", f.steps_reverse, "grid", (long long)f.grid, "reverse_passes",
        f.reverse_passes, "reverse_bitwise", f.reverse_bitwise);
}

static PyObject* m_runner_reset(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject* orunner;
    void* runner;
    if (!PyArg_ParseTuple(args, "O", &orunner) || !door_ready(d)
        || handle_ptr(d, orunner, KIND_RUNNER, &runner) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_runner_reset(d->ctx, runner))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* ---- transforms ---------------------------------------------------------------------------- */

/* fft_new(kind, norm, dtype_bits, shape, axes, flags=0): a transform plan. Complex data is a float
 * plane whose last axis has extent 2; `shape` counts complex elements (the real side for R2C and
 * C2R) and never that trailing 2. The kinds, norms and flags are the EG_FFT_ constants. */
static PyObject* m_fft_new(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "kind", "norm", "dtype_bits", "shape", "axes", "flags", NULL };
    Door* d              = (Door*)self;
    int kind, norm;
    uint32_t bits, flags = 0;
    PyObject *oshape, *oaxes, *obits, *oflags = NULL;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "iiOOO|O", names, &kind, &norm, &obits, &oshape, &oaxes, &oflags)
        || arg_u32(obits, "dtype_bits", &bits) < 0
        || (oflags && arg_u32(oflags, "flags", &flags) < 0) || !door_ready(d))
        return NULL;
    void *shape, *axes;
    Py_ssize_t ndim, n_axes;
    if (seq_ints(oshape, "shape", sizeof(int64_t), &shape, &ndim) < 0)
        return NULL;
    if (seq_ints(oaxes, "axes", sizeof(int32_t), &axes, &n_axes) < 0) {
        PyMem_Free(shape);
        return NULL;
    }
    struct eg_fft_desc desc = { .struct_size = sizeof desc,
        .flags                               = flags,
        .kind                                = kind,
        .norm                                = norm,
        .dtype_bits                          = bits,
        .ndim                                = (int32_t)ndim,
        .shape                               = shape,
        .n_axes                              = (int32_t)n_axes,
        .axes                                = axes };
    eg_fft* plan            = NULL;
    PyObject* res           = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_fft_new(d->ctx, &desc, &plan))) == 0)
        res = handle_make(d, KIND_FFT, plan);
    PyMem_Free(shape);
    PyMem_Free(axes);
    return res;
}

/* fft_run(plan, source, out): runs the plan once, source -> out, both plane handles. */
static PyObject* m_fft_run(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *oplan, *osource, *oout;
    void *plan, *source, *out;
    if (!PyArg_ParseTuple(args, "OOO", &oplan, &osource, &oout) || !door_ready(d)
        || handle_ptr(d, oplan, KIND_FFT, &plan) < 0
        || handle_ptr(d, osource, KIND_PLANE, &source) < 0
        || handle_ptr(d, oout, KIND_PLANE, &out) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_fft_run(d->ctx, plan, source, out))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* fft_free(plan): drops the caller's reference; a recording that runs the plan keeps it. */
static PyObject* m_fft_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_FFT);
}

/* ---- matrix products ----------------------------------------------------------------------- */

/* The two extents (rows, columns) of a stored shape. */
static int gemm_extents(PyObject* shape, int64_t* rows, int64_t* cols)
{
    void* v;
    Py_ssize_t n;
    if (seq_ints(shape, "shape", sizeof(int64_t), &v, &n) < 0)
        return -1;
    if (n != 2) {
        PyMem_Free(v);
        PyErr_SetString(PyExc_ValueError, "a stored shape is (rows, columns)");
        return -1;
    }
    *rows = ((int64_t*)v)[0];
    *cols = ((int64_t*)v)[1];
    PyMem_Free(v);
    return 0;
}

/* gemm_new(a_shape, b_shape, c_shape, dtype_bits, flags=0): C = op(A) op(B) over the STORED shapes
 * (rows, columns) of three row-major matrices; flags are the EG_GEMM_ constants. */
static PyObject* m_gemm_new(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "a_shape", "b_shape", "c_shape", "dtype_bits", "flags", NULL };
    Door* d              = (Door*)self;
    PyObject *oa, *ob, *oc, *obits, *oflags = NULL;
    uint32_t bits, flags = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OOOO|O", names, &oa, &ob, &oc, &obits, &oflags)
        || arg_u32(obits, "dtype_bits", &bits) < 0
        || (oflags && arg_u32(oflags, "flags", &flags) < 0) || !door_ready(d))
        return NULL;
    struct eg_gemm_desc desc = { .struct_size = sizeof desc, .flags = flags, .dtype_bits = bits };
    if (gemm_extents(oa, &desc.a_rows, &desc.a_cols) < 0
        || gemm_extents(ob, &desc.b_rows, &desc.b_cols) < 0
        || gemm_extents(oc, &desc.c_rows, &desc.c_cols) < 0)
        return NULL;
    eg_gemm* gemm = NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_gemm_new(d->ctx, &desc, &gemm))) < 0)
        return NULL;
    return handle_make(d, KIND_GEMM, gemm);
}

/* gemm_run(gemm, a, b, c): runs the product once over three plane handles. */
static PyObject* m_gemm_run(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    PyObject *ogemm, *oa, *ob, *oc;
    void *gemm, *a, *b, *c;
    if (!PyArg_ParseTuple(args, "OOOO", &ogemm, &oa, &ob, &oc) || !door_ready(d)
        || handle_ptr(d, ogemm, KIND_GEMM, &gemm) < 0 || handle_ptr(d, oa, KIND_PLANE, &a) < 0
        || handle_ptr(d, ob, KIND_PLANE, &b) < 0 || handle_ptr(d, oc, KIND_PLANE, &c) < 0)
        return NULL;
    if (door_check(d, WITHOUT_GIL(d->fn.eg_gemm_run(d->ctx, gemm, a, b, c))) < 0)
        return NULL;
    Py_RETURN_NONE;
}

/* gemm_free(gemm): drops the caller's reference; a host recording that runs it keeps it. */
static PyObject* m_gemm_free(PyObject* self, PyObject* args)
{
    return handle_free(self, args, KIND_GEMM);
}

/* ---- launch recipes: the foreign-function handler ------------------------------------------- */

/* A framework that runs compiled programs (XLA, through jax) calls one handler of this module for
 * every kernel. A recipe states what one call runs: the plan of the kernel and which slot each of
 * the call's buffers binds. The call names its recipe by number, and a number names a FAMILY: the
 * members are the recipes of one convention, one per card, so a lowered program holds no address
 * and no card. The handler runs on the framework's thread without the interpreter lock: it calls
 * no Python API, and it uses the Door, the plan and the arrays below only while the member
 * stands, which the references taken at registration and the locks below guarantee. */

typedef struct {
    Door* door;        /* strong reference */
    Handle* plan;      /* strong reference; the door's plan is not freed under the recipe */
    int32_t device;    /* eg_ctx_info.device: the card the member runs on, -1 on a host */
    eg_plan* plan_ptr; /* the door pointer of the plan, read once under the interpreter lock */
    int32_t n_args;    /* operands come first among the buffers, then the results */
    int32_t n_buffers; /* operands and results */
    int32_t n_clear;
    int32_t n_alias;
    int32_t device_type; /* DLPack device type of the planes: the context's, kDLCPU on a host */
    /* One block of integers holds slots, bind_slots, clear, alias_from and alias_to in turn. */
    int32_t* slots;      /* per buffer: the plan slot it binds, -1: none (an aliased operand, or one
                            unread) */
    int32_t* clear;      /* slots of the results cleared before each launch */
    int32_t* alias_from; /* per alias: the operand's buffer index */
    int32_t* alias_to;   /* per alias: the result's buffer index */
    /* The working arrays of one call, used only while the door's launch lock is held. */
    const XLA_FFI_Buffer** buffers;
    eg_plane** planes;
    int32_t* bind_slots;
    eg_plane** bind_planes;
    int32_t n_bound; /* slots the call bound to the framework's buffers, unbound at its end */
} Recipe;

/* The members of one number: one convention, one library, at most one member per card. A host
 * family has its one member at 0; a device family holds the member of card k at members[k]. The
 * array is grown only under the write lock, so a call, which holds the read lock, never sees it
 * move. */
typedef struct {
    int64_t number;       /* what the call's attribute names: the caller's key, or one made here */
    Backend* backend;     /* the library the members run on; each member's Door holds it alive */
    int32_t device_type;  /* DLPack device type of the members' planes */
    Recipe** members;     /* by card; NULL where the family has none */
    int32_t capacity;     /* length of members */
    int32_t member_count; /* members present; the family is freed with its last */
} Family;

/* The table holds the live families, each under its number. A number made here is never given
 * twice, so a freed one is refused, never answered by another family; a number the caller chose
 * (its key) is free again once its family is freed. A call holds the read lock for its whole run,
 * so a member is freed only when no call is running it. The table is searched in order: a process
 * holds a handful of families. */
static pthread_rwlock_t recipe_lock = PTHREAD_RWLOCK_INITIALIZER;
static Family** recipe_table        = NULL;
static size_t recipe_count          = 0;
static size_t recipe_capacity       = 0;
static int64_t recipe_next          = 0; /* the next number made here */

/* The live family of a number, or NULL; the caller holds the lock. */
static Family* recipe_find(int64_t number)
{
    for (size_t i = 0; i < recipe_count; ++i) {
        if (recipe_table[i]->number == number)
            return recipe_table[i];
    }
    return NULL;
}

/* Where a member of card `device` stands in its family: a host family has one place. */
static int32_t member_place(int32_t device_type, int32_t device)
{
    return device_type == kDLCPU ? 0 : device;
}

/* Takes the table for writing, without the interpreter lock: the calls that hold the read lock
 * never need it, but waiting for them with it would stop every other Python thread. */
static void recipe_write_lock(void)
{
    Py_BEGIN_ALLOW_THREADS pthread_rwlock_wrlock(&recipe_lock);
    Py_END_ALLOW_THREADS
}

/* The framework's error for a refusal; the framework copies the text. */
static XLA_FFI_Error* call_error(const XLA_FFI_Api* api, XLA_FFI_Error_Code code, const char* text)
{
    XLA_FFI_Error_Create_Args args
        = { .struct_size = XLA_FFI_Error_Create_Args_STRUCT_SIZE, .message = text, .errc = code };
    return api->XLA_FFI_Error_Create(&args);
}

__attribute__((format(printf, 3, 4))) static XLA_FFI_Error* call_refused(
    const XLA_FFI_Api* api, XLA_FFI_Error_Code code, const char* format, ...)
{
    char text[256];
    va_list ap;
    va_start(ap, format);
    vsnprintf(text, sizeof text, format, ap);
    va_end(ap);
    return call_error(api, code, text);
}

/* The framework's error carrying the reason the door stored for the failed call. */
static XLA_FFI_Error* door_failure(const XLA_FFI_Api* api, Door* d, eg_status st)
{
    char* text              = door_reason(d);
    XLA_FFI_Error_Code code = st == EG_NOT_WRITTEN ? XLA_FFI_Error_Code_UNIMPLEMENTED
        : st == EG_BAD_REQUEST                     ? XLA_FFI_Error_Code_INVALID_ARGUMENT
                                                   : XLA_FFI_Error_Code_INTERNAL;
    XLA_FFI_Error* error    = call_error(api, code, text ? text : "the door stored no reason");
    free(text);
    return error;
}

/* The DLPack element type of an XLA one; 0 when DLPack has none. XLA numbers its signed and its
 * unsigned integers of 8, 16, 32 and 64 bits consecutively, so the width follows the number. */
static int dlpack_element(XLA_FFI_DataType type, DLDataType* out)
{
    out->lanes = 1;
    switch (type) {
    case XLA_FFI_DataType_PRED:
        out->code = kDLBool, out->bits = 8;
        return 1;
    case XLA_FFI_DataType_S8:
    case XLA_FFI_DataType_S16:
    case XLA_FFI_DataType_S32:
    case XLA_FFI_DataType_S64:
        out->code = kDLInt;
        out->bits = (uint8_t)(8U << (unsigned)(type - XLA_FFI_DataType_S8));
        return 1;
    case XLA_FFI_DataType_U8:
    case XLA_FFI_DataType_U16:
    case XLA_FFI_DataType_U32:
    case XLA_FFI_DataType_U64:
        out->code = kDLUInt;
        out->bits = (uint8_t)(8U << (unsigned)(type - XLA_FFI_DataType_U8));
        return 1;
    case XLA_FFI_DataType_F16:
        out->code = kDLFloat, out->bits = 16;
        return 1;
    case XLA_FFI_DataType_F32:
        out->code = kDLFloat, out->bits = 32;
        return 1;
    case XLA_FFI_DataType_F64:
        out->code = kDLFloat, out->bits = 64;
        return 1;
    case XLA_FFI_DataType_BF16:
        out->code = kDLBfloat, out->bits = 16;
        return 1;
    case XLA_FFI_DataType_C64:
        out->code = kDLComplex, out->bits = 64;
        return 1;
    case XLA_FFI_DataType_C128:
        out->code = kDLComplex, out->bits = 128;
        return 1;
    default:
        return 0;
    }
}

/* The tensor record of one buffer and its extents in one block. The plan keeps its planes after
 * the call (until the slot is bound again or the plan is freed), so the record outlives the call
 * and its deleter frees the block, and only the block: the framework's memory is its own. */
typedef struct {
    struct DLManagedTensorVersioned tensor; /* first: the deleter's argument is the block */
    int64_t shape[];
} BufferRecord;

static void buffer_record_release(struct DLManagedTensorVersioned* tensor)
{
    free(tensor);
}

/* Wraps buffer i of the call as a plane in recipe->planes[i]. */
static XLA_FFI_Error* wrap_buffer(const XLA_FFI_Api* api, Recipe* r, int32_t i, int32_t device_id)
{
    const XLA_FFI_Buffer* buffer = r->buffers[i];
    DLDataType element;
    if (!dlpack_element(buffer->dtype, &element))
        return call_refused(api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "buffer %d has XLA element type %d, which the door has no plane of", (int)i,
            (int)buffer->dtype);
    BufferRecord* record = malloc(sizeof *record + (size_t)buffer->rank * sizeof(int64_t));
    if (!record)
        return call_error(api, XLA_FFI_Error_Code_RESOURCE_EXHAUSTED,
            "the launch recipe could not allocate a tensor record");
    memcpy(record->shape, buffer->dims, (size_t)buffer->rank * sizeof(int64_t));
    record->tensor = (struct DLManagedTensorVersioned){
        .version   = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION },
        .deleter   = buffer_record_release,
        .dl_tensor = { .data = buffer->data,
            .device          = { (DLDeviceType)r->device_type, device_id },
            .ndim            = (int32_t)buffer->rank,
            .dtype           = element,
            .shape           = record->shape },
    };
    Door* d      = r->door;
    eg_status st = d->fn.eg_plane_wrap(d->ctx, &record->tensor, &r->planes[i]);
    if (st != EG_OK) {
        free(record); /* a refused wrap leaves the tensor with its caller */
        return door_failure(api, d, st);
    }
    return NULL;
}

/* Gives the door the framework's stream on a device (the call must not wait for it: the framework
 * orders what follows on that stream), and nothing on a host. */
static XLA_FFI_Error* adopt_stream(const XLA_FFI_CallFrame* frame, Recipe* r)
{
    if (r->device_type == kDLCPU)
        return NULL;
    const XLA_FFI_Api* api = frame->api;
    XLA_FFI_Stream_Get_Args stream
        = { .struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE, .ctx = frame->ctx };
    XLA_FFI_Error* error = api->XLA_FFI_Stream_Get(&stream);
    if (error)
        return error;
    Door* d      = r->door;
    eg_status st = d->fn.eg_stream_use(d->ctx, (uint64_t)(uintptr_t)stream.stream);
    return st == EG_OK ? NULL : door_failure(api, d, st);
}

/* Moves each aliased operand into the buffer the framework gave for its result, when that is
 * another buffer: the kernel reads and updates the carried state in the result's memory. */
static XLA_FFI_Error* move_aliased(const XLA_FFI_Api* api, Recipe* r, int32_t device_id)
{
    Door* d = r->door;
    for (int32_t k = 0; k < r->n_alias; ++k) {
        int32_t from = r->alias_from[k], to = r->alias_to[k];
        if (r->buffers[from]->data == r->buffers[to]->data)
            continue;
        XLA_FFI_Error* error = wrap_buffer(api, r, from, device_id);
        if (error)
            return error;
        eg_status st = d->fn.eg_copy(d->ctx, r->planes[from], r->planes[to]);
        if (st != EG_OK)
            return door_failure(api, d, st);
    }
    return NULL;
}

/* Binds the call's planes, clears the flagged results and launches. */
static XLA_FFI_Error* bind_and_launch(const XLA_FFI_Api* api, Recipe* r)
{
    Door* d        = r->door;
    int32_t n_bind = 0;
    for (int32_t i = 0; i < r->n_buffers; ++i) {
        if (r->slots[i] < 0)
            continue;
        r->bind_slots[n_bind]  = r->slots[i];
        r->bind_planes[n_bind] = r->planes[i];
        ++n_bind;
    }
    struct eg_bind_desc desc = { .struct_size = sizeof desc,
        .n_planes                             = n_bind,
        .plane_slots                          = r->bind_slots,
        .planes                               = r->bind_planes };
    uint64_t tiles           = 0;
    eg_status st             = d->fn.eg_bind(d->ctx, r->plan_ptr, &desc);
    r->n_bound               = st == EG_OK ? n_bind : 0;
    if (st == EG_OK && r->n_clear > 0)
        st = d->fn.eg_clear(d->ctx, r->plan_ptr, r->n_clear, r->clear);
    if (st == EG_OK)
        st = d->fn.eg_launch(d->ctx, r->plan_ptr, &tiles);
    return st == EG_OK ? NULL : door_failure(api, d, st);
}

/* Drops the call's references to its planes, unbinds the slots it bound to the framework's
 * buffers (which are gone when the call returns) and puts the door's own stream back when the call
 * adopted the framework's. Returns the first failure. */
static XLA_FFI_Error* end_call(const XLA_FFI_Api* api, Recipe* r, int adopted)
{
    Door* d              = r->door;
    XLA_FFI_Error* error = NULL;
    for (int32_t i = 0; i < r->n_buffers; ++i) {
        eg_status st = d->fn.eg_plane_free(d->ctx, r->planes[i]);
        r->planes[i] = NULL;
        if (st != EG_OK && !error)
            error = door_failure(api, d, st);
    }
    if (r->n_bound > 0) {
        eg_status st = d->fn.eg_plan_unbind(d->ctx, r->plan_ptr, r->n_bound, r->bind_slots);
        r->n_bound   = 0;
        if (st != EG_OK && !error)
            error = door_failure(api, d, st);
    }
    if (adopted) {
        eg_status st = d->fn.eg_stream_use(d->ctx, 0);
        if (st != EG_OK && !error)
            error = door_failure(api, d, st);
    }
    return error;
}

/* The call's buffers in recipe->buffers, each checked to be a buffer. */
static XLA_FFI_Error* gather_buffers(const XLA_FFI_CallFrame* frame, Recipe* r)
{
    const XLA_FFI_Api* api = frame->api;
    if (frame->args.size != r->n_args || frame->rets.size != r->n_buffers - r->n_args)
        return call_refused(api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "the launch recipe takes %d operands and %d results, this call has %d and %d",
            (int)r->n_args, (int)(r->n_buffers - r->n_args), (int)frame->args.size,
            (int)frame->rets.size);
    for (int32_t i = 0; i < r->n_buffers; ++i) {
        int is_arg    = i < r->n_args;
        int32_t at    = is_arg ? i : i - r->n_args;
        int is_buffer = is_arg ? frame->args.types[at] == XLA_FFI_ArgType_BUFFER
                               : frame->rets.types[at] == XLA_FFI_RetType_BUFFER;
        if (!is_buffer)
            return call_refused(api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                "the launch recipe takes buffers; %s %d is not one", is_arg ? "operand" : "result",
                (int)at);
        r->buffers[i] = is_arg ? frame->args.args[at] : frame->rets.rets[at];
    }
    return NULL;
}

/* One call of a member, from adopting the stream to putting it back; device_id is the card the
 * framework reports, which the planes name. */
static XLA_FFI_Error* run_recipe(XLA_FFI_CallFrame* frame, Recipe* r, int32_t device_id)
{
    const XLA_FFI_Api* api = frame->api;
    Door* d                = r->door;
    pthread_mutex_lock(&d->launch_lock);
    XLA_FFI_Error* error = gather_buffers(frame, r);
    if (!error)
        error = adopt_stream(frame, r);
    int adopted = !error && r->device_type != kDLCPU;
    for (int32_t i = 0; !error && i < r->n_buffers; ++i)
        if (r->slots[i] >= 0)
            error = wrap_buffer(api, r, i, device_id);
    if (!error)
        error = move_aliased(api, r, device_id);
    if (!error)
        error = bind_and_launch(api, r);
    XLA_FFI_Error* ended = end_call(api, r, adopted);
    pthread_mutex_unlock(&d->launch_lock);
    if (error && ended) {
        XLA_FFI_Error_Destroy_Args args
            = { .struct_size = XLA_FFI_Error_Destroy_Args_STRUCT_SIZE, .error = ended };
        api->XLA_FFI_Error_Destroy(&args);
    }
    return error ? error : ended;
}

/* The recipe number the call carries as its attribute "recipe" (an int64). */
static XLA_FFI_Error* call_recipe_number(const XLA_FFI_CallFrame* frame, int64_t* number)
{
    static const char name[]   = "recipe";
    const XLA_FFI_Attrs* attrs = &frame->attrs;
    for (int64_t i = 0; i < attrs->size; ++i) {
        const XLA_FFI_ByteSpan* span = attrs->names[i];
        if (span->len != sizeof name - 1 || memcmp(span->ptr, name, span->len) != 0)
            continue;
        const XLA_FFI_Scalar* scalar = attrs->attrs[i];
        if (attrs->types[i] != XLA_FFI_AttrType_SCALAR || scalar->dtype != XLA_FFI_DataType_S64)
            break;
        memcpy(number, scalar->value, sizeof *number);
        return NULL;
    }
    return call_error(frame->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
        "the call has no int64 attribute 'recipe' naming a launch recipe");
}

/* The framework calls a handler once at registration to ask which version of its interface it was
 * built for; the call carries the metadata extension and runs nothing. */
static XLA_FFI_Error* answer_metadata(const XLA_FFI_Api* api, XLA_FFI_Metadata_Extension* ask)
{
    if (ask->extension_base.struct_size < XLA_FFI_Metadata_Extension_STRUCT_SIZE
        || ask->metadata->struct_size < XLA_FFI_Metadata_STRUCT_SIZE)
        return call_error(api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "the framework's metadata request is older than the launch handler");
    ask->metadata->api_version
        = (XLA_FFI_Api_Version){ .struct_size = XLA_FFI_Api_Version_STRUCT_SIZE,
              .major_version                  = XLA_FFI_API_MAJOR,
              .minor_version                  = XLA_FFI_API_MINOR };
    ask->metadata->traits = 0;
    return NULL;
}

/* The refusal of a call on a card the family has no member on, naming the cards it has. */
static XLA_FFI_Error* no_member(const XLA_FFI_Api* api, const Family* f, int32_t device)
{
    char cards[96] = "";
    size_t at      = 0;
    for (int32_t k = 0; k < f->capacity && at + 12 < sizeof cards; ++k)
        if (f->members[k])
            at += (size_t)snprintf(
                cards + at, sizeof cards - at, at ? ", %d" : "%d", (int)f->members[k]->device);
    return call_refused(api, XLA_FFI_Error_Code_NOT_FOUND,
        "launch recipe %lld has no member for device %d: it was prepared for devices %s; lower the "
        "function again in this process",
        (long long)f->number, (int)device, cards);
}

/* How a context's kind is said in a refusal: a host context or a device context. */
static const char* context_kind(int32_t device_type)
{
    return device_type == kDLCPU ? "a host" : "a device";
}

/* One call of a family: a call on a host runs only a host family and a call on a device only a
 * device family, before any buffer is read (the framework hands the handler no word for its
 * platform, so each platform is registered with the handler of its kind). A host family runs its
 * one member and asks no card; a device family asks the framework for its card FIRST and runs the
 * member of that card, which is the one prepared for it, whatever card was current when the
 * program was lowered. The caller holds the read lock. */
static XLA_FFI_Error* run_family(XLA_FFI_CallFrame* frame, Family* f, int on_device)
{
    if ((f->device_type != kDLCPU) != on_device)
        return call_refused(frame->api, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "launch recipe %lld runs on %s; a call on %s cannot run it", (long long)f->number,
            context_kind(f->device_type), on_device ? "a device" : "a host");
    if (f->device_type == kDLCPU)
        return f->members[0] ? run_recipe(frame, f->members[0], 0) : no_member(frame->api, f, -1);
    XLA_FFI_DeviceOrdinal_Get_Args ords
        = { .struct_size = XLA_FFI_DeviceOrdinal_Get_Args_STRUCT_SIZE, .ctx = frame->ctx };
    XLA_FFI_Error* error = frame->api->XLA_FFI_DeviceOrdinal_Get(&ords);
    if (error)
        return error;
    int32_t device = ords.device_ordinal;
    Recipe* member = device >= 0 && device < f->capacity ? f->members[device] : NULL;
    return member ? run_recipe(frame, member, device) : no_member(frame->api, f, device);
}

/* The handler the framework registers as a call target: looks the family up and runs its member. */
static XLA_FFI_Error* launch_target_handler(XLA_FFI_CallFrame* frame, int on_device)
{
    if (frame->extension_start && frame->extension_start->type == XLA_FFI_Extension_Metadata)
        return answer_metadata(frame->api, (XLA_FFI_Metadata_Extension*)frame->extension_start);
    int64_t number;
    XLA_FFI_Error* error = call_recipe_number(frame, &number);
    if (error)
        return error;
    pthread_rwlock_rdlock(&recipe_lock);
    Family* family = recipe_find(number);
    error          = family ? run_family(frame, family, on_device)
                            : call_refused(frame->api, XLA_FFI_Error_Code_NOT_FOUND,
                                  "launch recipe %lld is not registered (it was freed, or never "
                                  "made)",
                                  (long long)number);
    pthread_rwlock_unlock(&recipe_lock);
    return error;
}

static XLA_FFI_Error* launch_target_host(XLA_FFI_CallFrame* frame)
{
    return launch_target_handler(frame, 0);
}

static XLA_FFI_Error* launch_target_device(XLA_FFI_CallFrame* frame)
{
    return launch_target_handler(frame, 1);
}

/* launch_target(on_device): the handler of a host platform (false) or of a device platform
 * (true) as the capsule a framework registers as a foreign-function target (the name is the one
 * XLA reads). */
static PyObject* m_launch_target(PyObject* self, PyObject* args)
{
    (void)self;
    int on_device;
    if (!PyArg_ParseTuple(args, "p:launch_target", &on_device))
        return NULL;
    return PyCapsule_New((void*)(on_device ? launch_target_device : launch_target_host),
        "xla._CUSTOM_CALL_TARGET", NULL);
}

/* The slot a Python value names: an int, or None (-1) where `allow_none`. */
static int slot_index(PyObject* item, int allow_none, int32_t* out)
{
    if (item == Py_None && allow_none) {
        *out = -1;
        return 0;
    }
    int64_t value;
    if (arg_within(item, "a slot index", 0, INT32_MAX, &value) < 0)
        return -1;
    *out = (int32_t)value;
    return 0;
}

/* The items of an optional sequence as a tuple; None and NULL are the empty tuple. */
static PyObject* tuple_or_empty(PyObject* seq)
{
    return seq == NULL || seq == Py_None ? PyTuple_New(0) : PySequence_Tuple(seq);
}

static void recipe_release_memory(Recipe* r)
{
    free(r->slots);
    free(r->buffers);
    free(r->planes);
    free(r->bind_planes);
    free(r);
}

/* A recipe for a plan of the Door, with room for the buffers of one call; the references and the
 * counts that keep the Door and the plan alive are taken here and dropped by recipe_destroy. */
static Recipe* recipe_new(Door* d, Handle* plan, int32_t n_args, int32_t n_rets, int32_t n_alias)
{
    Recipe* r         = calloc(1, sizeof *r);
    int32_t n_buffers = n_args + n_rets;
    if (!r)
        return (Recipe*)PyErr_NoMemory();
    r->n_args      = n_args;
    r->n_buffers   = n_buffers;
    r->n_alias     = n_alias;
    r->slots       = calloc((size_t)(2 * n_buffers + n_rets + 2 * n_alias) + 1, sizeof(int32_t));
    r->buffers     = (const XLA_FFI_Buffer**)calloc((size_t)n_buffers + 1, sizeof *r->buffers);
    r->planes      = (eg_plane**)calloc((size_t)n_buffers + 1, sizeof *r->planes);
    r->bind_planes = (eg_plane**)calloc((size_t)n_buffers + 1, sizeof *r->bind_planes);
    if (!r->slots || !r->buffers || !r->planes || !r->bind_planes) {
        recipe_release_memory(r);
        return (Recipe*)PyErr_NoMemory();
    }
    r->bind_slots = r->slots + n_buffers;
    r->clear      = r->bind_slots + n_buffers;
    r->alias_from = r->clear + n_rets;
    r->alias_to   = r->alias_from + n_alias;
    r->door       = d;
    r->plan       = plan;
    if (!count_take(&d->recipes, "context")) {
        recipe_release_memory(r);
        return NULL;
    }
    if (!count_take(&plan->users, "plan")) {
        d->recipes--;
        recipe_release_memory(r);
        return NULL;
    }
    Py_INCREF((PyObject*)d);
    Py_INCREF((PyObject*)plan);
    return r;
}

static void recipe_destroy(Recipe* r)
{
    r->plan->users--;
    r->door->recipes--;
    Py_DECREF((PyObject*)r->plan);
    Py_DECREF((PyObject*)r->door);
    recipe_release_memory(r);
}

/* Reads the aliases, a tuple of (operand index, result index) pairs, into the recipe. An aliased
 * operand takes no slot of its own: its value moves into the result's buffer, which binds. An
 * operand with no slot and no alias is only memory the framework may reuse for a result. */
static int recipe_aliases(Recipe* r, PyObject* aliases)
{
    for (int32_t k = 0; k < r->n_alias; ++k) {
        int from, to;
        if (!PyArg_ParseTuple(PyTuple_GetItem(aliases, k), "ii", &from, &to))
            return -1;
        if (from < 0 || from >= r->n_args || to < 0 || to >= r->n_buffers - r->n_args) {
            PyErr_SetString(
                PyExc_ValueError, "an alias names an operand or a result that is not there");
            return -1;
        }
        if (r->slots[from] >= 0) {
            PyErr_SetString(PyExc_ValueError, "an aliased operand takes no slot: give None");
            return -1;
        }
        /* each alias moves its operand once: a second move of the same operand would carry one
         * value into two results */
        for (int32_t seen = 0; seen < k; ++seen) {
            if (r->alias_from[seen] == from) {
                PyErr_Format(PyExc_ValueError, "operand %d is aliased twice", from);
                return -1;
            }
        }
        for (int32_t z = 0; z < r->n_clear; ++z) {
            if (r->clear[z] == r->slots[r->n_args + to]) {
                PyErr_SetString(
                    PyExc_ValueError, "a result that carries an aliased operand is not cleared");
                return -1;
            }
        }
        r->alias_from[k] = from;
        r->alias_to[k]   = r->n_args + to;
    }
    return 0;
}

/* Reads the slots of the operands and results and the results to clear into the recipe. */
static int recipe_slots(Recipe* r, PyObject* operands, PyObject* results, PyObject* zero)
{
    for (int32_t i = 0; i < r->n_buffers; ++i) {
        int is_arg = i < r->n_args;
        PyObject* item
            = is_arg ? PyTuple_GetItem(operands, i) : PyTuple_GetItem(results, i - r->n_args);
        if (slot_index(item, is_arg, &r->slots[i]) < 0)
            return -1;
    }
    Py_ssize_t n_zero = PyTuple_Size(zero);
    for (Py_ssize_t z = 0; z < n_zero; ++z) {
        int32_t index;
        if (slot_index(PyTuple_GetItem(zero, z), 0, &index) < 0)
            return -1;
        if (index >= r->n_buffers - r->n_args) {
            PyErr_SetString(PyExc_ValueError, "zero names a result that is not there");
            return -1;
        }
        r->clear[r->n_clear++] = r->slots[r->n_args + index];
    }
    return 0;
}

/* The recipe of a plan from the Python arguments; NULL with an exception set. */
static Recipe* recipe_parse(
    Door* d, Handle* plan, PyObject* operands, PyObject* results, PyObject* zero, PyObject* aliases)
{
    PyObject* tuples[4] = { PySequence_Tuple(operands), PySequence_Tuple(results),
        tuple_or_empty(zero), tuple_or_empty(aliases) };
    Recipe* r           = NULL;
    if (tuples[0] && tuples[1] && tuples[2] && tuples[3]) {
        r = recipe_new(d, plan, (int32_t)PyTuple_Size(tuples[0]), (int32_t)PyTuple_Size(tuples[1]),
            (int32_t)PyTuple_Size(tuples[3]));
    }
    if (r
        && (recipe_slots(r, tuples[0], tuples[1], tuples[2]) < 0
            || recipe_aliases(r, tuples[3]) < 0)) {
        recipe_destroy(r);
        r = NULL;
    }
    for (int i = 0; i < 4; ++i)
        Py_XDECREF(tuples[i]);
    return r;
}

/* Whether two members state one convention: the same buffers, slots, cleared results and aliases.
 */
static int same_convention(const Recipe* a, const Recipe* b)
{
    return a->n_args == b->n_args && a->n_buffers == b->n_buffers && a->n_clear == b->n_clear
        && a->n_alias == b->n_alias
        && memcmp(a->slots, b->slots, (size_t)a->n_buffers * sizeof *a->slots) == 0
        && memcmp(a->clear, b->clear, (size_t)a->n_clear * sizeof *a->clear) == 0
        && memcmp(a->alias_from, b->alias_from, (size_t)a->n_alias * sizeof *a->alias_from) == 0
        && memcmp(a->alias_to, b->alias_to, (size_t)a->n_alias * sizeof *a->alias_to) == 0;
}

/* Any member of the family: all of them state the family's convention. */
static const Recipe* family_member(const Family* f)
{
    for (int32_t k = 0; k < f->capacity; ++k)
        if (f->members[k])
            return f->members[k];
    return NULL;
}

/* The members array of `f` grown to hold place `at`; 0 when memory is out. Under the write lock. */
static int family_room(Family* f, int32_t at)
{
    if (at < f->capacity)
        return 1;
    int32_t capacity = at + 1 > 8 ? at + 1 : 8;
    Recipe** grown   = (Recipe**)realloc((void*)f->members, (size_t)capacity * sizeof *grown);
    if (!grown)
        return 0;
    for (int32_t k = f->capacity; k < capacity; ++k)
        grown[k] = NULL;
    f->members  = grown;
    f->capacity = capacity;
    return 1;
}

/* Why a member may not join family `f` with a place `at`, as an exception set, or 0 when it may:
 * another library, another kind of context (a family holds one device type, and a host family
 * only its one member), another convention, a card that has a member already. The caller holds the
 * write lock and releases it. */
static int refuse_join(const Family* f, const Recipe* r, int32_t at)
{
    const Recipe* first = family_member(f);
    if (r->door->backend != f->backend) {
        PyErr_Format(PyExc_ValueError,
            "launch recipe %lld runs on library %s; a door of library %s cannot join it",
            (long long)f->number, f->backend->name, r->door->backend->name);
    } else if (r->device_type != f->device_type) {
        PyErr_Format(PyExc_ValueError, "launch recipe %lld runs on %s; a door of %s cannot join it",
            (long long)f->number, context_kind(f->device_type), context_kind(r->device_type));
    } else if (first && !same_convention(first, r)) {
        PyErr_Format(PyExc_ValueError,
            "launch recipe %lld binds other slots: a member binds the slots, cleared results and "
            "aliases of the first",
            (long long)f->number);
    } else if (at < f->capacity && f->members[at]) {
        PyErr_Format(PyExc_ValueError, "launch recipe %lld has a member on device %d already",
            (long long)f->number, (int)r->device);
    } else {
        return 0;
    }
    return 1;
}

/* A family of the number `key`, or of one made here when there is none, that holds `r` at `at`;
 * NULL with the write lock held and nothing changed when memory is out. */
static Family* family_make(const long long* key, Recipe* r)
{
    Family* f = calloc(1, sizeof *f);
    if (f && recipe_count == recipe_capacity) {
        size_t capacity = recipe_capacity ? 2 * recipe_capacity : 16;
        Family** grown  = (Family**)realloc((void*)recipe_table, capacity * sizeof *grown);
        if (grown) {
            recipe_table    = grown;
            recipe_capacity = capacity;
        } else {
            free(f);
            f = NULL;
        }
    }
    if (!f)
        return NULL;
    if (key) {
        f->number = *key;
    } else {
        while (recipe_find(recipe_next))
            ++recipe_next;
        f->number = recipe_next++;
    }
    f->backend                   = r->door->backend;
    f->device_type               = r->device_type;
    recipe_table[recipe_count++] = f;
    return f;
}

/* Puts the member in the family of the caller's key, which a key no family holds makes, or in a
 * new family under a number made here when there is no key; answers the number, or -1 with an
 * exception set when the key's family refuses it or memory is out. */
static long long recipe_register(Recipe* r, const long long* key)
{
    recipe_write_lock();
    int32_t at       = member_place(r->device_type, r->device);
    Family* f        = key ? recipe_find(*key) : NULL;
    int refused      = f && refuse_join(f, r, at);
    int stored       = 0;
    long long number = -1;
    if (!refused) {
        int made = f == NULL;
        f        = made ? family_make(key, r) : f;
        stored   = f && family_room(f, at);
        if (stored) {
            f->members[at] = r;
            f->member_count++;
            number = f->number;
        } else if (made && f) {
            recipe_table[--recipe_count] = NULL;
            free(f->members);
            free(f);
        }
    }
    pthread_rwlock_unlock(&recipe_lock);
    if (!refused && !stored)
        PyErr_NoMemory();
    return number;
}

/* launch_recipe(plan, operands, results, zero=(), aliases=(), key=None): registers what one foreign
 * call runs and answers its number, the call's one attribute (an int64 named "recipe"). With key,
 * the recipe is registered under that non-negative number, so a program lowered earlier finds it
 * again; a key in use is refused.
 * operands and results are the plan slots the call's buffers bind, in the order the framework
 * passes them; zero lists the indices of the results cleared before each launch (an accumulating
 * sink starts from zero); aliases are (operand index, result index) pairs for state the framework
 * may hand back in a result buffer, whose operand slot is None (so is that of an operand the
 * kernel never reads). Uniforms and any plane the call
 * does not carry are bound on the plan beforehand and stay bound. The plan is the recipe's own
 * while it stands: each call rebinds its slots to the framework's buffers. */
static PyObject* m_launch_recipe(PyObject* self, PyObject* args, PyObject* kw)
{
    static char* names[] = { "plan", "operands", "results", "zero", "aliases", "key", NULL };
    Door* d              = (Door*)self;
    PyObject *oplan, *operands, *results, *zero = NULL, *aliases = NULL, *key_object = Py_None;
    void* plan;
    long long key = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kw, "OOO|OOO", names, &oplan, &operands, &results, &zero, &aliases, &key_object)
        || !door_ready(d) || handle_ptr(d, oplan, KIND_PLAN, &plan) < 0)
        return NULL;
    struct eg_ctx_info info = { .struct_size = sizeof info };
    if (door_check(d, WITHOUT_GIL(d->fn.eg_ctx_info(d->ctx, &info))) < 0)
        return NULL;
    if (key_object != Py_None) {
        int64_t wide;
        if (arg_within(key_object, "key", 0, INT64_MAX, &wide) < 0)
            return NULL;
        key = wide;
    }
    Recipe* r = recipe_parse(d, (Handle*)oplan, operands, results, zero, aliases);
    if (!r)
        return NULL;
    /* the recipe holds the plan's count now, so the plan is not freed: the pointer is read after
     * the take */
    r->plan_ptr      = atomic_load(&((Handle*)oplan)->ptr);
    r->device_type   = info.device_type != 0 ? info.device_type : kDLCPU;
    r->device        = r->device_type == kDLCPU ? -1 : info.device;
    long long number = recipe_register(r, key_object != Py_None ? &key : NULL);
    if (number < 0) {
        recipe_destroy(r);
        return NULL;
    }
    return PyLong_FromLongLong(number);
}

/* launch_recipe_free(number): drops this Door's member of the family, after the calls running it;
 * its plan may be freed again. The family and its number go with its last member, and a number
 * is never reused. */
static PyObject* m_launch_recipe_free(PyObject* self, PyObject* args)
{
    Door* d = (Door*)self;
    long long number;
    if (!PyArg_ParseTuple(args, "L", &number))
        return NULL;
    recipe_write_lock();
    Family* f = recipe_find(number);
    Recipe* r = NULL;
    for (int32_t k = 0; f && !r && k < f->capacity; ++k)
        if (f->members[k] && f->members[k]->door == d) {
            r             = f->members[k];
            f->members[k] = NULL;
        }
    Family* dead = NULL;
    if (r && --f->member_count == 0) {
        size_t at = 0;
        while (recipe_table[at] != f)
            ++at;
        recipe_table[at] = recipe_table[--recipe_count];
        dead             = f;
    }
    pthread_rwlock_unlock(&recipe_lock);
    if (!r) {
        if (f)
            PyErr_Format(PyExc_ValueError, "launch recipe %lld has no member on this door", number);
        else
            PyErr_Format(PyExc_ValueError, "launch recipe %lld is not registered", number);
        return NULL;
    }
    if (dead) {
        free(dead->members);
        free(dead);
    }
    recipe_destroy(r);
    Py_RETURN_NONE;
}

/* ---- the types and the module -------------------------------------------------------------- */


/* Every method of a Door, A taking positional arguments, K keywords too. Each is called through a
 * wrapper that runs the body in the section of the Door's records and gives back, when it returns,
 * the uses the body took (door_ready, handle_ptr). The section protects those records: the open
 * recording (recording, recorded). It is suspended while a door call runs without the
 * interpreter state, so two threads' door calls on one context wait in the door's own lock, never
 * in this one. */
#define DOOR_METHODS(A, K)                                                                         \
    A(ctx_free)                                                                                    \
    A(error)                                                                                       \
    A(ctx_info)                                                                                    \
    A(host_threads)                                                                                \
    K(unit_load)                                                                                   \
    A(unit_free)                                                                                   \
    A(unit_made_slots)                                                                             \
    A(unit_slot_names)                                                                             \
    K(plane_wrap)                                                                                  \
    A(plane_free)                                                                                  \
    A(array_layout)                                                                                \
    K(plan_new)                                                                                    \
    A(plan_free)                                                                                   \
    K(bind)                                                                                        \
    K(bind_arrays)                                                                                 \
    K(plan_bind)                                                                                   \
    A(unbind)                                                                                      \
    A(clear)                                                                                       \
    A(set_count)                                                                                   \
    A(launch)                                                                                      \
    A(launch_block)                                                                                \
    A(plan_partitions)                                                                             \
    A(plan_tiles)                                                                                  \
    A(plan_device_capacity)                                                                        \
    K(launch_recipe)                                                                               \
    A(launch_recipe_free)                                                                          \
    K(runner_new)                                                                                  \
    A(runner_free)                                                                                 \
    A(run)                                                                                         \
    A(run_events)                                                                                  \
    A(runner_graph)                                                                                \
    A(reverse)                                                                                     \
    K(reduce)                                                                                      \
    K(scan)                                                                                        \
    A(compact)                                                                                     \
    A(order_by_key)                                                                                \
    A(reorder)                                                                                     \
    A(copy)                                                                                        \
    A(record_begin)                                                                                \
    A(record_abort)                                                                                \
    K(record_cond_begin)                                                                           \
    A(record_cond_arm)                                                                             \
    A(record_cond_end)                                                                             \
    A(record_fork_begin)                                                                           \
    A(record_fork_branch)                                                                          \
    A(record_fork_end)                                                                             \
    A(record_wait)                                                                                 \
    A(record_end)                                                                                  \
    K(record_child_graph)                                                                          \
    A(graph_launch)                                                                                \
    K(graph_reverse)                                                                               \
    A(graph_describe)                                                                              \
    A(graph_member_nodes)                                                                          \
    A(graph_node_toggleable)                                                                       \
    A(graph_node_enabled)                                                                          \
    A(graph_node_enable)                                                                           \
    A(graph_host_table)                                                                            \
    A(graph_driver_graph)                                                                          \
    K(host_node)                                                                                   \
    A(host_node_free)                                                                              \
    A(host_call)                                                                                   \
    A(graph_free)                                                                                  \
    A(device_count)                                                                                \
    A(device_props)                                                                                \
    A(stream_use)                                                                                  \
    A(stream_new)                                                                                  \
    A(stream_free)                                                                                 \
    A(stream_sync)                                                                                 \
    A(stream_blocked)                                                                              \
    A(event_new)                                                                                   \
    A(event_free)                                                                                  \
    A(event_record)                                                                                \
    A(event_wait)                                                                                  \
    A(event_elapsed)                                                                               \
    A(sync)                                                                                        \
    K(plane_new)                                                                                   \
    K(plane_dlpack)                                                                                \
    A(emulated_layout)                                                                             \
    A(emulated_pack)                                                                               \
    A(emulated_unpack)                                                                             \
    A(emulated_pack_scalar)                                                                        \
    A(plan_entry_figures)                                                                          \
    A(plan_counters)                                                                               \
    A(runner_reset)                                                                                \
    A(runner_figures)                                                                              \
    K(fft_new)                                                                                     \
    A(fft_run)                                                                                     \
    A(fft_free)                                                                                    \
    K(gemm_new)                                                                                    \
    A(gemm_run)                                                                                    \
    A(gemm_free)

#define USES_WRAP_A(name)                                                                          \
    static PyObject* used_##name(PyObject* self, PyObject* args)                                   \
    {                                                                                              \
        size_t mark = uses_count;                                                                  \
        PyObject* res;                                                                             \
        SECTION_BEGIN(((Door*)self)->records) res = m_##name(self, args);                          \
        SECTION_END                                                                                \
        uses_release(mark);                                                                        \
        return res;                                                                                \
    }
#define USES_WRAP_K(name)                                                                          \
    static PyObject* used_##name(PyObject* self, PyObject* args, PyObject* kw)                     \
    {                                                                                              \
        size_t mark = uses_count;                                                                  \
        PyObject* res;                                                                             \
        SECTION_BEGIN(((Door*)self)->records) res = m_##name(self, args, kw);                      \
        SECTION_END                                                                                \
        uses_release(mark);                                                                        \
        return res;                                                                                \
    }
DOOR_METHODS(USES_WRAP_A, USES_WRAP_K)
#undef USES_WRAP_A
#undef USES_WRAP_K

#define METHOD_A(name) { #name, used_##name, METH_VARARGS, NULL },
#define METHOD_K(name) { #name, KEYWORD_CALL(used_##name), METH_VARARGS | METH_KEYWORDS, NULL },
static PyMethodDef door_methods[] = { DOOR_METHODS(METHOD_A, METHOD_K){ NULL, NULL, 0, NULL } };
#undef METHOD_A
#undef METHOD_K

/* What a handle is: its kind as a word, and whether it is still live. */
static PyObject* Handle_kind(PyObject* self, void* closure)
{
    (void)closure;
    return PyUnicode_FromString(kind_names[((Handle*)self)->kind]);
}

static PyObject* Handle_live(PyObject* self, void* closure)
{
    (void)closure;
    return PyBool_FromLong(atomic_load(&((Handle*)self)->ptr) != NULL);
}

static PyGetSetDef handle_getset[] = {
    { "kind", Handle_kind, NULL, NULL, NULL },
    { "live", Handle_live, NULL, NULL, NULL },
    { NULL, NULL, NULL, NULL, NULL },
};

/* The callables the handle keeps: a cycle through them (a graph's function that reaches the graph)
 * is collectable once nothing that can run them is reachable. Read-only: `keeps` is fixed once the
 * handle is returned. A cycle is broken by the Callables, whose clear drops the callables; the
 * handle clears nothing. */
static int Handle_traverse(PyObject* o, visitproc visit, void* arg)
{
    Handle* h = (Handle*)o;
    Py_VISIT(Py_TYPE(o));
    Py_VISIT((PyObject*)h->door); /* the Door owns the recording's keeps: a cycle through it */
    for (Py_ssize_t i = 0; i < h->n_keeps; i++)
        Py_VISIT(h->keeps[i]);
    return 0;
}

/* A handle nobody freed is freed at its collection, as its free would free it: no call uses it (a
 * use holds a reference) and no recipe runs it (a recipe holds one too). A refusal of the door
 * leaves the handle to the context, which frees what is left of its handles. */
static void Handle_dealloc(PyObject* o)
{
    PyTypeObject* t = Py_TYPE(o);
    PyObject_GC_UnTrack(o);
    Handle* h = (Handle*)o;
    Door* d   = h->door;
    /* a use of the context for the release, as a method takes one: a freed context freed the
     * handle's door object with it */
    if (count_hold(&d->ctx_users)) {
        void* ptr = count_close(&h->users) ? atomic_exchange(&h->ptr, NULL) : NULL;
        if (ptr) {
            PyObject* raised = PyErr_GetRaisedException();
            (void)handle_release(d, h->kind, ptr);
            PyErr_SetRaisedException(raised);
        }
        atomic_fetch_sub(&d->ctx_users, 1);
    }
    for (Py_ssize_t i = 0; i < h->n_keeps; i++)
        Py_DECREF(h->keeps[i]);
    free(h->keeps);
    Py_DECREF((PyObject*)((Handle*)o)->door);
    ((freefunc)PyType_GetSlot(t, Py_tp_free))(o);
    Py_DECREF((PyObject*)t);
}

/* Door.backend: the backend as a user reads it ("embedded-c"). */
static PyObject* Door_backend(PyObject* self, void* closure)
{
    (void)closure;
    return PyUnicode_FromString(((Door*)self)->backend->shown);
}

/* Door.machine_name: the name its manifest states, which files and symbols are named by. */
static PyObject* Door_machine_name(PyObject* self, void* closure)
{
    (void)closure;
    return PyUnicode_FromString(((Door*)self)->backend->name);
}

/* Door.stream: the context's stream as the door states it (eg_ctx_info.stream; -1 on a host). */
static PyObject* Door_stream(PyObject* self, void* closure)
{
    (void)closure;
    Door* d                 = (Door*)self;
    struct eg_ctx_info info = { .struct_size = sizeof info };
    size_t mark             = uses_count;
    int read = door_ready(d) && door_check(d, WITHOUT_GIL(d->fn.eg_ctx_info(d->ctx, &info))) == 0;
    uses_release(mark);
    return read ? PyLong_FromLongLong((long long)info.stream) : NULL;
}

/* Door.device: the ordinal of the device the context works on, -1 for a host context. It asks the
 * door nothing, so a caller may read it before every call. */
static PyObject* Door_device(PyObject* self, void* closure)
{
    (void)closure;
    return PyLong_FromLong(((Door*)self)->device);
}

/* Door.recording: whether a recording is open on the context (record_begin opens it, record_end
 * and record_abort close it), read in the section that guards the open recording. */
static PyObject* Door_recording(PyObject* self, void* closure)
{
    (void)closure;
    Door* d = (Door*)self;
    int recording;
    SECTION_BEGIN(d->records) recording = d->recording;
    SECTION_END
    return PyBool_FromLong(recording);
}

static PyGetSetDef door_getset[] = {
    { "backend", Door_backend, NULL, NULL, NULL },
    { "machine_name", Door_machine_name, NULL, NULL, NULL },
    { "stream", Door_stream, NULL, NULL, NULL },
    { "device", Door_device, NULL, NULL, NULL },
    { "recording", Door_recording, NULL, NULL, NULL },
    { NULL, NULL, NULL, NULL, NULL },
};

static PyType_Slot door_slots[]
    = { { Py_tp_new, (void*)Door_new }, { Py_tp_dealloc, (void*)Door_dealloc },
          { Py_tp_traverse, (void*)Door_traverse }, { Py_tp_clear, (void*)Door_clear },
          { Py_tp_methods, door_methods }, { Py_tp_getset, door_getset }, { 0, 0 } };
static PyType_Spec door_spec = { "_aerie.Door", sizeof(Door), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_HAVE_GC, door_slots };
static void Backend_dealloc(PyObject* o);
static PyType_Slot backend_slots[] = { { Py_tp_dealloc, (void*)Backend_dealloc }, { 0, 0 } };
static PyType_Spec backend_spec    = { "_aerie.Backend", sizeof(Backend), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    backend_slots };
static PyType_Slot handle_slots[]  = { { Py_tp_dealloc, (void*)Handle_dealloc },
    { Py_tp_traverse, (void*)Handle_traverse }, { Py_tp_getset, handle_getset }, { 0, 0 } };
static PyType_Spec handle_spec     = { "_aerie.Handle", sizeof(Handle), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION
        | Py_TPFLAGS_HAVE_GC,
    handle_slots };

/* ---- the doors of a library ---------------------------------------------------------------- */

static PyTypeObject* door_type = NULL;

/* Fills `*info` with what the library states about itself through eg_library_info, which needs no
 * context; -1 with a refusal raised when `library` is not an open backend with a runtime or the
 * library lacks the call. */
static int library_facts(PyObject* library, struct eg_library_info* info)
{
    ob_backend* lib = runtime_library(library);
    if (!lib)
        return -1;
    /* the one call that is made without a Door, so only its own slot is resolved */
    struct {
        __typeof__(&eg_library_info) eg_library_info;
    } fn;
    fn.eg_library_info = (__typeof__(&eg_library_info))ob_runtime_symbol(lib, "eg_library_info");
    if (!fn.eg_library_info) {
        PyErr_SetString(
            door_errors[EG_FAULT - 1], "Door: the runtime lacks the function eg_library_info");
        return -1;
    }
    *info = (struct eg_library_info){ .struct_size = sizeof *info };
    if (fn.eg_library_info(info) != EG_OK) {
        PyErr_SetString(door_errors[EG_FAULT - 1], "the library refused to state its facts");
        return -1;
    }
    return 0;
}

/* library_info(library) -> dict: what the library states about itself, without making a door:
 * its name, the door version it implements and the DLPack type of the arrays its device serves. */
static PyObject* m_library_info(PyObject* self, PyObject* args)
{
    (void)self;
    PyObject* library;
    struct eg_library_info info;
    if (!PyArg_ParseTuple(args, "O", &library) || library_facts(library, &info) < 0)
        return NULL;
    return Py_BuildValue("{s:s,s:I,s:i}", "name", info.name, "abi_major", info.abi_major,
        "device_type", info.device_type);
}

/* The doors made so far, {(Backend, device ordinal or None): Door}, in the order made. A door is
 * kept until its library is closed, which frees the contexts of its doors (aerie_backend_take).
 * The key holds the Backend object itself, compared by identity, so a library opened after another
 * was closed is never taken for it, whatever address its record has. doors_lock guards the table,
 * and every access to it is made with the lock held, so the borrowed references the lookups return
 * stay valid while it is. The keys are tuples of a Backend and an integer or None, whose hash and
 * comparison run no Python code, so holding the lock never waits on the interpreter. */
static PyObject* doors_by_place   = NULL;
static pthread_mutex_t doors_lock = PTHREAD_MUTEX_INITIALIZER;

/* Takes doors_lock; a thread that has to wait gives the interpreter lock up meanwhile, so the
 * holder, which may need it, can finish. */
static void doors_acquire(void)
{
    if (pthread_mutex_trylock(&doors_lock) == 0)
        return;
    Py_BEGIN_ALLOW_THREADS pthread_mutex_lock(&doors_lock);
    Py_END_ALLOW_THREADS
}

/* The door of `library` (the handle backend_open answered) for device ordinal `device`, or for the
 * host when it is None; made on the first ask and the same object after. New reference. */
static PyObject* door_at(PyObject* library, PyObject* device)
{
    PyObject* key = PyTuple_Pack(2, library, device);
    if (!key)
        return NULL;
    doors_acquire();
    if (!doors_by_place)
        doors_by_place = PyDict_New();
    PyObject* door = doors_by_place ? PyDict_GetItemWithError(doors_by_place, key) : NULL;
    int failed     = !doors_by_place || (!door && PyErr_Occurred());
    Py_XINCREF(door);
    pthread_mutex_unlock(&doors_lock);
    if (door || failed) {
        Py_DECREF(key);
        return door;
    }
    PyObject* args = PyTuple_Pack(1, library);
    PyObject* kw   = device == Py_None ? NULL : Py_BuildValue("{s:O}", "device", device);
    if (args && (device == Py_None || kw))
        door = Door_new(door_type, args, kw);
    Py_XDECREF(args);
    Py_XDECREF(kw);
    if (door) {
        /* two threads may have made a door for one place at once (the lock is not held across the
         * door's creation, which can take long): the first stored wins, the other is dropped */
        doors_acquire();
        PyObject* first = PyDict_GetItemWithError(doors_by_place, key);
        if (first) {
            Py_INCREF(first);
            Py_DECREF(door);
            door = first;
        } else if (PyErr_Occurred() || PyDict_SetItem(doors_by_place, key, door) < 0) {
            Py_CLEAR(door);
        }
        pthread_mutex_unlock(&doors_lock);
    }
    Py_DECREF(key);
    return door;
}

/* door_at(library, device=None) -> Door: the one door of the library for that place. */
static PyObject* m_door_at(PyObject* self, PyObject* args)
{
    (void)self;
    PyObject *library, *device = Py_None;
    if (!PyArg_ParseTuple(args, "O|O", &library, &device))
        return NULL;
    return door_at(library, device);
}

/* 1 when the raised exception is one of the door's three refusals, which a failed door of one
 * library turns into its reason; 0 for any other exception, which goes on to the caller. */
static int raised_is_refusal(void)
{
    for (int i = 0; i < 3; i++)
        if (PyErr_ExceptionMatches(door_errors[i]))
            return 1;
    return 0;
}

/* The text of the raised exception, which is cleared; NULL (with the error of the failed str) when
 * the text cannot be made. */
static PyObject* take_refusal_text(void)
{
    PyObject* raised = PyErr_GetRaisedException();
    PyObject* text   = PyObject_Str(raised);
    Py_DECREF(raised);
    return text;
}

/* Appends "<name>: <reason>" to `reasons`, "library <i>" when the library could not state its name
 * (`name` NULL); the reason is a new reference this call takes. */
static int add_reason(PyObject* reasons, Py_ssize_t i, PyObject* name, PyObject* reason)
{
    if (!reason)
        return -1;
    PyObject* line = name ? PyUnicode_FromFormat("%U: %U", name, reason)
                          : PyUnicode_FromFormat("library %zd: %U", i, reason);
    Py_DECREF(reason);
    if (!line)
        return -1;
    int rc = PyList_Append(reasons, line);
    Py_DECREF(line);
    return rc;
}

/* Raises the refusal of door_serving: the memory asked for (host memory when `type` is NULL) and
 * each library's reason. */
static void refuse_serving(const int* type, long ordinal, PyObject* reasons)
{
    PyObject* separator = PyUnicode_FromString("; ");
    PyObject* joined    = separator ? PyUnicode_Join(separator, reasons) : NULL;
    Py_XDECREF(separator);
    if (!joined)
        return;
    if (!PyUnicode_GetLength(joined)) {
        Py_DECREF(joined);
        joined = PyUnicode_FromString("no library was given");
        if (!joined)
            return;
    }
    if (type)
        PyErr_Format(door_errors[EG_BAD_REQUEST - 1],
            "no library serves the DLPack device (%d, %ld): %U", *type, ordinal, joined);
    else
        PyErr_Format(door_errors[EG_BAD_REQUEST - 1], "no library serves host memory: %U", joined);
    Py_DECREF(joined);
}

/* Asks one library for the door of `device` (None: host memory). The library states its facts
 * first: `*name` is its stated name (NULL when it could not state it), and a device of another
 * type than `type` is refused without making a door for it. Sets `*door` when it serves the
 * memory, else `*why` to its reason; -1 with an exception set for anything but a refusal. */
static int ask_library(PyObject* library, PyObject* device, int type, long ordinal, PyObject** name,
    PyObject** door, PyObject** why)
{
    struct eg_library_info info;
    if (library_facts(library, &info) < 0)
        return raised_is_refusal() && (*why = take_refusal_text()) ? 0 : -1;
    if (!(*name = PyUnicode_FromString(info.name)))
        return -1;
    if (device != Py_None && info.device_type != type) {
        *why = PyUnicode_FromFormat(
            "its device %ld is of another type (it serves type %d)", ordinal, info.device_type);
        return *why ? 0 : -1;
    }
    *door = door_at(library, device);
    if (!*door)
        return raised_is_refusal() && (*why = take_refusal_text()) ? 0 : -1;
    return 0;
}

/* door_serving(libraries, device) -> Door: the door whose context has a member for the memory
 * `device`, a DLPack (type, id) pair or None for host memory. Host memory is served by the
 * first library that makes a host-only door; a device by the first library whose stated device
 * type is the one asked and whose door for driver ordinal id can be made, no door being made for a
 * library of another type. A refusal names the memory and each library's reason by its stated name.
 */
static PyObject* m_door_serving(PyObject* self, PyObject* args)
{
    (void)self;
    PyObject *libraries, *place;
    if (!PyArg_ParseTuple(args, "OO", &libraries, &place))
        return NULL;
    int type     = 0;
    long ordinal = 0;
    if (place != Py_None && !PyArg_ParseTuple(place, "il", &type, &ordinal))
        return NULL;
    Py_ssize_t count  = PySequence_Size(libraries);
    PyObject* device  = place == Py_None ? Py_NewRef(Py_None) : PyLong_FromLong(ordinal);
    PyObject* reasons = PyList_New(0);
    PyObject* found   = NULL;
    for (Py_ssize_t i = 0; device && reasons && count >= 0 && i < count && !found; i++) {
        PyObject* library = PySequence_GetItem(libraries, i);
        PyObject *name = NULL, *why = NULL;
        int rc = library ? ask_library(library, device, type, ordinal, &name, &found, &why) : -1;
        Py_XDECREF(library);
        if (rc < 0 || (!found && add_reason(reasons, i, name, why) < 0)) {
            Py_CLEAR(found);
            Py_CLEAR(reasons);
        }
        Py_XDECREF(name);
    }
    if (!found && reasons && device && count >= 0)
        refuse_serving(place == Py_None ? NULL : &type, ordinal, reasons);
    Py_XDECREF(reasons);
    Py_XDECREF(device);
    return found;
}

/* doors_made(library) -> tuple of Door: the doors made from the library so far, in the order made;
 * none is made by asking. */
static PyObject* m_doors_made(PyObject* self, PyObject* args)
{
    (void)self;
    PyObject* library;
    if (!PyArg_ParseTuple(args, "O", &library))
        return NULL;
    PyObject* made = PyList_New(0);
    PyObject *key, *door;
    Py_ssize_t at = 0;
    doors_acquire();
    while (made && doors_by_place && PyDict_Next(doors_by_place, &at, &key, &door)) {
        int same = PyObject_RichCompareBool(PyTuple_GetItem(key, 0), library, Py_EQ);
        if (same < 0 || (same && PyList_Append(made, door) < 0))
            Py_CLEAR(made);
    }
    pthread_mutex_unlock(&doors_lock);
    PyObject* result = made ? PyList_AsTuple(made) : NULL;
    Py_XDECREF(made);
    return result;
}

/* ---- backend handles ----------------------------------------------------------------------- */

/* Dropping an open Backend leaves its library mapped, as dropping the integer it once was did: the
 * library is unloaded by backend_close only. */
static void Backend_dealloc(PyObject* o)
{
    PyTypeObject* t = Py_TYPE(o);
    ((freefunc)PyType_GetSlot(t, Py_tp_free))(o);
    Py_DECREF((PyObject*)t);
}

PyObject* aerie_backend_new(ob_backend* lib, const char* name, const char* shown)
{
    Backend* b = (Backend*)PyType_GenericAlloc(backend_type, 0);
    if (b) {
        b->lib   = lib;
        b->name  = name;
        b->shown = shown;
    }
    return (PyObject*)b;
}

int aerie_backend_lib(PyObject* o, ob_backend** lib)
{
    if (!PyObject_TypeCheck(o, backend_type)) {
        PyObject* name = PyType_GetName(Py_TYPE(o));
        if (name)
            PyErr_Format(
                PyExc_TypeError, "expected a backend that backend_open answered, not %U", name);
        Py_XDECREF(name);
        return -1;
    }
    *lib = atomic_load(&((Backend*)o)->lib);
    if (!*lib) {
        PyErr_SetString(PyExc_ValueError, "the backend is closed");
        return -1;
    }
    return 0;
}

int aerie_backend_enter(PyObject* o, ob_backend** lib)
{
    if (aerie_backend_lib(o, lib) < 0 || backend_hold((Backend*)o) < 0)
        return -1;
    return 0;
}

void aerie_backend_leave(PyObject* o)
{
    backend_unhold((Backend*)o);
}

/* Empties the table of doors of the doors made from `b`: the table's references are dropped
 * outside its lock, since dropping a Door frees its context. 0, or -1 with the error raised. */
static int backend_forget_doors(Backend* b)
{
    PyObject* mine = PyList_New(0);
    PyObject* keys = PyList_New(0);
    PyObject *key, *door;
    Py_ssize_t at = 0;
    int rc        = mine && keys ? 0 : -1;
    doors_acquire();
    while (rc == 0 && doors_by_place && PyDict_Next(doors_by_place, &at, &key, &door)) {
        if (PyTuple_GetItem(key, 0) == (PyObject*)b
            && (PyList_Append(mine, door) < 0 || PyList_Append(keys, key) < 0))
            rc = -1;
    }
    for (Py_ssize_t i = 0; rc == 0 && i < PyList_Size(keys); i++)
        rc = PyDict_DelItem(doors_by_place, PyList_GetItem(keys, i));
    pthread_mutex_unlock(&doors_lock);
    Py_XDECREF(keys);
    Py_XDECREF(mine);
    return rc;
}

/* The library of an open backend, for backend_close: empties its door cache, then closes it unless
 * a Door, an export or a call still holds it. -1 with the refusal raised when it is no backend, is
 * closed already, or is held. */
int aerie_backend_take(PyObject* o, ob_backend** lib)
{
    if (aerie_backend_lib(o, lib) < 0 || backend_forget_doors((Backend*)o) < 0)
        return -1;
    Backend* b      = (Backend*)o;
    Py_ssize_t held = 0;
    if (!atomic_compare_exchange_strong(&b->holders, &held, COUNT_CLOSED)) {
        if (held == COUNT_CLOSED)
            PyErr_SetString(PyExc_ValueError, "the backend is closed");
        else
            PyErr_Format(PyExc_ValueError,
                "the backend is in use: %zd doors, DLPack exports or calls hold it; drop them "
                "before closing it",
                held);
        return -1;
    }
    *lib = atomic_exchange(&b->lib, NULL);
    return 0;
}

static PyMethodDef module_functions[] = { { "launch_target", m_launch_target, METH_VARARGS, NULL },
    { "library_info", m_library_info, METH_VARARGS, NULL },
    { "door_at", m_door_at, METH_VARARGS, NULL },
    { "door_serving", m_door_serving, METH_VARARGS, NULL },
    { "doors_made", m_doors_made, METH_VARARGS, NULL }, { NULL, NULL, 0, NULL } };

/* Adds the Door and Handle types, the door's constants and the digest width to the module; the
 * exception classes must be in it already (aerie_add_errors). */
int aerie_add_door(PyObject* module)
{
    static const char* const error_names[3] = { "NotWritten", "BadRequest", "Fault" };
    for (int i = 0; i < 3; i++) {
        door_errors[i] = PyObject_GetAttrString(module, error_names[i]);
        if (!door_errors[i])
            return -1;
    }
    if (PyModule_AddFunctions(module, module_functions) < 0)
        return -1;
    PyObject* door   = PyType_FromSpec(&door_spec);
    PyObject* handle = PyType_FromSpec(&handle_spec);
    if (!door || !handle) {
        Py_XDECREF(door);
        Py_XDECREF(handle);
        return -1;
    }
    host_view_type = (PyTypeObject*)PyType_FromSpec(&host_view_spec);
    backend_type   = (PyTypeObject*)PyType_FromSpec(&backend_spec);
    callables_type = (PyTypeObject*)PyType_FromSpec(&callables_spec);
    if (!host_view_type || !backend_type || !callables_type)
        return -1;
    door_type   = (PyTypeObject*)door;
    handle_type = (PyTypeObject*)handle;
    Py_INCREF(door);
    Py_INCREF(handle);
    Py_INCREF((PyObject*)backend_type);
    if (PyModule_AddObject(module, "Door", door) < 0
        || PyModule_AddObject(module, "Handle", handle) < 0
        || PyModule_AddObject(module, "Backend", (PyObject*)backend_type) < 0)
        return -1;
    return aerie_add_door_constants(module);
}
