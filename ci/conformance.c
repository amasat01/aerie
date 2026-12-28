/* The door checks every backend library must pass on any machine, driven through the loader the way
   hawk reaches a backend. Usage: conformance <backend folder> <runtime: 1 when the library carries
   the runtime door> <device: 1 when its target is a device> <folder of the door-number-1 fixture>
   <folder of the replies fixture> <folder for built units> Prints one line per check: `PASS
   <check>`, `FAIL <check>: <why>` or `NOT RUN <check>: <why>`; ci/conformance.sh counts them. A
   check that needs the backend's own machine (a device, a toolchain) is NOT RUN where the machine
   lacks it, never a pass. */
#define _POSIX_C_SOURCE 200809L
#include "aerie.h"
#include "eagle/door/eg_door.h"
#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int failures;

static void pass(const char* check)
{
    printf("PASS %s\n", check);
}

static void fail(const char* check, const char* why)
{
    printf("FAIL %s: %s\n", check, why);
    failures++;
}

static void not_run(const char* check, const char* why)
{
    printf("NOT RUN %s: %s\n", check, why);
}

/* One call's answer as the checks read it: its status, code and text (cut to the buffer), and its
 * parts. */
typedef struct {
    int32_t status;
    char code[32];
    char text[1 << 16];
    size_t len;
    size_t part_lens[4];
} reading;

/* Views the answer of a call into r, checks it against the door's rules for a view (the status the
   entry returned, a NUL after the text, parts that add up, a code only on a refusal), frees it and
   returns the status. A broken answer fails its own check. */
static int32_t read_answer(int32_t status, ob_answer** slot, reading* r)
{
    ob_answer* answer = *slot;
    *slot             = NULL;
    ob_view v;
    memset(&v, 0, sizeof v);
    v.struct_size = (uint32_t)sizeof v;
    memset(r, 0, sizeof *r);
    if (ob_answer_view(answer, &v) != RX_OK) {
        fail("every answer can be viewed", "ob_answer_view refused an answer an entry gave");
        r->status = RX_PANIC;
        return RX_PANIC;
    }
    size_t sum = v.part_lens[0] + v.part_lens[1] + v.part_lens[2] + v.part_lens[3];
    if (v.status != status || v.text[v.len] != 0 || sum != v.len
        || (*v.code && v.status != RX_REFUSED))
        fail("every answer follows the door's rules for a view", v.text);
    r->status = v.status;
    snprintf(r->code, sizeof r->code, "%s", v.code);
    snprintf(r->text, sizeof r->text, "%s", v.text);
    r->len = v.len;
    memcpy(r->part_lens, v.part_lens, sizeof r->part_lens);
    ob_answer_free(answer);
    return v.status;
}

/* The answer slot of this thread's last call. */
static _Thread_local ob_answer* asked;

/* The status of `entry(..., &answer)`, its answer read into r and freed. */
#define ASK(r, entry, ...) read_answer(entry(__VA_ARGS__, &asked), &asked, (r))

/* Passes when `ok`, else fails with the text of the last answer read. */
static void verdict(const reading* r, int ok, const char* check)
{
    if (ok)
        pass(check);
    else
        fail(check, r->text);
}

/* The library refused by name: a refusal status whose text holds every word of `names` (separated
 * by '|'). */
static void check_refused(const reading* r, const char* names, const char* check)
{
    char words[256];
    snprintf(words, sizeof words, "%s", names);
    const char* error = r->text;
    int status        = r->status;
    if (status == RX_OK) {
        fail(check, "answered, expected a refusal");
        return;
    }
    for (char* word = strtok(words, "|"); word; word = strtok(NULL, "|"))
        if (!strstr(error, word)) {
            char why[512];
            snprintf(why, sizeof why, "the refusal \"%s\" does not name \"%s\"", error, word);
            fail(check, why);
            return;
        }
    pass(check);
}

/* The wrong-door-number fixture the loader must refuse, with the code door_number, before it reads
 * a table. */
static void check_loader_refusals(const char* abi_folder)
{
    reading r;
    char words[128];
    ob_backend* lib = NULL;
    snprintf(words, sizeof words, "open: |backend door 1|speaks %d", OB_ABI);
    ASK(&r, ob_open, abi_folder, &lib);
    check_refused(&r, words, "a library of another door number is refused by name");
    verdict(&r, strcmp(r.code, "door_number") == 0,
        "a library of another door number is refused with the code door_number");
}

/* A backend is not closed while one of its answers lives: the close is refused naming the count,
 * then succeeds once it is freed. */
static void check_close_waits_for_answers(const char* folder, const char* own)
{
    char ask[128];
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", own);
    reading r;
    ob_backend* lib  = NULL;
    ob_answer* alive = NULL;
    if (ASK(&r, ob_open, folder, &lib) != RX_OK) {
        fail("a backend is not closed while one of its answers lives", r.text);
        return;
    }
    (void)ob_machine(lib, ask, &alive);
    ASK(&r, ob_close, lib);
    int refused = r.status == RX_BADARG && strstr(r.text, "has 1 calls or answers alive") != NULL;
    ob_answer_free(alive);
    int closed = ASK(&r, ob_close, lib) == RX_OK && ASK(&r, ob_machine, lib, ask) == RX_BADARG
        && strstr(r.text, "is closed");
    verdict(&r, refused && closed,
        "a backend is not closed while one of its answers lives, and a closed one is refused by "
        "name");
}

/* The threads of each concurrent check, and the calls each makes. */
enum { REFUSING_THREADS = 8, ROUNDS = 40 };

/* A view of another size is not written and is a bad argument; a NULL backend or answer slot is a
   bad argument, the first answered with the step's refusal, the second with no answer to free. */
static void check_null_cells(ob_backend* lib, const char* own)
{
    static reading r;
    ob_answer* answer = NULL;
    char ask[128];
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", own);
    (void)ob_machine(lib, ask, &answer);
    ob_view v;
    memset(&v, 0, sizeof v);
    v.struct_size  = (uint32_t)sizeof v + 8;
    int other_size = ob_answer_view(answer, &v) == RX_BADARG && v.text == NULL;
    ob_answer_free(answer);
    verdict(&r, other_size, "a view of another size is not written and its status is RX_BADARG");
    int no_backend
        = ASK(&r, ob_machine, NULL, ask) == RX_BADARG && strstr(r.text, "machine: ") == r.text;
    verdict(&r, no_backend, "a call on no backend is a bad argument answered with its step");
    int no_slot = ob_machine(lib, ask, NULL) == RX_BADARG && ob_answer_view(NULL, &v) == RX_BADARG;
    verdict(&r, no_slot, "a call with no answer slot, and a view of no answer, are bad arguments");
}

/* One entry of the NULL table: its step, a call of it (with `missing` set, the one argument whose
   absence is refused is NULL) and the sentence of that refusal after the step. An entry without a
   library takes no backend. */
struct null_entry {
    const char* step;
    int32_t (*call)(ob_backend* lib, int missing, ob_answer** out);
    const char* word;
    int has_lib;
};

/* The walk declaration of a unit with no declared slot: it states the kernel's index width once,
   and these kernels state none, so it is 32 bits. */
static const char NO_SLOTS[] = "(IndexWidth(bits=32),)";

static int32_t call_render(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_render(lib, "", 0, missing ? NULL : "", NO_SLOTS, NULL, "[]", NULL, 0, "", 0, out);
}

static int32_t call_facts(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_facts(lib, missing ? NULL : "host", "c++", NULL, out);
}

static int32_t call_lower(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_lower(lib, "", 0, missing ? NULL : "", "{}", 2, out);
}

static int32_t call_card(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_card(lib, missing ? NULL : "build.json", out);
}

static int32_t call_machine(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_machine(lib, missing ? NULL : "{}", out);
}

static int32_t call_build(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_build(lib, "", 0, missing ? NULL : "", out);
}

static int32_t call_link(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_link(lib, "", 0, "", 0, missing ? NULL : "name", "", out);
}

static int32_t call_state(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_state(lib, missing ? NULL : "", out);
}

static int32_t call_merge(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_merge(lib, missing ? NULL : "", missing ? 1 : 0, out);
}

static int32_t call_raise(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_raise(lib, missing ? NULL : "", missing ? 1 : 0, out);
}

/* The context of the author call is never read: the loader refuses before it reads it. */
static int32_t call_author(ob_backend* lib, int missing, ob_answer** out)
{
    static int unread;
    return ob_author(missing ? NULL : (rx_ctx*)&unread, lib, NULL, 0, "name", "", 0, out);
}

static int32_t call_target_id(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_target_id(missing ? NULL : "host", out);
}

static int32_t call_roster(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_roster(missing ? NULL : "[]", out);
}

static int32_t call_serving(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_serving(missing ? NULL : "{}", "host", out);
}

static int32_t call_publish(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_publish(lib, missing ? NULL : "", missing ? 1 : 0, "root", out);
}

static int32_t call_publish_folder(ob_backend* lib, int missing, ob_answer** out)
{
    return ob_publish(lib, "", 0, missing ? NULL : "root", out);
}

static int32_t call_plan(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_plan(missing ? NULL : "{}", "[]", out);
}

static int32_t call_plan_targets(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_plan("{}", missing ? NULL : "[]", out);
}

static int32_t call_build_key(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_build_key(missing ? NULL : "{}", out);
}

static int32_t call_published(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_published(missing ? NULL : "folder", "{}", out);
}

static int32_t call_store(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_store(missing ? NULL : "reset", "root", out);
}

static int32_t call_store_root(ob_backend* lib, int missing, ob_answer** out)
{
    (void)lib;
    return ob_store("reset", missing ? NULL : "root", out);
}

static const struct null_entry NULL_TABLE[] = {
    { "render", call_render, "dialects is missing", 1 },
    { "facts", call_facts, "target is missing", 1 },
    { "lower", call_lower, "dialects is missing", 1 },
    { "card", call_card, "name is missing", 1 },
    { "machine", call_machine, "ask is missing", 1 },
    { "build", call_build, "root is missing", 1 },
    { "link", call_link, "name is missing", 1 },
    { "state", call_state, "root is missing", 1 },
    { "merge", call_merge, "answers is missing", 1 },
    { "raise", call_raise, "request is missing", 1 },
    { "author", call_author, "no context given", 1 },
    { "publish", call_publish, "inputs is missing", 1 },
    { "publish", call_publish_folder, "root is missing", 1 },
    { "target_id", call_target_id, "name is missing", 0 },
    { "roster", call_roster, "folders is missing", 0 },
    { "serving", call_serving, "roster is missing", 0 },
    { "plan", call_plan, "roster is missing", 0 },
    { "plan", call_plan_targets, "targets is missing", 0 },
    { "build_key", call_build_key, "inputs is missing", 0 },
    { "published", call_published, "folder is missing", 0 },
    { "store", call_store, "op is missing", 0 },
    { "store", call_store_root, "root is missing", 0 },
};

/* Reads the answer a cell of the NULL table gave: true when it is `status` with exactly the text
   `want`; else the miss is written into `why`. */
static int cell_is(const char* cell, int32_t returned, ob_answer* answer, int32_t status,
    const char* want, char* why, size_t why_size)
{
    static reading r;
    int32_t got = read_answer(returned, &answer, &r);
    if (got == status && strcmp(r.text, want) == 0)
        return 1;
    snprintf(why, why_size, "%s: status %d \"%s\", wanted %d \"%s\"", cell, (int)got, r.text,
        (int)status, want);
    return 0;
}

/* The cells of one entry: out NULL, its refused NULL argument, then (for an entry with a library) a
   NULL backend and a closed one. */
static int entry_cells(const struct null_entry* e, ob_backend* open, ob_backend* closed,
    const char* closed_name, char* why, size_t why_size)
{
    char cell[96], want[160];
    ob_answer* answer = NULL;
    if (e->call(open, 0, NULL) != RX_BADARG) {
        snprintf(why, why_size, "%s, out NULL: not RX_BADARG", e->step);
        return 0;
    }
    snprintf(cell, sizeof cell, "%s, argument NULL", e->step);
    snprintf(want, sizeof want, "%s: %s", e->step, e->word);
    int32_t returned = e->call(open, 1, &answer);
    if (!cell_is(cell, returned, answer, RX_BADARG, want, why, why_size))
        return 0;
    if (!e->has_lib)
        return 1;
    snprintf(cell, sizeof cell, "%s, backend NULL", e->step);
    snprintf(want, sizeof want, "%s: no backend given", e->step);
    answer   = NULL;
    returned = e->call(NULL, 0, &answer);
    if (!cell_is(cell, returned, answer, RX_BADARG, want, why, why_size))
        return 0;
    snprintf(cell, sizeof cell, "%s, backend closed", e->step);
    snprintf(want, sizeof want, "%s: the %s backend is closed", e->step, closed_name);
    answer   = NULL;
    returned = e->call(closed, 0, &answer);
    return cell_is(cell, returned, answer, RX_BADARG, want, why, why_size);
}

/* The cells of ob_open and ob_close, and of the entries that answer with no answer. */
static int open_close_cells(const char* folder, const char* own, ob_backend* open,
    ob_backend* closed, const char* closed_name, char* why, size_t why_size)
{
    char want[160];
    ob_answer* answer = NULL;
    ob_backend* made  = open;
    if (ob_open(folder, &made, NULL) != RX_BADARG) {
        snprintf(why, why_size, "open, out NULL: not RX_BADARG");
        return 0;
    }
    int32_t returned = ob_open(folder, NULL, &answer);
    if (!cell_is("open, lib NULL", returned, answer, RX_BADARG, "open: no place for the handle",
            why, why_size))
        return 0;
    answer   = NULL;
    returned = ob_open(NULL, &made, &answer);
    if (!cell_is("open, folder NULL", returned, answer, RX_BADARG, "open: no folder given", why,
            why_size))
        return 0;
    if (made != NULL) {
        snprintf(why, why_size, "open, folder NULL: *lib is not NULL");
        return 0;
    }
    if (ob_close(open, NULL) != RX_BADARG) {
        snprintf(why, why_size, "close, out NULL: not RX_BADARG");
        return 0;
    }
    char ask[128];
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", own);
    returned = ob_machine(open, ask, &answer);
    ob_answer_free(answer);
    if (returned != RX_OK) {
        snprintf(why, why_size, "close, out NULL: the backend is no longer open");
        return 0;
    }
    answer   = NULL;
    returned = ob_close(NULL, &answer);
    if (!cell_is("close, backend NULL", returned, answer, RX_BADARG, "close: no backend given", why,
            why_size))
        return 0;
    answer = NULL;
    snprintf(want, sizeof want, "close: the %s backend is closed", closed_name);
    returned = ob_close(closed, &answer);
    return cell_is("close, backend closed", returned, answer, RX_BADARG, want, why, why_size);
}

/* The entries that answer a pointer: NULL for a NULL or unknown handle or name, the loader's copy
   for a closed one. */
static int pointer_cells(
    ob_backend* open, ob_backend* closed, const char* closed_name, char* why, size_t why_size)
{
    int ok = ob_name(NULL) == NULL && ob_identity(NULL) == NULL && ob_shown(NULL) == NULL
        && strcmp(ob_name(closed), closed_name) == 0 && ob_identity(closed) != NULL
        && ob_shown(closed) != NULL && ob_shown(open) != NULL
        && ob_runtime_symbol(NULL, "eg_library_info") == NULL
        && ob_runtime_symbol(closed, "eg_library_info") == NULL
        && ob_runtime_symbol(open, NULL) == NULL && ob_runtime_symbol(open, "aerie_v1") == NULL;
    if (!ok)
        snprintf(
            why, why_size, "ob_name, ob_identity, ob_shown or ob_runtime_symbol: a cell differs");
    return ok;
}

/* Every cell of the NULL and closed rules of the door's error rule answers as it states. */
static void check_null_table(const char* folder, const char* own)
{
    static reading r;
    char why[512]    = "";
    ob_backend *open = NULL, *closed = NULL;
    const char* check = "every cell of the NULL table answers as the door's error rule states";
    if (ASK(&r, ob_open, folder, &closed) != RX_OK || ASK(&r, ob_close, closed) != RX_OK
        || ASK(&r, ob_open, folder, &open) != RX_OK) {
        fail(check, r.text);
        return;
    }
    char closed_name[64];
    snprintf(closed_name, sizeof closed_name, "%s", ob_name(closed));
    int ok = open_close_cells(folder, own, open, closed, closed_name, why, sizeof why)
        && pointer_cells(open, closed, closed_name, why, sizeof why);
    for (size_t i = 0; ok && i < sizeof NULL_TABLE / sizeof *NULL_TABLE; i++)
        ok = entry_cells(&NULL_TABLE[i], open, closed, closed_name, why, sizeof why);
    ASK(&r, ob_close, open);
    if (ok)
        pass(check);
    else
        fail(check, why);
}

/* The replies a library may write and the loader must refuse, each by the check it breaks: the
   fixture library writes the one its card name states. */
static const struct {
    const char* card;
    const char* broken;
} BROKEN_REPLIES[] = {
    { "status_outside", "a status outside the four" },
    { "no_text", "no text" },
    { "parts_count", "a count of parts the call does not give" },
    { "lengths", "lengths that do not add up" },
    { "no_nul", "a text without its NUL" },
    { "unknown_code", "a code the door does not know" },
    { "code_on_ok", "a code on a status that carries none" },
    { "code_on_badarg", "a code on a status that carries none" },
};

/* A library whose replies break the door: each breaks one check and is answered RX_PANIC naming
   it; the loader releases every reply the library wrote with a text, once; a reply of another size
   is refused naming the size; an answer longer than any buffer is computed once. The fixture is a
   folder named otherwise than its manifest, so opening it also shows that the manifest names the
   library file. */
static void check_library_replies(const char* folder)
{
    static reading r;
    char want[160], check[160];
    ob_backend* lib = NULL;
    if (ASK(&r, ob_open, folder, &lib) != RX_OK || strcmp(ob_name(lib), "replies") != 0) {
        fail("a backend folder opens its library by its manifest name", r.text);
        return;
    }
    pass("a backend folder opens its library by its manifest name");
    for (size_t i = 0; i < sizeof BROKEN_REPLIES / sizeof *BROKEN_REPLIES; i++) {
        ASK(&r, ob_card, lib, BROKEN_REPLIES[i].card);
        snprintf(want, sizeof want, "card: the library's reply breaks the door: %s",
            BROKEN_REPLIES[i].broken);
        snprintf(check, sizeof check, "a library reply with %s (%s) is answered RX_PANIC naming it",
            BROKEN_REPLIES[i].broken, BROKEN_REPLIES[i].card);
        verdict(&r, r.status == RX_PANIC && strcmp(r.text, want) == 0, check);
    }
    ASK(&r, ob_card, lib, "released");
    verdict(&r, strcmp(r.text, "7") == 0,
        "the loader releases each reply that carried a text, once, and no other");
    ASK(&r, ob_card, lib, "size");
    snprintf(
        want, sizeof want, "card: ob_reply: size %zu, the library's differs", sizeof(ob_reply));
    verdict(&r, r.status == RX_BADARG && strcmp(r.text, want) == 0,
        "a library reply of another size is refused naming the size");
    ASK(&r, ob_card, lib, "declined");
    verdict(&r, r.status == RX_REFUSED && strcmp(r.text, "solve it before the steps") == 0,
        "a step that declines a construct reaches the caller as its sentence alone");
    ASK(&r, ob_card, lib, "tool_failed");
    verdict(&r, r.status == RX_REFUSED && strcmp(r.text, "card: the compiler failed") == 0,
        "a refusal with a code keeps the step that gave it");
    ASK(&r, ob_card, lib, "faulted");
    verdict(&r,
        r.status == RX_PANIC && strcmp(r.text, "card: an expectation of the walk did not hold") == 0,
        "a fault of the pipeline keeps the step that locates it");
    int answered = ASK(&r, ob_card, lib, "long") == RX_OK && r.len == (size_t)1 << 21
        && r.part_lens[0] == r.len;
    ASK(&r, ob_card, lib, "long_answers");
    verdict(&r, answered && strcmp(r.text, "1") == 0,
        "an answer longer than any buffer is computed once");
    ASK(&r, ob_close, lib);
}

/* Eight threads call one backend while the main thread closes it: every call answers or is refused
   as closed, and the close succeeds once none is in flight. */
struct closing {
    ob_backend* lib;
    const char* own;
    int wrong;
};

static void* call_while_closing(void* arg)
{
    struct closing* self = arg;
    reading* r           = malloc(sizeof *r);
    char ask[128];
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", self->own);
    for (int round = 0; r && round < ROUNDS; round++) {
        int status = ASK(r, ob_machine, self->lib, ask);
        if (status != RX_OK && !(status == RX_BADARG && strstr(r->text, "is closed")))
            self->wrong++;
    }
    self->wrong += r ? 0 : 1;
    free(r);
    return NULL;
}

static void check_close_under_threads(const char* folder, const char* own)
{
    const char* check
        = "eight threads calling while one closes: each call answers or is refused as closed";
    static reading r;
    ob_backend* lib = NULL;
    if (ASK(&r, ob_open, folder, &lib) != RX_OK) {
        fail(check, r.text);
        return;
    }
    pthread_t threads[REFUSING_THREADS];
    struct closing work[REFUSING_THREADS];
    for (int i = 0; i < REFUSING_THREADS; i++) {
        work[i] = (struct closing){ lib, own, 0 };
        if (pthread_create(&threads[i], NULL, call_while_closing, &work[i]) != 0) {
            fail(check, "a thread could not start");
            return;
        }
    }
    int closed = 0;
    while (!closed)
        closed = ASK(&r, ob_close, lib) == RX_OK;
    int wrong = 0;
    for (int i = 0; i < REFUSING_THREADS; i++) {
        pthread_join(threads[i], NULL);
        wrong += work[i].wrong;
    }
    verdict(&r, wrong == 0, check);
}

/* The target ids of the four requests every backend is asked: its own is served, the others refused
 * naming the one it serves. */
static const char* const TARGETS[] = { "host", "cuda", "embedded-c", "bogus" };

static void check_targets(ob_backend* lib, const char* name, const char* own)
{
    static reading r;
    char ask[128], expect[128], check[256];
    snprintf(expect, sizeof expect, "%s|serves the target %s", name, own);
    for (size_t i = 0; i < sizeof TARGETS / sizeof *TARGETS; i++) {
        if (strcmp(TARGETS[i], own) == 0)
            continue;
        snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", TARGETS[i]);
        snprintf(check, sizeof check,
            "facts of the target %s is refused naming the library and its target", TARGETS[i]);
        ASK(&r, ob_facts, lib, TARGETS[i], "c++ || v || d", NULL);
        check_refused(&r, expect, check);
        snprintf(check, sizeof check,
            "machine of the target %s is refused naming the library and its target", TARGETS[i]);
        ASK(&r, ob_machine, lib, ask);
        check_refused(&r, expect, check);
    }
}

/* The writer entry answers one part, asked of no machine, and it is exactly the `writer` member of
   the facts answer `facts`. */
static void check_writer(ob_backend* lib, const char* facts)
{
    static reading w;
    static char member[(1 << 16) + 16];
    int answered = ASK(&w, ob_writer, lib) == RX_OK && w.len > 0 && w.part_lens[1] == 0;
    verdict(&w, answered, "the writer entry answers one part");
    snprintf(member, sizeof member, "\"writer\":%s", w.text);
    verdict(&w, answered && strstr(facts, member) != NULL,
        "the writer entry answers the writer member of the facts answer");
}

/* The facts of the library's own target, on a machine stated whole, are answered as JSON from the
   documents beside the library. */
static void check_own_facts(ob_backend* lib, const char* own)
{
    static reading r;
    int device           = strcmp(own, "cuda") == 0;
    const char* compiler = device ? "nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0"
                                  : "c++ || clang version 21.0.0 || 0";
    const char* stated   = device
        ? "{\"device_release\": \"12.6\", \"device_arch\": \"sm_80\"}"
        : "{\"headers\": \"roots\", \"gcc\": false, \"isa\": \"arm64\", \"l1d_bytes\": 131072, "
          "\"l2_bytes\": 16777216, \"cache_source\": \"stated\"}";
    if (strcmp(own, "embedded-c") == 0)
        stated = NULL; /* its facts read no machine */
    int ok
        = ASK(&r, ob_facts, lib, own, compiler, stated) == RX_OK && r.len > 0 && r.text[0] == '{';
    verdict(&r, ok, "the facts of its own target are answered as JSON");
    if (ok)
        check_writer(lib, r.text);
}

/* The documents the library ships: an unknown name is refused listing them, and each listed one
 * answers JSON. */
static void check_cards(ob_backend* lib)
{
    static reading r;
    char listed[512], check[256];
    ASK(&r, ob_card, lib, "no_such_document.json");
    check_refused(&r, "the unknown document no_such_document.json|the documents are",
        "an unknown data document is refused listing the documents");
    const char* from = strstr(r.text, "the documents are ");
    if (!from)
        return;
    snprintf(listed, sizeof listed, "%s", from + strlen("the documents are "));
    for (char* document = strtok(listed, ", "); document; document = strtok(NULL, ", ")) {
        snprintf(check, sizeof check, "the document %s answers JSON text", document);
        verdict(
            &r, ASK(&r, ob_card, lib, document) == RX_OK && r.len > 0 && r.text[0] == '{', check);
    }
}

/* The machine the library's tools run on: always stated (what needs a tool the machine lacks is not
 * run: check_build). */
static void check_machine(ob_backend* lib, const char* own)
{
    static reading r;
    char ask[128];
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", own);
    if (ASK(&r, ob_machine, lib, ask) != RX_OK || !strstr(r.text, "\"tools_absent\":")) {
        fail("the machine of its own target is stated with a tools_absent member", r.text);
        return;
    }
    pass("the machine of its own target is stated with a tools_absent member");
}

/* A library that carries a runtime door says what it is through eg_library_info. */
static void check_runtime(ob_backend* lib, const char* name, int device)
{
    static const reading none = { .text = "the runtime door answered otherwise" };
    typedef eg_status (*library_info)(struct eg_library_info*);
    library_info info_of = (library_info)ob_runtime_symbol(lib, "eg_library_info");
    struct eg_library_info info;
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    if (!info_of || info_of(&info) != EG_OK) {
        fail("the runtime door answers eg_library_info", "the library exports no answer");
        return;
    }
    verdict(&none, info.abi_major == EG_DOOR_VERSION_MAJOR,
        "the runtime door speaks this tree's major version");
    verdict(&none, strcmp(info.name, name) == 0,
        "the runtime door names the library as its manifest does");
    verdict(&none, info.device_type == (device ? 2 : 1),
        "the runtime door states the DLPack device type of the library's target");
}

/* A caller built for another door major (the next one, or the unset 0) is refused BAD_REQUEST by
   the library itself, and the context it leaves holds the reason: the text names the field and the
   door this library speaks. */
static void check_runtime_door_version(ob_backend* lib)
{
    typedef eg_status (*ctx_new)(const struct eg_ctx_settings*, eg_ctx**);
    typedef eg_status (*ctx_error)(eg_ctx*, char*, size_t, size_t*);
    typedef eg_status (*ctx_free)(eg_ctx*);
    ctx_new make       = (ctx_new)ob_runtime_symbol(lib, "eg_ctx_new");
    ctx_error error_of = (ctx_error)ob_runtime_symbol(lib, "eg_error");
    ctx_free release   = (ctx_free)ob_runtime_symbol(lib, "eg_ctx_free");
    const char* check  = "the runtime door refuses a caller of another door major by name";
    if (!make || !error_of || !release) {
        fail(check, "the library exports no context entry");
        return;
    }
    const uint32_t majors[] = { EG_DOOR_VERSION_MAJOR + 1u, 0u };
    char text[256], why[512];
    for (size_t i = 0; i < sizeof majors / sizeof *majors; i++) {
        struct eg_ctx_settings settings;
        memset(&settings, 0, sizeof settings);
        settings.struct_size = sizeof settings;
        settings.abi_major   = majors[i];
        eg_ctx* made         = NULL;
        size_t len           = 0;
        memset(text, 0, sizeof text);
        eg_status status = make(&settings, &made);
        int named        = made && error_of(made, text, sizeof text, &len) == EG_OK
            && strstr(text, "abi_major") && strstr(text, "eagle-door/");
        if (made)
            release(made);
        if (status != EG_BAD_REQUEST || !named) {
            snprintf(why, sizeof why, "abi_major %u: status %d, text \"%s\"", (unsigned)majors[i],
                (int)status, text);
            fail(check, why);
            return;
        }
    }
    pass(check);
}

/* Threads that refuse at the same time on one library handle. Each has a context of its own and
   asks for a refusal that names it (a target no library serves, so the text carries the thread's
   number), then makes a call that succeeds. The refusal's text and code must be the thread's own: a
   refusal is the call's, not the library's, and the library keeps nothing between calls. */

struct refusing {
    ob_backend* lib;
    const char* own;
    int number;
    int wrong; /* rounds whose refusal text or code was not this thread's */
};

static void* refuse_in_rounds(void* arg)
{
    struct refusing* self = arg;
    reading* r            = malloc(sizeof *r);
    char ask[128], marker[32];
    snprintf(marker, sizeof marker, "mark%d_", self->number);
    for (int round = 0; r && round < ROUNDS; round++) {
        snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", marker);
        int status = ASK(r, ob_machine, self->lib, ask);
        if (status != RX_REFUSED || !strstr(r->text, marker) || strcmp(r->code, "bad_request") != 0)
            self->wrong++;
        snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", self->own);
        if (ASK(r, ob_machine, self->lib, ask) != RX_OK)
            self->wrong++;
    }
    self->wrong += r ? 0 : 1;
    free(r);
    return NULL;
}

static void check_concurrent_refusals(ob_backend* lib, const char* own)
{
    pthread_t threads[REFUSING_THREADS];
    struct refusing work[REFUSING_THREADS];
    int wrong = 0;
    for (int i = 0; i < REFUSING_THREADS; i++) {
        work[i] = (struct refusing){ lib, own, i, 0 };
        if (pthread_create(&threads[i], NULL, refuse_in_rounds, &work[i]) != 0) {
            fail("threads refuse on one library handle", "a thread could not start");
            return;
        }
    }
    for (int i = 0; i < REFUSING_THREADS; i++) {
        pthread_join(threads[i], NULL);
        wrong += work[i].wrong;
    }
    if (wrong) {
        char why[128];
        snprintf(why, sizeof why,
            "%d refusals carried another thread's text or code, or a call that must succeed "
            "refused",
            wrong);
        fail("threads refusing on one library handle each read their own text and code", why);
    } else
        pass("threads refusing on one library handle each read their own text and code");
}

/* Threads that render different units on one library handle. The unit is one assignment (a + b to
   y) and only its name differs from thread to thread; the contract is the typed host unit the
   writers take, with the slots listed, since a C unit has one argument per slot. Every library that
   serves a device-free target (host, embedded C) runs it. A thread reads the four parts of its own
   answer: the entry part must be its own unit name and the text must name it. */
static const char RENDER_DUMP[]
    = "raptor.ir.dump/3\nn|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), "
      "('name', 'a'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', "
      "()))\nn|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'b'), "
      "('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', "
      "()))\nn|Op|f64|()|None|(#0, #1)|(('kind', 'add'), ('literal', "
      "None))\nn|Assign|f64|()|None|(#2,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), "
      "('axes', ()))\nroot|#0\nroot|#1\nroot|#2\nroot|#3\n";
static const char RENDER_CONTRACT[]
    = "{\"v\":3,\"name\":\"%s\",\"scalar\":\"Float64\",\"kind\":{\"guard\":"
      "\"Default\",\"samples\":false,\"sink\":\"Plain\"},\"form\":\"Plain\",\"sinks\":[3],\"walk\":{"
      "\"access\":\"SampleLocal\",\"slots\":[{\"role\":\"PlaneIn\",\"name\":\"a\",\"dtype\":"
      "\"F64\",\"shape\":[],\"index\":0,\"zeroed\":false},{\"role\":\"PlaneIn\",\"name\":\"b\","
      "\"dtype\":\"F64\",\"shape\":[],\"index\":1,\"zeroed\":false},{\"role\":\"Mutable\",\"name\":"
      "\"y\",\"dtype\":\"F64\",\"shape\":[],\"index\":2,\"zeroed\":false}]},\"rows\":1,\"build\":{"
      "\"form\":{\"lazy_leaf_width\":32,\"rolled_fold_min\":16,\"lean_width\":4,\"uniform_run\":32"
      "%s},\"fold_form\":\"Auto\",\"lanes\":{\"run_max\":32,\"block_run\":1024,\"tile\":[64,1024]},"
      "\"linalg_max_dim\":32,\"cells_row\":32,\"blend\":true,\"warps\":1},\"machine\":{\"isa\":"
      "\"Arm64\",\"exact_libm\":true,\"routed_pow\":false,\"select_weight\":{}},\"exports\":"
      "\"Derived\",\"literal_table\":false,\"planed_scratch\":[]}";

/* Writes the render contract of the unit named name into out: its build states the bound of one
   thread's stack for a host body when the library's own build card states one, as a lowering by
   that library does, and none when the card states none. Returns 0 when the card cannot be read or
   the contract does not fit. */
static int render_contract(ob_backend* lib, const char* name, char* out, size_t size)
{
    static const char key[] = "\"host_stack_bytes\"";
    reading* r              = malloc(sizeof *r);
    char member[64]         = "";
    int read                = r && ASK(r, ob_card, lib, "build.json") == RX_OK;
    const char* at          = read ? strstr(r->text, key) : NULL;
    if (at) {
        at += sizeof key - 1;
        at += strspn(at, " :");
        snprintf(member, sizeof member, ",%s:%ld", key, strtol(at, NULL, 10));
    }
    free(r);
    int len = snprintf(out, size, RENDER_CONTRACT, name, member);
    return read && len > 0 && (size_t)len < size;
}

struct rendering {
    ob_backend* lib;
    int number;
    int wrong; /* rounds whose bytes were not this thread's */
};

static void* render_in_rounds(void* arg)
{
    struct rendering* self = arg;
    reading* r             = malloc(sizeof *r);
    char name[32], contract[2048];
    const rx_node sinks[] = { 3 };
    snprintf(name, sizeof name, "unit%dx", self->number);
    int stated = render_contract(self->lib, name, contract, sizeof contract);
    self->wrong += stated ? 0 : 1;
    for (int round = 0; r && stated && round < ROUNDS; round++) {
        int status = ASK(r, ob_render, self->lib, RENDER_DUMP, sizeof RENDER_DUMP - 1, "", NO_SLOTS,
            NULL, "[]", sinks, 1, contract, strlen(contract));
        const char* entry = r->text + r->part_lens[0] + r->part_lens[1];
        if (status != RX_OK || r->part_lens[2] != strlen(name)
            || strncmp(entry, name, r->part_lens[2]) != 0 || !strstr(r->text, name))
            self->wrong++;
    }
    self->wrong += r ? 0 : 1;
    free(r);
    return NULL;
}

static void check_concurrent_renders(ob_backend* lib, const char* own)
{
    const char* check
        = "threads rendering different units on one library handle each read their own bytes";
    pthread_t threads[REFUSING_THREADS];
    struct rendering work[REFUSING_THREADS];
    int wrong = 0;
    if (strcmp(own, "host") != 0 && strcmp(own, "embedded-c") != 0) {
        not_run(check, "the unit is a host unit and the library serves a device target");
        return;
    }
    for (int i = 0; i < REFUSING_THREADS; i++) {
        work[i] = (struct rendering){ lib, i, 0 };
        if (pthread_create(&threads[i], NULL, render_in_rounds, &work[i]) != 0) {
            fail(check, "a thread could not start");
            return;
        }
    }
    for (int i = 0; i < REFUSING_THREADS; i++) {
        pthread_join(threads[i], NULL);
        wrong += work[i].wrong;
    }
    if (wrong) {
        char why[128];
        snprintf(why, sizeof why,
            "%d rounds read bytes that were not their own, or a render refused", wrong);
        fail(check, why);
    } else
        pass(check);
}

/* Appends the JSON string form of the text to out (quotes included) and returns the new end, or
 * NULL when it does not fit. */
static char* json_string(char* out, const char* end, const char* text, size_t len)
{
    if (out + 2 > end)
        return NULL;
    *out++ = '"';
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        char piece[8];
        int n = c == '"' || c == '\\' ? snprintf(piece, sizeof piece, "\\%c", c)
            : c < 0x20                ? snprintf(piece, sizeof piece, "\\u%04x", c)
                                      : snprintf(piece, sizeof piece, "%c", c);
        if (out + n + 2 > end)
            return NULL;
        memcpy(out, piece, (size_t)n);
        out += n;
    }
    *out++ = '"';
    return out;
}

/* A machine that has the library's tools builds a unit through them: the unit is rendered by the
   library (the same one the threads render), its text is built, an artifact is answered, and a
   second call for the same unit and machine is a hit that runs no tool. The first answer states the
   seconds of the build and a report that holds the compiler's complaint. A machine without the
   tools, and a library that serves a device target (whose unit needs a device), are NOT RUN rows
   with the reason. */
static void check_build(ob_backend* lib, const char* own, const char* units)
{
    const char* check = "a unit rendered by the library is built through its tools and the same "
                        "unit is then a hit";
    static reading r;
    static char machine[1 << 16];
    char contract[2048], ask[128];
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", own);
    if (ASK(&r, ob_machine, lib, ask) != RX_OK) {
        fail(check, r.text);
        return;
    }
    snprintf(machine, sizeof machine, "%s", r.text);
    size_t len = r.len;
    if (!strstr(machine, "\"tools_absent\":null")) {
        not_run(check,
            "the machine lacks the library's tools (the machine's own tools_absent says which)");
        return;
    }
    if (strcmp(own, "host") != 0 && strcmp(own, "embedded-c") != 0) {
        not_run(check, "the library serves a device target: its unit is built by the device rows");
        return;
    }
    const rx_node sinks[] = { 3 };
    if (!render_contract(lib, "conformance_unit", contract, sizeof contract)) {
        fail(check, "the library's build card could not be read into the render contract");
        return;
    }
    static char rendered[1 << 16], unit[1 << 21];
    if (ASK(&r, ob_render, lib, RENDER_DUMP, sizeof RENDER_DUMP - 1, "", NO_SLOTS, NULL, "[]",
            sinks, 1, contract, strlen(contract))
        != RX_OK) {
        fail(check, r.text);
        return;
    }
    size_t lens[4] = { r.part_lens[0], r.part_lens[1], r.part_lens[2], r.part_lens[3] };
    memcpy(rendered, r.text, sizeof rendered);
    char* end = unit + sizeof unit;
    char* at  = unit + snprintf(unit, sizeof unit, "{\"name\":\"conformance_unit\",\"text\":");
    at        = json_string(at, end, rendered, lens[0]);
    /* the machine crosses as the text of its answer, as the merge's ask carries it */
    if (at && at + 16 < end)
        at = json_string(at + snprintf(at, (size_t)(end - at), ",\"machine\":"), end, machine, len);
    if (!at || at + 2 > end) {
        fail(check, "the rendered unit and the machine do not fit the build request");
        return;
    }
    *at++ = '}';
    if (ASK(&r, ob_build, lib, unit, (size_t)(at - unit), units) != RX_OK) {
        fail(check, r.text);
        return;
    }
    if (!strstr(r.text, "\"artifact\":\"") || !strstr(r.text, "\"hit\":false")) {
        fail(check, "the first build answered no artifact, or a hit");
        return;
    }
    if (!strstr(r.text, "\"seconds\":") || strstr(r.text, "\"seconds\":null")
        || !strstr(r.text, "\"report\":{") || !strstr(r.text, "\"complaint\":")) {
        fail(check, "the first build kept no seconds, or no report with the compiler's complaint");
        return;
    }
    if (ASK(&r, ob_build, lib, unit, (size_t)(at - unit), units) != RX_OK
        || !strstr(r.text, "\"hit\":true")) {
        fail(check, "the second build of the same unit was not a hit");
        return;
    }
    pass(check);
}

/* The publish inputs of one build are one fact, this file of the repository (the conformance run
   starts at its root); {work} stands for the folder of the build's files. */
#define PUBLISH_INPUTS_FILE "components/lowering/tests/data/publish_inputs.json"

/* The build's files: each name the publish inputs state, written under the work folder. */
static const char* const PUBLISH_FILES[] = { "linked.so", "k.c", "k.o", "k.img.src", "k.img" };

/* Writes the files of PUBLISH_FILES under work and reads PUBLISH_INPUTS_FILE into text (size cap)
   with each {work} replaced by the folder; returns the length, or 0 when a file cannot be written,
   the inputs cannot be read or the text does not fit. */
static size_t publish_inputs(const char* work, char* text, size_t cap)
{
    mkdir(work, 0755);
    char path[1024], raw[1 << 13];
    for (size_t i = 0; i < sizeof PUBLISH_FILES / sizeof *PUBLISH_FILES; i++) {
        snprintf(path, sizeof path, "%s/%s", work, PUBLISH_FILES[i]);
        FILE* file = fopen(path, "w");
        if (!file)
            return 0;
        fputs(PUBLISH_FILES[i], file);
        fclose(file);
    }
    FILE* source = fopen(PUBLISH_INPUTS_FILE, "r");
    if (!source)
        return 0;
    size_t got = fread(raw, 1, sizeof raw - 1, source);
    fclose(source);
    raw[got] = 0;
    while (got > 0 && (raw[got - 1] == '\n' || raw[got - 1] == ' '))
        raw[--got] = 0;
    size_t len = 0;
    for (const char* at = raw; *at;) {
        const char* mark = strstr(at, "{work}");
        size_t keep      = mark ? (size_t)(mark - at) : strlen(at);
        int put = snprintf(text + len, cap - len, "%.*s%s", (int)keep, at, mark ? work : "");
        if (put < 0 || (size_t)put >= cap - len)
            return 0;
        len += (size_t)put;
        at += keep + (mark ? sizeof "{work}" - 1 : 0);
    }
    return len;
}

/* Whether the file `name` of `folder` exists. */
static int holds(const char* folder, const char* name)
{
    char path[1100];
    snprintf(path, sizeof path, "%s/%s", folder, name);
    FILE* file = fopen(path, "r");
    if (file)
        fclose(file);
    return file != NULL;
}

/* The library publishes a build, and the record entries answer it: the publish answers the record
   the folder holds, a second publish of the key answers the same, ob_published reads it back, a
   malformed inputs text is refused by name, and ob_store resets what the publish wrote. */
static void check_publish(ob_backend* lib, const char* units)
{
    static reading r, again, read_back;
    static char inputs[1 << 14];
    char work[512], root[512], folder[1100];
    mkdir(units, 0755);
    snprintf(work, sizeof work, "%s/publish_work", units);
    snprintf(root, sizeof root, "%s/publish_root", units);
    size_t len = publish_inputs(work, inputs, sizeof inputs);
    if (!len) {
        fail("the library publishes a build whole", "the inputs could not be written or read");
        return;
    }
    snprintf(folder, sizeof folder, "%s/builds/%.64s", root, strstr(inputs, "\"key\":\"") + 7);
    int32_t status = ASK(&r, ob_publish, lib, inputs, len, root);
    int whole      = status == RX_OK && strncmp(r.text, "{\"key\":\"c3c3", 12) == 0
        && holds(folder, "published.json");
    verdict(&r, whole, "the library publishes a build whole and answers its record");
    int same = ASK(&again, ob_publish, lib, inputs, len, root) == RX_OK
        && strcmp(again.text, r.text) == 0;
    verdict(&again, same, "a second publish of one key answers the first record");
    int back = ASK(&read_back, ob_published, folder, "{}") == RX_OK
        && strcmp(read_back.text, r.text) == 0 && strstr(r.text, "\"place\":\"") != NULL;
    verdict(&read_back, back, "the published record is read back as the publish answered it");
    char by_key[160];
    snprintf(by_key, sizeof by_key, "{\"key\": \"%.64s\"}", strstr(inputs, "\"key\":\"") + 7);
    int keyed = ASK(&read_back, ob_published, root, by_key) == RX_OK
        && strcmp(read_back.text, r.text) == 0;
    verdict(
        &read_back, keyed, "a build is read back by its key from the root it was published under");
    int absent = ASK(&read_back, ob_published, root, "{\"key\": \"nobody\"}") == RX_OK
        && strcmp(read_back.text, "{\"place\":null}") == 0;
    verdict(&read_back, absent, "a key nobody published answers a null place, not a refusal");
    ASK(&again, ob_published, root, "{\"key\": \"a\", \"unit\": \"b\"}");
    check_refused(&again, "published|published ask|at most one",
        "an ask naming a key and a unit is refused by name");
    ASK(&again, ob_published, root, "{\"Unit\": \"b\"}");
    check_refused(&again, "published|published ask|'Unit'",
        "an ask with an unknown member is refused naming it");
    ASK(&again, ob_publish, lib, "{}", 2, root);
    check_refused(
        &again, "publish|publish inputs|where", "a malformed publish text is refused by name");
    ASK(&again, ob_store, "stats", root);
    check_refused(
        &again, "store|stats|reset", "an operation the store does not answer is refused by name");
    int reset = ASK(&again, ob_store, "reset", root) == RX_OK && strstr(again.text, "builds")
        && !holds(folder, "published.json");
    verdict(&again, reset, "the store resets the builds a publish wrote");
}

/* The plan over a roster of the library's own target (one row that leads) names the target and the
   library, and a key is 64 hex digits, one per inputs. */
static void check_plan_and_key(const char* own, const char* name)
{
    static reading r, other;
    char roster[256], targets[96], want_target[96], want_aerie[96], want_shown[96], shown[64];
    /* the word a user reads is the machine name with each underscore written as a dash */
    snprintf(shown, sizeof shown, "%s", name);
    for (char* at = shown; *at; at++)
        if (*at == '_')
            *at = '-';
    snprintf(roster, sizeof roster,
        "{\"aeries\":[{\"name\":\"%s\",\"shown\":\"%s\",\"targets\":[{\"request\":\"%s\","
        "\"cut\":\"leads\",\"entry\":\"device\"}]}]}",
        name, shown, own);
    snprintf(targets, sizeof targets, "[\"%s\"]", own);
    snprintf(want_target, sizeof want_target, "\"target\":\"%s\"", own);
    snprintf(want_aerie, sizeof want_aerie, "\"aerie\":\"%s\"", name);
    snprintf(want_shown, sizeof want_shown, "\"backend\":\"%s\"", shown);
    int planned = ASK(&r, ob_plan, roster, targets) == RX_OK && strstr(r.text, want_target)
        && strstr(r.text, want_aerie) && strstr(r.text, want_shown);
    verdict(&r, planned,
        "the plan over a roster of the library's own target names the target and the library, "
        "by machine name and as a user reads it");
    static const char KEY_INPUTS[] = "{\"steps\":[{\"identity\":\"i\",\"machine_key\":\"m\"}],"
                                     "\"requests\":[\"%s\"],\"dumps\":[\"d\"]}";
    char first[160], second[160];
    snprintf(first, sizeof first, KEY_INPUTS, "r");
    snprintf(second, sizeof second, KEY_INPUTS, "r2");
    int keyed = ASK(&r, ob_build_key, first) == RX_OK && ASK(&other, ob_build_key, second) == RX_OK
        && strlen(r.text) == sizeof "{\"key\":\"\"}" - 1 + 64 && strcmp(r.text, other.text) != 0;
    verdict(&r, keyed, "a build key is 64 hex digits and another request gives another key");
}

/* A dump of another IR version is refused by name at the library's door, by the two entries that
   load a dump (lowering and rendering), before they read anything else of the request: the text
   names the contract asked and the one it reads, so a caller sees what to regenerate. The version
   refused is the one after the version RENDER_DUMP states, which the library accepts. */
static void check_dump_version_refusals(ob_backend* lib)
{
    static const char FORMAT[] = "raptor.ir.dump/";
    static reading r;
    char header[64], next_version[96], names[128];
    if (strncmp(RENDER_DUMP, FORMAT, sizeof FORMAT - 1) != 0) {
        fail("a dump of another IR version is refused naming the version",
            "the accepted dump states no version");
        return;
    }
    long accepted = strtol(RENDER_DUMP + sizeof FORMAT - 1, NULL, 10);
    snprintf(header, sizeof header, "%s%ld", FORMAT, accepted + 1);
    int len = snprintf(next_version, sizeof next_version, "%s\nroot|#0\n", header);
    snprintf(names, sizeof names, "contract %ld|contract %ld", accepted + 1, accepted);
    ASK(&r, ob_lower, lib, next_version, (size_t)len, "", "{}", 2);
    check_refused(&r, names, "lowering a dump of another IR version is refused naming the version");
    ASK(&r, ob_render, lib, next_version, (size_t)len, "", NO_SLOTS, NULL, "[]", NULL, 0, "{}", 2);
    check_refused(
        &r, names, "rendering a dump of another IR version is refused naming the version");
}

int main(int argc, char** argv)
{
    if (argc != 7) {
        fprintf(stderr,
            "usage: conformance <backend folder> <runtime 0|1> <device 0|1> <door-number-1 fixture "
            "folder> <replies fixture folder> <folder for built units>\n");
        return 2;
    }
    static reading r, roster;
    ob_backend* lib = NULL;
    char name[64], id[65], folders[1024], target[64], own[64];
    check_loader_refusals(argv[4]);
    if (ASK(&r, ob_open, argv[1], &lib) != RX_OK) {
        fail("the library opens through the loader from its folder", r.text);
        return 1;
    }
    pass("the library opens through the loader from its folder");
    snprintf(name, sizeof name, "%s", ob_name(lib));
    snprintf(folders, sizeof folders, "[\"%s\"]", argv[1]);
    int rostered = ASK(&roster, ob_roster, folders) == RX_OK
        && strstr(roster.text, "\"refused\":{}") && strstr(roster.text, "\"aeries\":[{");
    verdict(&roster, rostered, "the manifest folder is accepted by the roster");
    snprintf(target, sizeof target, "\"name\":\"%s\"", name);
    verdict(&roster, strstr(roster.text, target) != NULL,
        "the roster names the library as the table does");
    snprintf(id, sizeof id, "%s", ob_identity(lib));
    int hex = strlen(id) == 64 && strspn(id, "0123456789abcdef") == 64;
    verdict(&roster, hex && strcmp(id, ob_identity(lib)) == 0,
        "the identity is 64 hex digits and is answered the same twice");
    if (hex)
        printf("IDENTITY %s\n", id);
    /* The library's own target id: the one request of its first manifest row, in its canonical
     * spelling. */
    const char* request = strstr(roster.text, "\"request\":\"");
    int own_ok          = 0;
    if (request) {
        char row[64];
        snprintf(row, sizeof row, "%.*s", (int)strcspn(request + 11, "\""), request + 11);
        own_ok = ASK(&r, ob_target_id, row) == RX_OK;
        snprintf(own, sizeof own, "%s", r.text);
    }
    if (!own_ok) {
        fail("the manifest's request has a canonical target id", r.text);
        return 1;
    }
    check_targets(lib, name, own);
    check_own_facts(lib, own);
    check_cards(lib);
    check_machine(lib, own);
    check_dump_version_refusals(lib);
    check_plan_and_key(own, name);
    check_publish(lib, argv[6]);
    check_concurrent_refusals(lib, own);
    check_concurrent_renders(lib, own);
    check_build(lib, own, argv[6]);
    check_close_waits_for_answers(argv[1], own);
    check_close_under_threads(argv[1], own);
    check_null_cells(lib, own);
    check_null_table(argv[1], own);
    check_library_replies(argv[5]);
    if (argv[2][0] == '1') {
        check_runtime(lib, name, argv[3][0] == '1');
        check_runtime_door_version(lib);
    }
    ASK(&r, ob_close, lib);
    return failures ? 1 : 0;
}
