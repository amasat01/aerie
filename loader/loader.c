/* Opens a backend library from its folder and drives it through its one entry symbol, aerie_v1.
   Owns the C functions of contract/aerie.h: every call's outcome is one answer the caller frees;
   the loader keeps nothing between calls beyond the handle (its library, table, one atomic word
   and copies of the name and identity). */
/* strndup and the dl functions are POSIX: a strict C11 build on glibc hides them without this. */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aerie.h"

#ifdef __APPLE__
#define LIBRARY_SUFFIX "dylib"
#else
#define LIBRARY_SUFFIX "so"
#endif

/* The closed flag of a handle's word; the bits below it count calls in flight and answers alive. */
#define CLOSED ((uint64_t)1 << 63)

/* A library and its table, written once by ob_open; the word is the only member that changes. */
struct ob_backend {
    void* handle;
    const ob_table* table;
    _Atomic uint64_t word;
    char name[64];
    char shown[64]; /* the word a user reads for name */
    char identity[65];
};

/* One answer: what ob_answer_view copies out, the library reply it holds on RX_OK, and the handle
   whose count it holds. A refusal's text is the loader's own, allocated with the answer. */
struct ob_answer {
    int32_t status;
    uint32_t n_parts;
    const char* code;
    const char* text;
    size_t len;
    size_t part_lens[4];
    int is_static;
    ob_backend* lib;
    void (*release)(ob_reply*);
    ob_reply reply;
};

/* The codes an answer may carry: the loader's static copies, valid for the process. */
static const char* const CODES[] = { "", "bad_request", "tool_absent", "over_budget", "timed_out",
    "out_of_memory", "tool_failed", "io", "door_number" };

/* The loader's static copy of code, or NULL for a code the door does not know. NULL reads as "". */
static const char* known_code(const char* code)
{
    if (!code)
        return CODES[0];
    for (size_t i = 0; i < sizeof CODES / sizeof CODES[0]; i++)
        if (strcmp(code, CODES[i]) == 0)
            return CODES[i];
    return NULL;
}

static ob_answer EMPTY = { RX_OK, 1, "", "", 0, { 0 }, 1, NULL, NULL, { 0 } };

/* The out-of-memory answer of each step: static, so a call that cannot allocate still answers. */
#define OUT_OF_MEMORY(step)                                                                        \
    { RX_REFUSED, 1, "out_of_memory", step ": out of memory", sizeof step ": out of memory" - 1,   \
        { sizeof step ": out of memory" - 1 }, 1, NULL, NULL, { 0 } }
static ob_answer OOM[] = { OUT_OF_MEMORY("open"), OUT_OF_MEMORY("close"), OUT_OF_MEMORY("load"),
    OUT_OF_MEMORY("declare"), OUT_OF_MEMORY("canonical"), OUT_OF_MEMORY("render"),
    OUT_OF_MEMORY("facts"), OUT_OF_MEMORY("lower"), OUT_OF_MEMORY("card"), OUT_OF_MEMORY("machine"),
    OUT_OF_MEMORY("build"), OUT_OF_MEMORY("link"), OUT_OF_MEMORY("state"), OUT_OF_MEMORY("merge"),
    OUT_OF_MEMORY("raise"), OUT_OF_MEMORY("author"), OUT_OF_MEMORY("target_id"),
    OUT_OF_MEMORY("roster"), OUT_OF_MEMORY("serving"), OUT_OF_MEMORY("publish"),
    OUT_OF_MEMORY("plan"), OUT_OF_MEMORY("build_key"), OUT_OF_MEMORY("published"),
    OUT_OF_MEMORY("store") };

/* The static out-of-memory answer of step. */
static ob_answer* out_of_memory(const char* step)
{
    for (size_t i = 0; i < sizeof OOM / sizeof OOM[0]; i++) {
        size_t n = strlen(step);
        if (strncmp(OOM[i].text, step, n) == 0 && OOM[i].text[n] == ':')
            return &OOM[i];
    }
    return &OOM[0];
}

/* Gives back the one a call or an answer holds on lib's word. */
static void leave(ob_backend* lib)
{
    if (lib)
        atomic_fetch_sub(&lib->word, 1);
}

/* Sets *out to a refusal of status and code whose text is "<step>: <message>", or the message alone
   when named is 0, holding lib's count (given back when the answer cannot be allocated); returns
   status. */
static int32_t refuse_text(ob_backend* lib, ob_answer** out, int32_t status, const char* code,
    const char* step, int named, const char* message)
{
    size_t len       = (named ? strlen(step) + 2 : 0) + strlen(message);
    ob_answer* found = calloc(1, sizeof *found + len + 1);
    if (!found) {
        leave(lib);
        *out = out_of_memory(step);
        return RX_REFUSED;
    }
    char* text = (char*)(found + 1);
    if (named)
        snprintf(text, len + 1, "%s: %s", step, message);
    else
        snprintf(text, len + 1, "%s", message);
    found->status       = status;
    found->n_parts      = 1;
    found->code         = known_code(code) ? known_code(code) : CODES[0];
    found->text         = text;
    found->len          = len;
    found->part_lens[0] = len;
    found->lib          = lib;
    *out                = found;
    return status;
}

/* The refusal "<step>: <message>" of status and code, the message made as printf makes it. */
static int32_t refuse(ob_backend* lib, ob_answer** out, int32_t status, const char* code,
    const char* step, const char* format, ...)
{
    char message[4096];
    va_list args;
    va_start(args, format);
    vsnprintf(message, sizeof message, format, args);
    va_end(args);
    return refuse_text(lib, out, status, code, step, 1, message);
}

/* Starts a call on lib: refuses a NULL or closed handle, else adds one to its count. */
static int32_t enter(ob_backend* lib, const char* step, ob_answer** out)
{
    if (!lib)
        return refuse(NULL, out, RX_BADARG, "", step, "no backend given");
    uint64_t was = atomic_fetch_add(&lib->word, 1);
    if (was & CLOSED) {
        atomic_fetch_sub(&lib->word, 1);
        return refuse(NULL, out, RX_BADARG, "", step, "the %s backend is closed", lib->name);
    }
    return RX_OK;
}

/* A reply prepared as the door states: struct_size set, the pointers NULL, the rest 0. */
static ob_reply fresh_reply(void)
{
    ob_reply reply;
    memset(&reply, 0, sizeof reply);
    reply.struct_size = (uint32_t)sizeof reply;
    return reply;
}

/* The first check a reply fails, or NULL: a status of the four, a text, its parts and its code. */
static const char* broken(int32_t status, const ob_reply* reply, uint32_t parts)
{
    if (status != RX_OK && status != RX_REFUSED && status != RX_BADARG && status != RX_PANIC)
        return "a status outside the four";
    if (!reply->text)
        return "no text";
    if (reply->n_parts != parts)
        return "a count of parts the call does not give";
    size_t sum = 0;
    for (uint32_t i = 0; i < 4; i++)
        sum += i < parts ? reply->part_lens[i] : 0;
    if (sum != reply->len)
        return "lengths that do not add up";
    if (reply->text[reply->len] != 0)
        return "a text without its NUL";
    if (!known_code(reply->code))
        return "a code the door does not know";
    if (status != RX_REFUSED && reply->code && *reply->code)
        return "a code on a status that carries none";
    return NULL;
}

/* Makes the answer of a member's reply (the reply protocol of the door) and returns its status. On
   RX_OK the answer holds the reply until it is freed; otherwise the message is copied with its
   step and the reply released now. */
static int32_t answer_reply(ob_backend* lib, void (*release)(ob_reply*), const char* step,
    int32_t status, ob_reply* reply, uint32_t ok_parts, ob_answer** out)
{
    if (status == RX_BADARG && !reply->text)
        return refuse(lib, out, RX_BADARG, "", step, "ob_reply: size %zu, the library's differs",
            sizeof *reply);
    const char* why = broken(status, reply, status == RX_OK ? ok_parts : 1);
    if (why) {
        if (reply->text)
            release(reply);
        return refuse(lib, out, RX_PANIC, "", step, "the library's reply breaks the door: %s", why);
    }
    if (status != RX_OK) {
        /* A step that declines a construct (RX_REFUSED, code "") states what the caller changes,
           and its sentence is the answer; every other outcome keeps the step that locates it. */
        int declined  = status == RX_REFUSED && (!reply->code || !*reply->code);
        int32_t given = refuse_text(lib, out, status, reply->code, step, !declined, reply->text);
        release(reply);
        return given;
    }
    ob_answer* found = calloc(1, sizeof *found);
    if (!found) {
        release(reply);
        leave(lib);
        *out = out_of_memory(step);
        return RX_REFUSED;
    }
    found->status  = RX_OK;
    found->n_parts = reply->n_parts;
    found->code    = CODES[0];
    found->text    = reply->text;
    found->len     = reply->len;
    memcpy(found->part_lens, reply->part_lens, sizeof found->part_lens);
    found->lib     = lib;
    found->release = release;
    found->reply   = *reply;
    *out           = found;
    return RX_OK;
}

int32_t ob_answer_view(const ob_answer* answer, ob_view* view)
{
    if (!answer || !view || view->struct_size != sizeof *view)
        return RX_BADARG;
    view->n_parts = answer->n_parts;
    view->code    = answer->code;
    view->text    = answer->text;
    view->len     = answer->len;
    memcpy(view->part_lens, answer->part_lens, sizeof view->part_lens);
    view->status   = answer->status;
    view->reserved = 0;
    return RX_OK;
}

void ob_answer_free(ob_answer* answer)
{
    if (!answer || answer->is_static)
        return;
    if (answer->release)
        answer->release(&answer->reply);
    leave(answer->lib);
    free(answer);
}

/* A failure of a step of the loader's own (load, declare, canonical): status, step, code, message.
 */
typedef struct {
    int32_t status;
    const char* step;
    const char* code;
    char message[4096];
} failure;

/* Records a failure and returns its status. */
static int32_t fail(failure* f, int32_t status, const char* step, const char* message)
{
    f->status = status;
    f->step   = step;
    f->code   = "";
    snprintf(f->message, sizeof f->message, "%s", message ? message : "unknown");
    return status;
}

/* Records the refusal the library keeps for its own context, under step; a status of OK with a
   message becomes a refusal. */
static int32_t forward(
    failure* f, const ob_table* table, rx_ctx* inner, int status, const char* step)
{
    fail(f, status == RX_OK ? RX_REFUSED : status, step, table->last_error(inner));
    const char* code = known_code(table->last_code(inner));
    f->code          = f->status == RX_REFUSED && code ? code : "";
    return f->status;
}

/* Declares each dialect of the text (a manifest line, then its first-party key line) in the
   library's context. */
static int32_t declare_dialects(failure* f, const ob_table* table, rx_ctx* inner, const char* text)
{
    while (*text) {
        const char* manifest_end = strchr(text, '\n');
        if (!manifest_end)
            return fail(f, RX_BADARG, "declare", "a dialect manifest line has no key line");
        const char* key     = manifest_end + 1;
        const char* key_end = strchr(key, '\n');
        if (!key_end)
            key_end = key + strlen(key);
        char* key_copy = strndup(key, (size_t)(key_end - key));
        if (!key_copy)
            return fail(f, RX_REFUSED, "declare", "out of memory");
        int status = table->declare(inner, text, (size_t)(manifest_end - text), key_copy);
        free(key_copy);
        if (status != RX_OK)
            return forward(f, table, inner, status, "declare");
        text = *key_end ? key_end + 1 : key_end;
    }
    return RX_OK;
}

/* A root line of the dump as the position check reads it: `root|#<position>`. */
#define ROOT_LINE "\nroot|#"

/* The first root line at or after `from` in the dump of `dump_len` bytes at `dump` (which is
   length-delimited, not terminated), or NULL. */
static const char* find_root_line(const char* from, const char* dump, size_t dump_len)
{
    const size_t len = sizeof ROOT_LINE - 1;
    const char* end  = dump + dump_len;
    for (; (size_t)(end - from) >= len; from++) {
        if (memcmp(from, ROOT_LINE, len) == 0)
            return from;
    }
    return NULL;
}

/* The decimal number after a root line's `#`, read within the dump; 0 with `*position` set, or
   -1 when no digit comes before the end of the dump. */
static int root_position(const char* line, const char* dump, size_t dump_len, size_t* position)
{
    const char* at  = line + sizeof ROOT_LINE - 1;
    const char* end = dump + dump_len;
    if (at >= end || *at < '0' || *at > '9')
        return -1;
    size_t value = 0;
    for (; at < end && *at >= '0' && *at <= '9'; at++)
        value = value * 10 + (size_t)(*at - '0');
    *position = value;
    return 0;
}

/* Loads the dump into the library's fresh context. The request names nodes by their position in
   the dump, so every root must come back with the position its `root|#<position>` line states:
   a context that numbered the nodes otherwise would make the request's handles name other nodes.
   When kept is not NULL the roots' handles in the library's context are handed to the caller in it
   (to be freed) on success, in the order of the dump's root lines. */
static int32_t load_unit(failure* f, const ob_table* table, rx_ctx* inner, const char* dump,
    size_t dump_len, const char* dialects, rx_node** kept)
{
    int32_t status = declare_dialects(f, table, inner, dialects);
    if (status != RX_OK)
        return status;
    size_t roots = 0, got = 0;
    for (const char* at = dump; (at = find_root_line(at, dump, dump_len)) != NULL; at++)
        roots++;
    rx_node* handles = malloc((roots ? roots : 1) * sizeof *handles);
    if (!handles)
        return fail(f, RX_REFUSED, "load", "out of memory");
    int loaded     = table->load(inner, dump, dump_len, handles, roots, &got);
    status         = loaded == RX_OK ? RX_OK : forward(f, table, inner, loaded, "load");
    const char* at = dump;
    for (size_t i = 0; status == RX_OK && i < got; i++) {
        size_t position = 0;
        at              = find_root_line(at, dump, dump_len);
        if (at == NULL || root_position(at, dump, dump_len, &position) < 0
            || (size_t)handles[i] != position) {
            status = fail(
                f, RX_REFUSED, "load", "a node's handle differs from its position in the dump");
        } else {
            at += sizeof ROOT_LINE - 1;
        }
    }
    if (status == RX_OK && kept != NULL)
        *kept = handles;
    else
        free(handles);
    return status;
}

/* The answer of a failure of the loader's own steps. */
static int32_t answer_failure(ob_backend* lib, const failure* f, ob_answer** out)
{
    return refuse(lib, out, f->status, f->code, f->step, "%s", f->message);
}

/* Refuses a NULL text argument of step, holding lib's count. */
#define MISSING(lib, out, step, arg)                                                               \
    if (!(arg))                                                                                    \
    return refuse(lib, out, RX_BADARG, "", step, "%s is missing", #arg)

/* As MISSING, for a pointer whose length or count is not 0. */
#define MISSING_SIZED(lib, out, step, arg, size)                                                   \
    if (!(arg) && (size) > 0)                                                                      \
    return refuse(lib, out, RX_BADARG, "", step, "%s is missing", #arg)

/* The entries without a library are answered by components/manifest (Rust), linked into the binding
   with this file, in a table member's form and protocol; omf_name answers the name a backend
   folder's manifest states. */
int32_t omf_name(const char* folder, ob_reply* reply);
int32_t omf_shown(const char* name, ob_reply* reply);
int32_t omf_target_id(const char* name, ob_reply* reply);
int32_t omf_roster(const char* folders, ob_reply* reply);
int32_t omf_serving(const char* roster, const char* target, ob_reply* reply);
void omf_release(ob_reply* reply);

/* The record entries without a library are answered by components/record (Rust), carried by the
   manifest's static library, in the same form and protocol. */
int32_t orc_plan(const char* roster, const char* targets, ob_reply* reply);
int32_t orc_build_key(const char* inputs, ob_reply* reply);
int32_t orc_published(const char* folder, const char* ask, ob_reply* reply);
int32_t orc_store(const char* op, const char* root, ob_reply* reply);
void orc_release(ob_reply* reply);

int32_t ob_open(const char* folder, ob_backend** lib, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    if (!lib)
        return refuse(NULL, out, RX_BADARG, "", "open", "no place for the handle");
    *lib = NULL;
    if (!folder)
        return refuse(NULL, out, RX_BADARG, "", "open", "no folder given");
    ob_reply reply = fresh_reply();
    int32_t status = omf_name(folder, &reply);
    if (status != RX_OK)
        return answer_reply(NULL, omf_release, "open", status, &reply, 1, out);
    char path[4096];
    snprintf(path, sizeof path, "%s/libaerie_%s.%s", folder, reply.text, LIBRARY_SUFFIX);
    char name[64], shown[64];
    snprintf(name, sizeof name, "%s", reply.text);
    omf_release(&reply);
    reply  = fresh_reply();
    status = omf_shown(name, &reply);
    if (status != RX_OK)
        return answer_reply(NULL, omf_release, "open", status, &reply, 1, out);
    snprintf(shown, sizeof shown, "%s", reply.text);
    omf_release(&reply);
    FILE* present = fopen(path, "rb");
    if (!present)
        return refuse(NULL, out, RX_REFUSED, "", "open", "%s holds no libaerie_%s.%s", folder, name,
            LIBRARY_SUFFIX);
    fclose(present);
    void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle)
        return refuse(NULL, out, RX_REFUSED, "", "open", "%s", dlerror());
    const ob_table* (*entry)(void) = (const ob_table* (*)(void))dlsym(handle, "aerie_v1");
    const ob_table* table          = entry ? entry() : NULL;
    if (!table) {
        dlclose(handle);
        return refuse(NULL, out, RX_REFUSED, "", "open", "%s has no symbol aerie_v1", path);
    }
    if (table->abi != OB_ABI) {
        unsigned abi = table->abi;
        dlclose(handle);
        return refuse(NULL, out, RX_REFUSED, "door_number", "open",
            "the library speaks backend door %u, this binding speaks %d", abi, OB_ABI);
    }
    /* the manifest's name is the one a backend goes by; a library that states another is refused,
       so ob_name answers both */
    if (!table->name || strcmp(table->name, name) != 0) {
        char stated[64];
        snprintf(stated, sizeof stated, "%s", table->name ? table->name : "");
        dlclose(handle);
        return refuse(NULL, out, RX_REFUSED, "", "open", "%s states the name %s, its manifest %s",
            path, stated, name);
    }
    ob_backend* made = calloc(1, sizeof *made);
    if (!made) {
        dlclose(handle);
        *out = out_of_memory("open");
        return RX_REFUSED;
    }
    made->handle = handle;
    made->table  = table;
    atomic_init(&made->word, 0);
    snprintf(made->name, sizeof made->name, "%s", name);
    snprintf(made->shown, sizeof made->shown, "%s", shown);
    snprintf(made->identity, sizeof made->identity, "%s", table->identity ? table->identity : "");
    *lib = made;
    *out = &EMPTY;
    return RX_OK;
}

int32_t ob_close(ob_backend* lib, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    if (!lib)
        return refuse(NULL, out, RX_BADARG, "", "close", "no backend given");
    uint64_t expected = 0;
    if (!atomic_compare_exchange_strong(&lib->word, &expected, CLOSED)) {
        if (expected & CLOSED)
            return refuse(NULL, out, RX_BADARG, "", "close", "the %s backend is closed", lib->name);
        return refuse(NULL, out, RX_BADARG, "", "close",
            "the %s backend has %llu calls or answers alive", lib->name,
            (unsigned long long)expected);
    }
    dlclose(lib->handle);
    lib->handle = NULL;
    *out        = &EMPTY;
    return RX_OK;
}

const char* ob_name(const ob_backend* lib)
{
    return lib ? lib->name : NULL;
}

const char* ob_shown(const ob_backend* lib)
{
    return lib ? lib->shown : NULL;
}

const char* ob_identity(const ob_backend* lib)
{
    return lib ? lib->identity : NULL;
}

void* ob_runtime_symbol(ob_backend* lib, const char* name)
{
    if (!lib || !name || strncmp(name, "eg_", 3) != 0)
        return NULL;
    if (atomic_load(&lib->word) & CLOSED)
        return NULL;
    return dlsym(lib->handle, name);
}

int32_t ob_render(ob_backend* lib, const char* dump, size_t dump_len, const char* dialects,
    const char* declared, const char* force, const char* exempt, const rx_node* sinks,
    size_t n_sinks, const char* contract, size_t contract_len, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "render", out);
    if (entered != RX_OK)
        return entered;
    MISSING_SIZED(lib, out, "render", dump, dump_len);
    MISSING(lib, out, "render", dialects);
    MISSING(lib, out, "render", declared);
    MISSING(lib, out, "render", exempt);
    MISSING_SIZED(lib, out, "render", sinks, n_sinks);
    MISSING_SIZED(lib, out, "render", contract, contract_len);
    const ob_table* table = lib->table;
    rx_ctx* inner         = table->ctx_new();
    if (!inner)
        return refuse(lib, out, RX_REFUSED, "", "load", "the library cannot create a context");
    failure f;
    rx_walk walk   = 0;
    int32_t status = load_unit(&f, table, inner, dump, dump_len, dialects, NULL);
    if (status == RX_OK) {
        int walked = table->canonical(inner, sinks, n_sinks, declared, force, exempt, &walk);
        status     = walked == RX_OK ? RX_OK : forward(&f, table, inner, walked, "canonical");
    }
    if (status != RX_OK) {
        table->ctx_free(inner);
        return answer_failure(lib, &f, out);
    }
    ob_reply reply = fresh_reply();
    status         = table->render(inner, walk, contract, contract_len, &reply);
    table->ctx_free(inner);
    return answer_reply(lib, table->release, "render", status, &reply, 4, out);
}

int32_t ob_facts(
    ob_backend* lib, const char* target, const char* compiler, const char* stated, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "facts", out);
    if (entered != RX_OK)
        return entered;
    MISSING(lib, out, "facts", target);
    MISSING(lib, out, "facts", compiler);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->facts(target, compiler, stated, &reply);
    return answer_reply(lib, lib->table->release, "facts", status, &reply, 1, out);
}

int32_t ob_lower(ob_backend* lib, const char* dump, size_t dump_len, const char* dialects,
    const char* request, size_t request_len, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "lower", out);
    if (entered != RX_OK)
        return entered;
    MISSING_SIZED(lib, out, "lower", dump, dump_len);
    MISSING(lib, out, "lower", dialects);
    MISSING_SIZED(lib, out, "lower", request, request_len);
    const ob_table* table = lib->table;
    rx_ctx* inner         = table->ctx_new();
    if (!inner)
        return refuse(lib, out, RX_REFUSED, "", "load", "the library cannot create a context");
    failure f;
    if (load_unit(&f, table, inner, dump, dump_len, dialects, NULL) != RX_OK) {
        table->ctx_free(inner);
        return answer_failure(lib, &f, out);
    }
    ob_reply reply = fresh_reply();
    int32_t status = table->lower(inner, request, request_len, &reply);
    table->ctx_free(inner);
    return answer_reply(lib, table->release, "lower", status, &reply, 1, out);
}

int32_t ob_card(ob_backend* lib, const char* name, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "card", out);
    if (entered != RX_OK)
        return entered;
    MISSING(lib, out, "card", name);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->card(name, &reply);
    return answer_reply(lib, lib->table->release, "card", status, &reply, 1, out);
}

int32_t ob_writer(ob_backend* lib, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "writer", out);
    if (entered != RX_OK)
        return entered;
    if (!lib->table->writer)
        return refuse(
            lib, out, RX_REFUSED, "", "writer", "the %s backend states no writer entry", lib->name);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->writer(&reply);
    return answer_reply(lib, lib->table->release, "writer", status, &reply, 1, out);
}

int32_t ob_machine(ob_backend* lib, const char* ask, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "machine", out);
    if (entered != RX_OK)
        return entered;
    MISSING(lib, out, "machine", ask);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->machine(ask, &reply);
    return answer_reply(lib, lib->table->release, "machine", status, &reply, 1, out);
}

int32_t ob_build(
    ob_backend* lib, const char* unit, size_t unit_len, const char* root, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "build", out);
    if (entered != RX_OK)
        return entered;
    MISSING_SIZED(lib, out, "build", unit, unit_len);
    MISSING(lib, out, "build", root);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->build(unit, unit_len, root, &reply);
    return answer_reply(lib, lib->table->release, "build", status, &reply, 1, out);
}

int32_t ob_link(ob_backend* lib, const char* parts, size_t parts_len, const char* answer,
    size_t answer_len, const char* name, const char* root, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "link", out);
    if (entered != RX_OK)
        return entered;
    MISSING_SIZED(lib, out, "link", parts, parts_len);
    MISSING_SIZED(lib, out, "link", answer, answer_len);
    MISSING(lib, out, "link", name);
    MISSING(lib, out, "link", root);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->link(parts, parts_len, answer, answer_len, name, root, &reply);
    return answer_reply(lib, lib->table->release, "link", status, &reply, 1, out);
}

int32_t ob_state(ob_backend* lib, const char* root, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "state", out);
    if (entered != RX_OK)
        return entered;
    MISSING(lib, out, "state", root);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->state(root, &reply);
    return answer_reply(lib, lib->table->release, "state", status, &reply, 1, out);
}

int32_t ob_merge(ob_backend* lib, const char* answers, size_t answers_len, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "merge", out);
    if (entered != RX_OK)
        return entered;
    MISSING_SIZED(lib, out, "merge", answers, answers_len);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->merge(answers, answers_len, &reply);
    return answer_reply(lib, lib->table->release, "merge", status, &reply, 1, out);
}

int32_t ob_raise(ob_backend* lib, const char* request, size_t request_len, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "raise", out);
    if (entered != RX_OK)
        return entered;
    MISSING_SIZED(lib, out, "raise", request, request_len);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->raise(request, request_len, &reply);
    return answer_reply(lib, lib->table->release, "raise", status, &reply, 1, out);
}

/* The dump of the roots, which are nodes of ctx, in a buffer the caller frees. */
static int32_t dump_roots(
    failure* f, rx_ctx* ctx, const rx_node* roots, size_t n_roots, char** dump, size_t* dump_len)
{
    size_t cap = (size_t)1 << 16;
    *dump      = NULL;
    for (;;) {
        char* grown = realloc(*dump, cap);
        if (!grown) {
            free(*dump);
            *dump = NULL;
            return fail(f, RX_REFUSED, "author", "out of memory");
        }
        *dump      = grown;
        int status = rx_dump(ctx, roots, n_roots, *dump, cap, dump_len);
        if (status == RX_OK)
            return RX_OK;
        if (status != RX_TRUNC) {
            free(*dump);
            *dump = NULL;
            return fail(f, status, "author", rx_last_error(ctx));
        }
        cap = *dump_len + 1;
    }
}

int32_t ob_author(rx_ctx* ctx, ob_backend* lib, const rx_node* roots, size_t n_roots,
    const char* name, const char* companions, size_t companions_len, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "author", out);
    if (entered != RX_OK)
        return entered;
    if (!ctx)
        return refuse(lib, out, RX_BADARG, "", "author", "no context given");
    MISSING_SIZED(lib, out, "author", roots, n_roots);
    MISSING(lib, out, "author", name);
    MISSING_SIZED(lib, out, "author", companions, companions_len);
    const ob_table* table = lib->table;
    rx_ctx* inner         = table->ctx_new();
    if (!inner)
        return refuse(lib, out, RX_REFUSED, "", "load", "the library cannot create a context");
    failure f;
    char* dump      = NULL;
    size_t dump_len = 0;
    rx_node* inside = NULL;
    int32_t status  = dump_roots(&f, ctx, roots, n_roots, &dump, &dump_len);
    if (status == RX_OK)
        status = load_unit(&f, table, inner, dump, dump_len, "", &inside);
    free(dump);
    if (status != RX_OK) {
        table->ctx_free(inner);
        return answer_failure(lib, &f, out);
    }
    ob_reply reply = fresh_reply();
    status = table->author(inner, inside, n_roots, name, companions, companions_len, &reply);
    free(inside);
    table->ctx_free(inner);
    return answer_reply(lib, table->release, "author", status, &reply, 1, out);
}

int32_t ob_target_id(const char* name, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    MISSING(NULL, out, "target_id", name);
    ob_reply reply = fresh_reply();
    int32_t status = omf_target_id(name, &reply);
    return answer_reply(NULL, omf_release, "target_id", status, &reply, 1, out);
}

int32_t ob_roster(const char* folders, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    MISSING(NULL, out, "roster", folders);
    ob_reply reply = fresh_reply();
    int32_t status = omf_roster(folders, &reply);
    return answer_reply(NULL, omf_release, "roster", status, &reply, 1, out);
}

int32_t ob_serving(const char* roster, const char* target, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    MISSING(NULL, out, "serving", roster);
    MISSING(NULL, out, "serving", target);
    ob_reply reply = fresh_reply();
    int32_t status = omf_serving(roster, target, &reply);
    return answer_reply(NULL, omf_release, "serving", status, &reply, 1, out);
}

int32_t ob_publish(
    ob_backend* lib, const char* inputs, size_t inputs_len, const char* root, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    int32_t entered = enter(lib, "publish", out);
    if (entered != RX_OK)
        return entered;
    MISSING_SIZED(lib, out, "publish", inputs, inputs_len);
    MISSING(lib, out, "publish", root);
    ob_reply reply = fresh_reply();
    int32_t status = lib->table->publish(inputs, inputs_len, root, &reply);
    return answer_reply(lib, lib->table->release, "publish", status, &reply, 1, out);
}

int32_t ob_plan(const char* roster, const char* targets, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    MISSING(NULL, out, "plan", roster);
    MISSING(NULL, out, "plan", targets);
    ob_reply reply = fresh_reply();
    int32_t status = orc_plan(roster, targets, &reply);
    return answer_reply(NULL, orc_release, "plan", status, &reply, 1, out);
}

int32_t ob_build_key(const char* inputs, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    MISSING(NULL, out, "build_key", inputs);
    ob_reply reply = fresh_reply();
    int32_t status = orc_build_key(inputs, &reply);
    return answer_reply(NULL, orc_release, "build_key", status, &reply, 1, out);
}

int32_t ob_published(const char* folder, const char* ask, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    MISSING(NULL, out, "published", folder);
    MISSING(NULL, out, "published", ask);
    ob_reply reply = fresh_reply();
    int32_t status = orc_published(folder, ask, &reply);
    return answer_reply(NULL, orc_release, "published", status, &reply, 1, out);
}

int32_t ob_store(const char* op, const char* root, ob_answer** out)
{
    if (!out)
        return RX_BADARG;
    MISSING(NULL, out, "store", op);
    MISSING(NULL, out, "store", root);
    ob_reply reply = fresh_reply();
    int32_t status = orc_store(op, root, &reply);
    return answer_reply(NULL, orc_release, "store", status, &reply, 1, out);
}
