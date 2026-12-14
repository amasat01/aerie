/* The door checks every backend library must pass on any machine, driven through the loader the way hawk reaches a backend. Usage:
   conformance <library> <manifest folder> <runtime: 1 when the manifest states one> <device: 1 when its target is a device>
   Prints one line per check: `PASS <check>`, `FAIL <check>: <why>` or `NOT RUN <check>: <why>`; ci/conformance.sh counts them. A
   check that needs the backend's own machine (a device, a toolchain) is NOT RUN where the machine lacks it, never a pass. */
#include "aerie.h"
#include "eagle/door/eg_door.h"
#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void pass(const char* check) { printf("PASS %s\n", check); }

static void fail(const char* check, const char* why)
{
    printf("FAIL %s: %s\n", check, why);
    failures++;
}

static void not_run(const char* check, const char* why) { printf("NOT RUN %s: %s\n", check, why); }

/* Passes when `ok`, else fails with the context's last error. */
static void verdict(rx_ctx* ctx, int ok, const char* check)
{
    if (ok)
        pass(check);
    else
        fail(check, rx_last_error(ctx));
}

/* The library refused by name: a refusal status whose text holds every word of `names` (separated by '|'). */
static void check_refused(rx_ctx* ctx, int status, const char* names, const char* check)
{
    char words[256];
    snprintf(words, sizeof words, "%s", names);
    const char* error = rx_last_error(ctx);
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

/* The wrong-door-number (abi 1) and wrong-contract (this one plus one) fixtures the loader must refuse before it reads a table. */
static void check_loader_refusals(rx_ctx* ctx, const char* abi_fixture, const char* contract_fixture)
{
    char words[128];
    ob_backend* lib = NULL;
    snprintf(words, sizeof words, "open|abi number 1|expected %d", OB_ABI);
    check_refused(ctx, ob_open(ctx, abi_fixture, &lib), words, "a library of another door number is refused by name");
    snprintf(words, sizeof words, "open|contract version %d|expected %d", OB_CONTRACT + 1, OB_CONTRACT);
    check_refused(ctx, ob_open(ctx, contract_fixture, &lib), words, "a library of another contract version is refused by name");
}

/* The target ids of the four requests every backend is asked: its own is served, the others refused naming the one it serves. */
static const char* const TARGETS[] = { "host", "cuda", "embeddedc", "bogus" };

static void check_targets(rx_ctx* ctx, ob_backend* lib, const char* name, const char* own)
{
    char buf[1 << 16], ask[128], expect[128], check[256];
    size_t len;
    snprintf(expect, sizeof expect, "%s|serves the target %s", name, own);
    for (size_t i = 0; i < sizeof TARGETS / sizeof *TARGETS; i++) {
        if (strcmp(TARGETS[i], own) == 0)
            continue;
        snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", TARGETS[i]);
        snprintf(check, sizeof check, "facts of the target %s is refused naming the library and its target", TARGETS[i]);
        check_refused(ctx, ob_facts(ctx, lib, NULL, TARGETS[i], "c++ || v || d", NULL, buf, sizeof buf, &len), expect, check);
        snprintf(check, sizeof check, "machine of the target %s is refused naming the library and its target", TARGETS[i]);
        check_refused(ctx, ob_machine(ctx, lib, ask, buf, sizeof buf, &len), expect, check);
    }
}

/* The documents the library ships: an unknown name is refused listing them, and each listed one answers JSON. */
static void check_cards(rx_ctx* ctx, ob_backend* lib)
{
    char buf[1 << 16], listed[512], check[256];
    size_t len;
    int status = ob_card(ctx, lib, NULL, "no_such_document.json", buf, sizeof buf, &len);
    check_refused(ctx, status, "the unknown document no_such_document.json|the documents are", "an unknown data document is refused listing the documents");
    const char* from = strstr(rx_last_error(ctx), "the documents are ");
    if (!from)
        return;
    snprintf(listed, sizeof listed, "%s", from + strlen("the documents are "));
    for (char* document = strtok(listed, ", "); document; document = strtok(NULL, ", ")) {
        snprintf(check, sizeof check, "the document %s answers JSON text", document);
        verdict(ctx, ob_card(ctx, lib, NULL, document, buf, sizeof buf, &len) == RX_OK && len > 0 && buf[0] == '{', check);
    }
}

/* The machine the library's tools run on: always stated (what needs a tool the machine lacks is not run: check_build). */
static void check_machine(rx_ctx* ctx, ob_backend* lib, const char* own)
{
    char buf[1 << 16], ask[128];
    size_t len;
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", own);
    if (ob_machine(ctx, lib, ask, buf, sizeof buf, &len) != RX_OK || !strstr(buf, "\"tools_absent\":")) {
        fail("the machine of its own target is stated with a tools_absent member", rx_last_error(ctx));
        return;
    }
    pass("the machine of its own target is stated with a tools_absent member");
}

/* A library whose manifest states a runtime door says what it is through eg_library_info. */
static void check_runtime(rx_ctx* ctx, ob_backend* lib, const char* name, int device)
{
    typedef eg_status (*library_info)(struct eg_library_info*);
    library_info info_of = (library_info)ob_runtime_symbol(lib, "eg_library_info");
    struct eg_library_info info;
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    if (!info_of || info_of(&info) != EG_OK) {
        fail("the runtime door answers eg_library_info", "the library exports no answer");
        return;
    }
    verdict(ctx, info.abi_major == EG_DOOR_VERSION_MAJOR && info.abi_minor == EG_DOOR_VERSION_MINOR, "the runtime door speaks this tree's version");
    verdict(ctx, strcmp(info.name, name) == 0, "the runtime door names the library as its manifest does");
    verdict(ctx, info.device_type == (device ? 2 : 1), "the runtime door states the DLPack device type of the library's target");
}

/* A caller built for another door major (the next one, or the unset 0) is refused BAD_REQUEST by the library itself, and the
   context it leaves holds the reason: the text names the field and the door this library speaks. */
static void check_runtime_door_version(ob_backend* lib)
{
    typedef eg_status (*ctx_new)(const struct eg_ctx_settings*, eg_ctx**);
    typedef eg_status (*ctx_error)(eg_ctx*, char*, size_t, size_t*);
    typedef eg_status (*ctx_free)(eg_ctx*);
    ctx_new make = (ctx_new)ob_runtime_symbol(lib, "eg_ctx_new");
    ctx_error error_of = (ctx_error)ob_runtime_symbol(lib, "eg_error");
    ctx_free release = (ctx_free)ob_runtime_symbol(lib, "eg_ctx_free");
    const char* check = "the runtime door refuses a caller of another door major by name";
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
        settings.abi_major = majors[i];
        eg_ctx* made = NULL;
        size_t len = 0;
        memset(text, 0, sizeof text);
        eg_status status = make(&settings, &made);
        int named = made && error_of(made, text, sizeof text, &len) == EG_OK && strstr(text, "abi_major") && strstr(text, "eagle-door/");
        if (made)
            release(made);
        if (status != EG_BAD_REQUEST || !named) {
            snprintf(why, sizeof why, "abi_major %u: status %d, text \"%s\"", (unsigned)majors[i], (int)status, text);
            fail(check, why);
            return;
        }
    }
    pass(check);
}

/* Threads that refuse at the same time on one library handle. Each has a context of its own and asks for a refusal that names it (a
   target or a state op no library serves, so the text carries the thread's number), then makes a call that succeeds. The refusal's text
   and code must be the thread's own: a refusal is the call's, not the library's, and the library keeps nothing between calls. */
enum { REFUSING_THREADS = 8, ROUNDS = 40 };

struct refusing {
    ob_backend* lib;
    const char* own;
    int number;
    int wrong; /* rounds whose refusal text or code was not this thread's */
};

static void* refuse_in_rounds(void* arg)
{
    struct refusing* self = arg;
    rx_ctx* ctx = rx_ctx_new();
    char buf[1 << 16], ask[128], marker[32];
    size_t len;
    snprintf(marker, sizeof marker, "mark%d_", self->number);
    for (int round = 0; round < ROUNDS; round++) {
        int status;
        if (self->number % 2 == 0) {
            snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", marker);
            status = ob_machine(ctx, self->lib, ask, buf, sizeof buf, &len);
        } else {
            status = ob_state(ctx, self->lib, marker, ".", buf, sizeof buf, &len);
        }
        if (status != RX_REFUSED || !strstr(rx_last_error(ctx), marker) || strcmp(rx_last_code(ctx), "bad_request") != 0)
            self->wrong++;
        snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", self->own);
        if (ob_machine(ctx, self->lib, ask, buf, sizeof buf, &len) != RX_OK)
            self->wrong++;
    }
    rx_ctx_free(ctx);
    return NULL;
}

static void check_concurrent_refusals(ob_backend* lib, const char* own)
{
    pthread_t threads[REFUSING_THREADS];
    struct refusing work[REFUSING_THREADS];
    int wrong = 0;
    for (int i = 0; i < REFUSING_THREADS; i++) {
        work[i] = (struct refusing) { lib, own, i, 0 };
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
        snprintf(why, sizeof why, "%d refusals carried another thread's text or code, or a call that must succeed refused", wrong);
        fail("threads refusing on one library handle each read their own text and code", why);
    } else
        pass("threads refusing on one library handle each read their own text and code");
}

/* Threads that render different units on one library handle. The unit is one assignment (a + b to
   y) and only its name differs from thread to thread; the contract is the typed host unit the
   writers take, with the slots listed, since a C unit has one argument per slot. Every library that
   serves a device-free target (host, embedded C) runs it. A thread asks with a buffer too small
   first, so the RX_TRUNC answer and its lengths are exercised, then with one of the size asked, and
   keeps the bytes of its own call: the entry part must be its own unit name and the text must name
   it. */
static const char RENDER_DUMP[] = "raptor.ir.dump/1\nn|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'a'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))\nn|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'b'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))\nn|Op|f64|()|None|(#0, #1)|(('kind', 'add'), ('literal', None))\nn|Assign|f64|()|None|(#2,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))\nroot|#0\nroot|#1\nroot|#2\nroot|#3\n";
static const char RENDER_CONTRACT[]
    = "{\"v\":1,\"name\":\"%s\",\"target\":\"Host\",\"scalar\":\"Float64\",\"kind\":{\"guard\":"
      "\"Default\",\"lanes\":false,\"sink\":\"Plain\"},\"form\":\"Plain\",\"sinks\":[3],\"walk\":{"
      "\"access\":\"SampleLocal\",\"slots\":[{\"role\":\"PlaneIn\",\"name\":\"a\",\"dtype\":"
      "\"F64\",\"shape\":[],\"index\":0,\"zeroed\":false},{\"role\":\"PlaneIn\",\"name\":\"b\","
      "\"dtype\":\"F64\",\"shape\":[],\"index\":1,\"zeroed\":false},{\"role\":\"Mutable\",\"name\":"
      "\"y\",\"dtype\":\"F64\",\"shape\":[],\"index\":2,\"zeroed\":false}]},\"rows\":1,\"build\":{"
      "\"form\":{\"lazy_leaf_width\":32,\"rolled_fold_min\":16,\"lean_width\":4,\"uniform_run\":32}"
      ",\"fold_form\":\"Auto\",\"lanes\":{\"run_max\":32,\"block_run\":1024,\"tile\":[64,1024]},"
      "\"linalg_max_dim\":32,\"cells_row\":32,\"blend\":true,\"warps\":1},\"machine\":{\"isa\":"
      "\"Arm64\",\"exact_libm\":true,\"routed_pow\":false,\"select_weight\":{}},\"exports\":"
      "\"Derived\",\"literal_table\":false,\"planed_scratch\":[]}";

struct rendering {
    ob_backend* lib;
    int number;
    int wrong; /* rounds whose bytes were not this thread's */
};

static void* render_in_rounds(void* arg)
{
    struct rendering* self = arg;
    rx_ctx* ctx = rx_ctx_new();
    char name[32], contract[2048], small[16];
    const int64_t sinks[] = { 3 };
    snprintf(name, sizeof name, "unit%dx", self->number);
    snprintf(contract, sizeof contract, RENDER_CONTRACT, name);
    for (int round = 0; round < ROUNDS; round++) {
        size_t lens[4] = { 0, 0, 0, 0 };
        int status = ob_render(ctx, self->lib, RENDER_DUMP, sizeof RENDER_DUMP - 1, "", "[]", NULL, "[]", sinks, 1, contract, strlen(contract), small, sizeof small, lens);
        size_t total = lens[0] + lens[1] + lens[2] + lens[3];
        char* bytes = status == RX_TRUNC ? calloc(total + 1, 1) : NULL;
        if (!bytes) {
            self->wrong++;
            continue;
        }
        status = ob_render(ctx, self->lib, RENDER_DUMP, sizeof RENDER_DUMP - 1, "", "[]", NULL, "[]", sinks, 1, contract, strlen(contract), bytes, total, lens);
        const char* entry = bytes + lens[0] + lens[1];
        if (status != RX_OK || lens[2] != strlen(name) || strncmp(entry, name, lens[2]) != 0 || !strstr(bytes, name))
            self->wrong++;
        free(bytes);
    }
    rx_ctx_free(ctx);
    return NULL;
}

static void check_concurrent_renders(ob_backend* lib, const char* own)
{
    const char* check = "threads rendering different units on one library handle each read their own bytes";
    pthread_t threads[REFUSING_THREADS];
    struct rendering work[REFUSING_THREADS];
    int wrong = 0;
    if (strcmp(own, "host") != 0 && strcmp(own, "embeddedc") != 0) {
        not_run(check, "the unit is a host unit and the library serves a device target");
        return;
    }
    for (int i = 0; i < REFUSING_THREADS; i++) {
        work[i] = (struct rendering) { lib, i, 0 };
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
        snprintf(why, sizeof why, "%d rounds read bytes that were not their own, or a render refused", wrong);
        fail(check, why);
    } else
        pass(check);
}

/* Appends the JSON string form of the text to out (quotes included) and returns the new end, or NULL when it does not fit. */
static char* json_string(char* out, const char* end, const char* text, size_t len)
{
    if (out + 2 > end)
        return NULL;
    *out++ = '"';
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        char piece[8];
        int n = c == '"' || c == '\\' ? snprintf(piece, sizeof piece, "\\%c", c) : c < 0x20 ? snprintf(piece, sizeof piece, "\\u%04x", c) : snprintf(piece, sizeof piece, "%c", c);
        if (out + n + 2 > end)
            return NULL;
        memcpy(out, piece, (size_t)n);
        out += n;
    }
    *out++ = '"';
    return out;
}

/* A machine that has the library's tools builds a unit through them: the unit is rendered by the library (the same one the threads render),
   its text is built, an artifact is answered, and a second call for the same unit and machine is a hit that runs no tool. A machine
   without the tools, and a library that serves a device target (whose unit needs a device), are NOT RUN rows with the reason. */
static void check_build(rx_ctx* ctx, ob_backend* lib, const char* own, const char* units)
{
    const char* check = "a unit rendered by the library is built through its tools and the same unit is then a hit";
    char machine[1 << 16], contract[2048];
    size_t len, lens[4] = { 0, 0, 0, 0 };
    char ask[128];
    snprintf(ask, sizeof ask, "{\"target\":\"%s\"}", own);
    if (ob_machine(ctx, lib, ask, machine, sizeof machine, &len) != RX_OK) {
        fail(check, rx_last_error(ctx));
        return;
    }
    if (!strstr(machine, "\"tools_absent\":null")) {
        not_run(check, "the machine lacks the library's tools (the machine's own tools_absent says which)");
        return;
    }
    if (strcmp(own, "host") != 0 && strcmp(own, "embeddedc") != 0) {
        not_run(check, "the library serves a device target: its unit is built by the device rows");
        return;
    }
    const int64_t sinks[] = { 3 };
    snprintf(contract, sizeof contract, RENDER_CONTRACT, "conformance_unit");
    static char rendered[1 << 20], unit[1 << 21], answer[1 << 16];
    if (ob_render(ctx, lib, RENDER_DUMP, sizeof RENDER_DUMP - 1, "", "[]", NULL, "[]", sinks, 1, contract, strlen(contract), rendered, sizeof rendered, lens) != RX_OK) {
        fail(check, rx_last_error(ctx));
        return;
    }
    char* end = unit + sizeof unit;
    char* at = unit + snprintf(unit, sizeof unit, "{\"name\":\"conformance_unit\",\"text\":");
    at = json_string(at, end, rendered, lens[0]);
    if (!at || at + len + 16 > end) {
        fail(check, "the rendered unit does not fit the build request");
        return;
    }
    at += snprintf(at, (size_t)(end - at), ",\"machine\":%s}", machine);
    if (ob_build(ctx, lib, unit, (size_t)(at - unit), units, answer, sizeof answer, &len) != RX_OK) {
        fail(check, rx_last_error(ctx));
        return;
    }
    if (!strstr(answer, "\"artifact\":\"") || !strstr(answer, "\"hit\":false")) {
        fail(check, "the first build answered no artifact, or a hit");
        return;
    }
    if (ob_build(ctx, lib, unit, (size_t)(at - unit), units, answer, sizeof answer, &len) != RX_OK || !strstr(answer, "\"hit\":true")) {
        fail(check, "the second build of the same unit was not a hit");
        return;
    }
    pass(check);
}

/* A dump of another IR version is refused by name at the library's door, by the two entries that load a dump (lowering and rendering),
   before they read anything else of the request: the text names the version asked, so a caller sees what to regenerate. */
static void check_dump_version_refusals(ob_backend* lib)
{
    static const char NEXT_VERSION[] = "raptor.ir.dump/2\nroot|#0\n";
    rx_ctx* ctx = rx_ctx_new();
    char buf[1 << 16];
    size_t len, lens[4];
    check_refused(ctx, ob_lower(ctx, lib, NEXT_VERSION, sizeof NEXT_VERSION - 1, "", "{}", 2, buf, sizeof buf, &len), "unknown version|raptor.ir.dump/2",
        "lowering a dump of another IR version is refused naming the version");
    check_refused(ctx, ob_render(ctx, lib, NEXT_VERSION, sizeof NEXT_VERSION - 1, "", "[]", NULL, "[]", NULL, 0, "{}", 2, buf, sizeof buf, lens),
        "unknown version|raptor.ir.dump/2", "rendering a dump of another IR version is refused naming the version");
    rx_ctx_free(ctx);
}

int main(int argc, char** argv)
{
    if (argc != 8) {
        fprintf(stderr, "usage: conformance <library> <manifest folder> <runtime 0|1> <device 0|1> <abi-1 fixture> <contract-0 fixture> <folder for built units>\n");
        return 2;
    }
    rx_ctx* ctx = rx_ctx_new();
    ob_backend* lib = NULL;
    char name[64], id[65], again[65], buf[1 << 16], folders[1024], target[64], own[64];
    size_t len;
    check_loader_refusals(ctx, argv[5], argv[6]);
    if (ob_open(ctx, argv[1], &lib) != RX_OK) {
        fail("the library opens through the loader", rx_last_error(ctx));
        return 1;
    }
    pass("the library opens through the loader");
    ob_name(ctx, lib, name, sizeof name, &len);
    snprintf(folders, sizeof folders, "[\"%s\"]", argv[2]);
    int rostered = ob_roster(ctx, folders, buf, sizeof buf, &len) == RX_OK && strstr(buf, "\"refused\":{}") && strstr(buf, "\"aeries\":[{");
    verdict(ctx, rostered, "the manifest folder is accepted by the roster");
    snprintf(target, sizeof target, "\"name\":\"%s\"", name);
    verdict(ctx, strstr(buf, target) != NULL, "the roster names the library as the table does");
    int named = ob_identity(ctx, lib, id) == RX_OK && ob_identity(ctx, lib, again) == RX_OK;
    int hex = named && strlen(id) == 64 && strspn(id, "0123456789abcdef") == 64;
    verdict(ctx, hex && strcmp(id, again) == 0, "the identity is 64 hex digits and is answered the same twice");
    if (hex)
        printf("IDENTITY %s\n", id);
    /* The library's own target id: the one request of its first manifest row, in its canonical spelling. */
    const char* request = strstr(buf, "\"request\":\"");
    int own_ok = 0;
    if (request) {
        char row[64];
        snprintf(row, sizeof row, "%.*s", (int)strcspn(request + 11, "\""), request + 11);
        own_ok = ob_target_id(ctx, row, own, sizeof own, &len) == RX_OK;
    }
    if (!own_ok) {
        fail("the manifest's request has a canonical target id", rx_last_error(ctx));
        return 1;
    }
    check_targets(ctx, lib, name, own);
    check_cards(ctx, lib);
    check_machine(ctx, lib, own);
    check_dump_version_refusals(lib);
    check_concurrent_refusals(lib, own);
    check_concurrent_renders(lib, own);
    check_build(ctx, lib, own, argv[7]);
    if (argv[3][0] == '1') {
        check_runtime(ctx, lib, name, argv[4][0] == '1');
        check_runtime_door_version(lib);
    }
    ob_close(ctx, lib);
    rx_ctx_free(ctx);
    return failures ? 1 : 0;
}
