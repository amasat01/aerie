/* The door checks every backend library must pass on any machine, driven through the loader the way hawk reaches a backend. Usage:
   conformance <library> <manifest folder> <runtime: 1 when the manifest states one> <device: 1 when its target is a device>
   Prints one line per check: `PASS <check>`, `FAIL <check>: <why>` or `NOT RUN <check>: <why>`; ci/conformance.sh counts them. A
   check that needs the backend's own machine (a device, a toolchain) is NOT RUN where the machine lacks it, never a pass. */
#include "aerie.h"
#include "eagle/door/eg_door.h"
#include <ctype.h>
#include <stdio.h>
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

/* The machine the library's tools run on: always stated; a tool the machine lacks is its reason, and what needs the tool is not run. */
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
    if (strstr(buf, "\"tools_absent\":null"))
        pass("the machine has the tools of the library");
    else
        not_run("units built through the library's tools", "the machine lacks them (the machine's own tools_absent says which)");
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

int main(int argc, char** argv)
{
    if (argc != 7) {
        fprintf(stderr, "usage: conformance <library> <manifest folder> <runtime 0|1> <device 0|1> <abi-1 fixture> <contract-0 fixture>\n");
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
    verdict(ctx, hex && strcmp(id, again) == 0, "the identity is 64 hex digits and the same on a second ask");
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
    if (argv[3][0] == '1') {
        check_runtime(ctx, lib, name, argv[4][0] == '1');
        check_runtime_door_version(lib);
    }
    ob_close(ctx, lib);
    rx_ctx_free(ctx);
    return failures ? 1 : 0;
}
