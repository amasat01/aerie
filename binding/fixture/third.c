/* A backend library other than the shipped ones, for the rows that find a third backend by path: it
 * states its own name, `third`, and answers `machine` itself, with a machine that builds nothing, or
 * with its own refusal when the ask's options name `refuse`. Its other members are not called. */
#include "aerie.h"
#include <string.h>

static const char MACHINE[] =
    "{\"key\": \"third\", \"stated\": {\"backend\": \"third\"}, \"tools_absent\": \"this backend builds nothing\"}";
static const char REFUSAL[] = "third: the asked options name no machine this backend builds on";

/* The texts are static: nothing to release. */
static void release(ob_reply* reply)
{
    (void)reply;
}

/* Writes the one-part reply `text` with `status` and `code`. */
static int32_t write_reply(ob_reply* reply, int32_t status, const char* text, const char* code)
{
    reply->text         = text;
    reply->len          = strlen(text);
    reply->part_lens[0] = reply->len;
    reply->n_parts      = 1;
    reply->code         = code;
    return status;
}

static int32_t machine(const char* ask, ob_reply* reply)
{
    if (reply->struct_size != sizeof *reply)
        return RX_BADARG;
    if (strstr(ask, "\"refuse\""))
        return write_reply(reply, RX_REFUSED, REFUSAL, "bad_request");
    return write_reply(reply, RX_OK, MACHINE, NULL);
}

static const ob_table third = {
    .abi      = OB_ABI,
    .name     = "third",
    .identity = "0000000000000000000000000000000000000000000000000000000000000003",
    .release  = release,
    .machine  = machine,
};

const ob_table* aerie_v1(void)
{
    return &third;
}
