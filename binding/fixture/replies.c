/* A backend library whose `card` member writes the reply its argument names, so that each check the
 * loader makes of a library's reply can be driven through ob_card: every reply that breaks one rule
 * of the door, a reply of another size, a very long answer and the counts of what the loader did
 * with them. Its other members are not called by the checks. */
#include "aerie.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The bytes of the long answer: longer than any buffer a caller could have sized. */
enum { LONG_ANSWER = 1 << 21 };

static atomic_int released;
static atomic_int long_answers;
static char counted[16];
static const char both_bytes[2] = { 'x', 'y' }; /* no NUL after the first byte */

/* The loader calls this once per reply the library wrote. */
static void release(ob_reply* reply)
{
    atomic_fetch_add(&released, 1);
    free(reply->keep);
}

/* Writes a reply of n_parts whose text is `text` of `len` bytes and returns the status. */
static int32_t write_reply(ob_reply* reply, int32_t status, const char* text, size_t len,
    uint32_t n_parts, const char* code)
{
    reply->text         = text;
    reply->len          = len;
    reply->part_lens[0] = len;
    reply->n_parts      = n_parts;
    reply->code         = code;
    return status;
}

static int32_t counted_reply(ob_reply* reply, int count)
{
    snprintf(counted, sizeof counted, "%d", count);
    return write_reply(reply, RX_OK, counted, strlen(counted), 1, NULL);
}

static int32_t card(const char* name, ob_reply* reply)
{
    if (reply->struct_size != sizeof *reply || strcmp(name, "size") == 0)
        return RX_BADARG;
    if (strcmp(name, "status_outside") == 0)
        return write_reply(reply, 9, "x", 1, 1, NULL);
    if (strcmp(name, "no_text") == 0)
        return write_reply(reply, RX_OK, NULL, 0, 1, NULL);
    if (strcmp(name, "parts_count") == 0)
        return write_reply(reply, RX_OK, "x", 1, 2, NULL);
    if (strcmp(name, "lengths") == 0) {
        reply->part_lens[0] = 2;
        reply->text         = "x";
        reply->len          = 1;
        reply->n_parts      = 1;
        return RX_OK;
    }
    if (strcmp(name, "no_nul") == 0)
        return write_reply(reply, RX_OK, both_bytes, 1, 1, NULL);
    if (strcmp(name, "unknown_code") == 0)
        return write_reply(reply, RX_REFUSED, "x", 1, 1, "no_such_code");
    if (strcmp(name, "code_on_ok") == 0)
        return write_reply(reply, RX_OK, "x", 1, 1, "io");
    if (strcmp(name, "code_on_badarg") == 0)
        return write_reply(reply, RX_BADARG, "x", 1, 1, "io");
    if (strcmp(name, "declined") == 0)
        return write_reply(reply, RX_REFUSED, "solve it before the steps", 25, 1, "");
    if (strcmp(name, "tool_failed") == 0)
        return write_reply(reply, RX_REFUSED, "the compiler failed", 19, 1, "tool_failed");
    if (strcmp(name, "faulted") == 0)
        return write_reply(reply, RX_PANIC, "an expectation of the walk did not hold", 39, 1, NULL);
    if (strcmp(name, "long") == 0) {
        atomic_fetch_add(&long_answers, 1);
        char* text = malloc(LONG_ANSWER + 1);
        if (!text)
            return write_reply(reply, RX_REFUSED, "out of memory", 13, 1, "out_of_memory");
        memset(text, 'a', LONG_ANSWER);
        text[LONG_ANSWER] = 0;
        reply->keep       = text;
        return write_reply(reply, RX_OK, text, LONG_ANSWER, 1, NULL);
    }
    if (strcmp(name, "long_answers") == 0)
        return counted_reply(reply, atomic_load(&long_answers));
    if (strcmp(name, "released") == 0)
        return counted_reply(reply, atomic_load(&released));
    return write_reply(reply, RX_REFUSED, "no such reply", 13, 1, "bad_request");
}

static const ob_table replies = {
    .abi      = OB_ABI,
    .name     = "replies",
    .identity = "0000000000000000000000000000000000000000000000000000000000000000",
    .release  = release,
    .card     = card,
};

const ob_table* aerie_v1(void)
{
    return &replies;
}
