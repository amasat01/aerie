/* A backend library whose entry table carries the door number 1: ob_open must refuse it with the
 * code door_number. The table is the whole of the current layout with only its number set, so a
 * loader that failed to refuse it would read null members, never past the end of a short table. */
#include "aerie.h"

static const ob_table old_table = { .abi = 1 };

const ob_table* aerie_v1(void)
{
    return &old_table;
}
