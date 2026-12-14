/* Shared declarations of the extension: types and tables, no function bodies. */
#ifndef AERIE_MODULE_H
#define AERIE_MODULE_H
#define PY_SSIZE_T_CLEAN
/* The one place that decides the build form. A regular interpreter gets the stable ABI of Python
 * 3.12, the floor, nothing newer. A free-threaded interpreter has no stable ABI (its object header
 * differs), so there the same sources are built against its full API; pyconfig.h, which Python.h
 * itself reads first, is what says which interpreter this is. */
#include <pyconfig.h>
#ifndef Py_GIL_DISABLED
#define Py_LIMITED_API 0x030C0000
#endif
/* Python.h comes first among the includes that follow: it states the system feature level, which
 * the first standard header fixes. The empty line keeps the formatter from sorting it below the
 * others. */
#include <Python.h>

#include "aerie.h"
#include "raptor_ir.h"

typedef struct {
    PyObject_HEAD rx_ctx* c;
} Ctx;
typedef struct {
    PyObject_HEAD Ctx* ctx;
    rx_node h;
} Node;

extern PyTypeObject* aerie_node_type;
/* Makes the exception classes of the three kinds of refusal and adds them to the module (defined in
 * the generated code). */
int aerie_add_errors(PyObject* module);
/* Adds the door's types and constants (door.c); after aerie_add_errors. */
int aerie_add_door(PyObject* module);
/* The backend handles (door.c): the object backend_open answers for an opened library. new takes
 * the record ob_open made (NULL with the error raised when out of memory); lib gives the record of
 * an open backend and take also frees what was made from it and marks it closed, for backend_close;
 * both refuse, by name, an object that is no backend and a closed one. */
PyObject* aerie_backend_new(ob_backend* lib);
int aerie_backend_lib(PyObject* o, ob_backend** lib);
int aerie_backend_take(PyObject* o, ob_backend** lib);
/* The library of an open backend for a call made with the interpreter lock released: the call is
 * counted until aerie_backend_leave, and aerie_backend_take refuses the backend meanwhile. Refuses
 * as aerie_backend_lib does. */
int aerie_backend_enter(PyObject* o, ob_backend** lib);
void aerie_backend_leave(PyObject* o);
extern PyMethodDef aerie_ctx_methods[];
extern PyMethodDef aerie_node_methods[];
extern PyGetSetDef aerie_node_getset[];
#endif
