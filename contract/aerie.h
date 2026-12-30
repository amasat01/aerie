/* The door between a front end and a backend library: how a caller asks a library and builds with
   it. A backend library sits in a folder whose manifest names it, is opened by that folder and is
   reached only through its one exported symbol, aerie_v1, which hands out the entry table below.
   The functions of this header belong to the loader and carry the prefix ob_ (not the IR door's
   rx_). Nothing of an IR context crosses: a unit crosses as a node dump, value text and JSON text,
   which the door carries unread. The layouts below are those of LP64 targets (arm64, x86_64).

   ANSWERS. Every entry that can fail returns its status and, when out is not NULL, sets *out to an
   answer, on success and on refusal alike, and never to NULL. The caller views it with
   ob_answer_view and frees it once with ob_answer_free. An answer that says nothing is a static
   answer of the loader and allocates nothing: EMPTY (RX_OK, code "", text "") for an ob_open and
   an ob_close that succeed, and per step the out-of-memory answer (RX_REFUSED, code
   "out_of_memory", text "<step>: out of memory"). No entry takes a caller's buffer, so no answer
   is cut short; one call computes its answer once.

   STATUS, CODE AND TEXT. A call has one record of its outcome: its answer.
   - RX_OK: code "", the text is the answer.
   - RX_BADARG: code "". The call breaks the door's own form: a refused NULL, a text that is not
     UTF-8, a struct of another size, a closed handle, a close while calls or answers live, or a
     request the lowering cannot read.
   - RX_REFUSED: a well-formed call that a step declines; the code is "" (a construct the
     library does not write) or one of bad_request, tool_absent, over_budget, timed_out,
     out_of_memory, tool_failed, io (the kind of a tool, record or manifest refusal), or
     door_number (ob_open only: the library speaks another door number).
   - RX_PANIC: code "". A panic in the library ("<step>: panic in <step>"), or a library reply
     that breaks the reply protocol below.
   Every refusal's text is "<step>: <message>", except the one a step gives to decline a construct
   (RX_REFUSED with the code ""): there the text is the step's sentence alone, which names what the
   caller changes. The step is the loader's open, close, load, declare or canonical, else the
   entry's name without ob_; the loader writes "<step>: " for every other refusal, its own and the
   library's, because there the step locates the defect, and the step that refused writes the
   message. A code is never in the text; a code is a static text of the loader, valid for the
   process.

   NULL AND CLOSED. The loader checks the arguments of every entry before any library code runs.
   An entry given out NULL returns RX_BADARG, writes nothing and calls nothing. lib NULL is refused
   "<step>: no backend given" and a closed lib "<step>: the <name> backend is closed". A NULL text
   is refused "<step>: <argument> is missing", except force and stated (NULL: none) and a pointer
   whose length or count is 0. All of these refusals are RX_BADARG.

   HANDLES AND THREADS.
   - ob_backend: made by a successful ob_open; ob_close closes it, and its struct is kept for the
     process, so a closed handle is refused by name and never read as freed memory. Any number of
     threads call entries on one handle at once.
   - ob_answer: made by every entry that can fail, freed once by ob_answer_free. Its bytes are
     valid until then. An answer made through a library counts against that library's close.
     Viewed from any thread at once; freed by one, after which nobody views it.
   - ob_reply: made by the loader for one call; the library's table member writes it, and the
     library's release frees what it holds, once per reply the library wrote.
   - rx_ctx, taken by ob_author only: the caller's IR context, read for the call only; the caller
     holds it alone for the call.
   An address that ob_runtime_symbol(lib, ...) returned, every handle of the runtime door made
   through one, and every deleter of an export such a door made, is used only before ob_close(lib)
   is called. The caller holds this; the loader counts no address.
   Undefined, because the loader cannot check them: a handle that no ob_open made; an answer freed
   twice or viewed after its free; a text without its NUL; a length past its buffer; an rx_ctx that
   another thread holds.

   RECORDS. The door carries the records below as JSON text and never reads them. A backend written
   in Rust states them through the trait Backend of components/lowering/src/backend.rs, and the C
   entry table of this header is generated from that trait by components/lowering/src/door.rs.
   - manifest: the file aerie.json of the backend's folder (keys name, version and targets, a row
     of targets stating request, about, entry, format and optionally class and retired), read by
     components/manifest/src/manifest.rs.
   - facts record: the machine facts of a target, answered by ob_facts and read from the data
     documents of the backend's facts folder (components/lowering/src/facts.rs).
   - lowering request and lowering answer record: what ob_lower reads and answers, and what
     ob_merge merges (components/lowering/src/lower/request.rs and lower/mod.rs).
   - machine record: the tools the library runs and the machine they run on, answered by
     ob_machine (Machine, components/toolkit/src/discover.rs).
   - build record: what ob_build answers for one unit, kept with the unit in the store (Built,
     components/toolkit/src/store.rs).
   - link record: what ob_link answers for a set (components/toolkit/src/link.rs).
   - writer record: what ob_writer answers (components/lowering/src/writer_core.rs).
   - contract JSON: the unit's contract, which a caller takes from the facts answer and hands on to
     ob_render unread. */
#ifndef AERIE_H
#define AERIE_H
#include "raptor_ir.h"
#ifdef __cplusplus
extern "C" {
#endif

/** The number of this door, the one source of it: a library reads it from this file when it is
   built. Any change of the entry table's members or signatures, of a struct that crosses the door,
   or of a key, member or meaning of a text that crosses it moves this number. ob_open refuses a
   library of another number with code door_number: "open: the library speaks backend door N, this
   binding speaks M". */
#define OB_ABI 20

/** One opened backend library: opaque, made by ob_open and closed by ob_close. The loader keeps
   its struct for the process, so a closed handle is refused by name, never read as freed memory. */
typedef struct ob_backend ob_backend;

/** An answer of one call: opaque, made and owned by the loader. */
typedef struct ob_answer ob_answer;

/** What a caller reads of an answer. struct_size: the caller sets sizeof(ob_view). n_parts: 4 for
   an RX_OK answer of ob_render, else 1. code: "" or one of the codes above. text: NUL-terminated,
   the parts back to back. len: the bytes of text before the NUL, the sum of part_lens; unused
   parts are 0. status: RX_OK, RX_REFUSED, RX_BADARG or RX_PANIC. reserved: 0. The pointers are
   valid until the answer is freed. */
typedef struct {
    /** The caller's sizeof(ob_view); a view of another size is refused. */
    uint32_t struct_size;
    /** Number of parts in text: 4 for an RX_OK answer of ob_render, else 1. */
    uint32_t n_parts;
    /** The refusal's code, "" when it has none; static text, valid for the process. */
    const char* code;
    /** The answer's NUL-terminated text, the parts back to back; owned by the answer. */
    const char* text;
    /** Bytes of text before the NUL, the sum of part_lens. */
    size_t len;
    /** Byte length of each part of text; unused parts are 0. */
    size_t part_lens[4];
    /** RX_OK, RX_REFUSED, RX_BADARG or RX_PANIC. */
    int32_t status;
    /** Written as 0. */
    uint32_t reserved;
} ob_view;

/** Writes every member of view from answer and returns RX_OK. It writes nothing and returns
   RX_BADARG for a NULL answer, a NULL view, or a view whose struct_size is not sizeof(ob_view).
   Any thread may call it on an answer not yet freed. */
int32_t ob_answer_view(const ob_answer* answer, ob_view* view);

/** Frees answer and hands its reply back to the library that made it. NULL and the static answers
   are accepted and ignored. Called once per answer, by one thread. */
void ob_answer_free(ob_answer* answer);

/** The library's side of one answer: the first six members of ob_view, in its order, then keep, the
   library's record of text, which release frees. The reply protocol of every table member that
   writes a reply:
   1. The loader sets struct_size to sizeof(ob_reply), code, text and keep to NULL and the rest to
      0; the member returns the status (the reply has none).
   2. A library whose ob_reply has another size writes nothing and returns RX_BADARG; the loader,
      seeing text still NULL, answers RX_BADARG "<step>: ob_reply: size N, the library's differs".
   3. Else the library writes text (the answer, or the refusal's message without the step,
      NUL-terminated), len, part_lens, n_parts (4 only for an RX_OK of render, else 1), code (with
      RX_REFUSED only; else NULL or "") and keep.
   4. The loader checks a status of the four, text not NULL, n_parts as in 3, lengths that add up
      to len, text[len] 0 and a known code; a failure answers RX_PANIC "<step>: the library's reply
      breaks the door: <check>".
   5. On RX_OK the answer's text is the library's bytes in place, and ob_answer_free hands the
      reply to release on the freeing thread; on any other status the loader copies the message
      into its own answer and calls release before the entry returns, on the calling thread.
   6. release and every table member are callable from any thread at once. */
typedef struct {
    /** sizeof(ob_reply), set by the loader; a library of another size writes nothing. */
    uint32_t struct_size;
    /** Number of parts in text: 4 only for an RX_OK of render, else 1. */
    uint32_t n_parts;
    /** The code of an RX_REFUSED reply; NULL or "" otherwise. Static text. */
    const char* code;
    /** The answer or the refusal's message without the step, NUL-terminated; owned by the library
     * until release. */
    const char* text;
    /** Bytes of text before the NUL, the sum of part_lens. */
    size_t len;
    /** Byte length of each part of text; unused parts are 0. */
    size_t part_lens[4];
    /** The library's own record of text, which release frees; the loader never reads it. */
    void* keep;
} ob_reply;

/** The entry table of a library, as aerie_v1 returns it. abi is the first member and is read before
   any other, so a table of any shape is refused safely; reserved is 0. name and identity are static
   texts: the library's name and its identity, 64 hex digits. release frees what a reply holds.
   ctx_new, ctx_free, last_error, last_code, load, canonical and declare are the IR door's rx_
   forms: the loader makes a library context only for render, lower and author, which take a dump;
   it loads the dump (load), declares its dialects (declare) and takes the unit's walk (canonical)
   in it, reads a refusal of those with last_error and last_code, and frees the context after the
   call. Every other member writes a reply as ob_reply states and runs with no context. */
typedef struct {
    /** The door number the library speaks, read before any other member. */
    uint32_t abi;
    /** Zero. */
    uint32_t reserved;
    /** The library's name, a static text. */
    const char* name;
    /** The library's identity, 64 hex digits, a static text. */
    const char* identity;
    /** Frees what a reply holds, once per reply the library wrote; callable from any thread. */
    void (*release)(ob_reply*);
    /** The IR door's context constructor (rx_ctx_new form); the loader makes a context only for
     * render, lower and author. */
    rx_ctx* (*ctx_new)(void);
    /** Frees a context the loader made, after the call. */
    void (*ctx_free)(rx_ctx*);
    /** The message of the last refusal in the context, as the IR door reads it. */
    const char* (*last_error)(const rx_ctx*);
    /** The code of the last refusal in the context, as the IR door reads it. */
    const char* (*last_code)(const rx_ctx*);
    /** Loads a node dump into the context, as the IR door's load does. */
    int (*load)(rx_ctx*, const char*, size_t, rx_node*, size_t, size_t*);
    /** Takes the unit's canonical walk in the context, as rx_canonical does. */
    int (*canonical)(
        rx_ctx*, const rx_node*, size_t, const char*, const char*, const char*, rx_walk*);
    /** Declares a dialect in the context, as the IR door's declare does. */
    int (*declare)(rx_ctx*, const char*, size_t, const char*);
    /** Renders one unit; the entry behind ob_render. Arguments, in order: ctx (holds the
     * unit), walk (its canonical walk), contract and contract_len (the contract JSON), reply. */
    int32_t (*render)(rx_ctx*, rx_walk, const char*, size_t, ob_reply*);
    /** Answers the facts record; the entry behind ob_facts. Arguments, in order: target,
     * compiler (the compiler identity), stated (NULL: the machine running), reply. Runs with no
     * context. */
    int32_t (*facts)(const char*, const char*, const char*, ob_reply*);
    /** Lowers one kernel; the entry behind ob_lower. Arguments, in order: ctx (holds the dump),
     * request and request_len (the lowering request JSON), reply. */
    int32_t (*lower)(rx_ctx*, const char*, size_t, ob_reply*);
    /** Answers a data document of the backend's facts folder; the entry behind ob_card.
     * Arguments, in order: name (the document's file name), reply. Runs with no context. */
    int32_t (*card)(const char*, ob_reply*);
    /** Answers the machine the library's tools run on; the entry behind ob_machine.
     * Arguments, in order: ask, reply. Runs with no context. */
    int32_t (*machine)(const char*, ob_reply*);
    /** Builds one unit through the library's tool and store; the entry behind ob_build.
     * Arguments, in order: unit and unit_len (the unit request), root (the store folder), reply.
     * Runs with no context. */
    int32_t (*build)(const char*, size_t, const char*, ob_reply*);
    /** Links the library of a set; the entry behind ob_link. Arguments, in order: parts and
     * parts_len (the builds' answers), answer and answer_len (the merged answer), name (the
     * library's file name), root, reply. Runs with no context. */
    int32_t (*link)(const char*, size_t, const char*, size_t, const char*, const char*, ob_reply*);
    /** Answers the store counters under a root; the entry behind ob_state.
     * Arguments, in order: root, reply. Runs with no context. */
    int32_t (*state)(const char*, ob_reply*);
    /** Merges the answers of one kernel; the entry behind ob_merge. Arguments, in order: answers
     * and answers_len (a JSON list), reply. Runs with no context. */
    int32_t (*merge)(const char*, size_t, ob_reply*);
    /** Raises C++ kernel bodies into the IR; the entry behind ob_raise. Arguments, in order:
     * request and request_len (JSON), reply. Runs with no context. */
    int32_t (*raise)(const char*, size_t, ob_reply*);
    /** Writes the C++ text of one kernel; the entry behind ob_author, which runs in a context
     * the loader makes from the caller's roots. Arguments, in order: ctx, roots and n_roots (node
     * positions), name (the kernel), companions and companions_len (JSON), reply. */
    int32_t (*author)(rx_ctx*, const rx_node*, size_t, const char*, const char*, size_t, ob_reply*);
    /** Publishes a build under a root; the entry behind ob_publish. Arguments, in order: inputs
     * and inputs_len (the build's JSON), root, reply. Runs with no context. */
    int32_t (*publish)(const char*, size_t, const char*, ob_reply*);
    /** Answers the library's writer record; the entry behind ob_writer. Runs with no context. */
    int32_t (*writer)(ob_reply*);
} ob_table;

/** The one exported symbol of a library; the loader finds it by name. */
const ob_table* aerie_v1(void);

/* The library side. Every entry below takes an open library and answers through *out. */

/** Opens the backend in folder: reads the folder's manifest, opens the library file it names,
   <folder>/libaerie_<name>.dylib (.so on Linux), and reads its entry table. On success *lib is the
   handle and the answer is EMPTY; on refusal *lib is NULL. A folder without that file is refused
   naming both ("open: <folder> holds no libaerie_<name>.dylib"), and so are a refused manifest, a
   missing aerie_v1, a library that states another name than its manifest ("open: <file> states
   the name <stated>, its manifest <name>") and, with code door_number, a library of another door
   number. lib NULL is
   refused "open: no place for the handle" and folder NULL "open: no folder given". */
int32_t ob_open(const char* folder, ob_backend** lib, ob_answer** out);

/** Closes lib and unmaps its library. The handle holds one atomic word: a closed flag and the count
   of calls in flight and answers alive. Every entry adds one to the count before it reads anything
   else of the handle and refuses a closed one; the one passes to the call's answer and
   ob_answer_free takes it back. ob_close sets the flag only from a count of 0, so no call starts
   once close has begun and close never begins under a call or an answer: while any live, it is
   refused "close: the <name> backend has <k> calls or answers alive" and lib stays open. On RX_OK
   the answer is EMPTY. */
int32_t ob_close(ob_backend* lib, ob_answer** out);

/** The backend's name (for example "cpu"): its manifest's, which its library states too (ob_open
   refuses one that states another). The loader's copy: valid for the process, also after
   ob_close. NULL for lib NULL. */
const char* ob_name(const ob_backend* lib);

/** The library's identity, 64 hex digits, the loader's copy: valid for the process, also after
   ob_close. NULL for lib NULL. */
const char* ob_identity(const ob_backend* lib);

/** The word a user reads for the backend: its name with each underscore written as a dash
   ("embedded_c" is shown "embedded-c"). The name stays what files and symbols are named by. Valid
   as long as the handle; NULL for a NULL lib. */
const char* ob_shown(const ob_backend* lib);

/** The runtime side. A library that carries a runtime exports that runtime's door functions beside
   aerie_v1 (they are named eg_*). This returns the address of one of them, or NULL when the
   library does not export it, when lib is NULL or closed, and for a name that is NULL or outside
   the prefix eg_. The address is used only before ob_close(lib) is called. */
void* ob_runtime_symbol(ob_backend* lib, const char* name);

/** Renders one unit in a fresh context of the library. dump holds every node of the unit (as
   rx_dump of all of them, in handle order), so a node reference of the unit is its position in the
   dump and the same number in the library's context. dialects holds one line per declaration: a
   manifest JSON line, then its first-party key text line. declared, force (NULL: none) and exempt
   are the walk's inputs as rx_canonical takes them, sinks are node positions of the dump, contract
   the unit's contract JSON. The answer has four parts, back to back in its text: the text of the
   unit, the body inside it, the entry name and the meta (target, mode, vectorised, box) as JSON. */
int32_t ob_render(ob_backend* lib, const char* dump, size_t dump_len, const char* dialects,
    const char* declared, const char* force, const char* exempt, const rx_node* sinks,
    size_t n_sinks, const char* contract, size_t contract_len, ob_answer** out);

/** The machine facts of a target for a compiler identity, as the backend's facts record; stated
   (NULL: the machine running) is the machine the build is for when it is not the one running. The
   caller passes the answer back in a render's contract without reading it. */
int32_t ob_facts(
    ob_backend* lib, const char* target, const char* compiler, const char* stated, ob_answer** out);

/** Lowers one kernel: the dump (as ob_render takes it) is loaded into a fresh context of the
   library, which answers the request (JSON; its sinks are node positions of the dump) with the
   lowering's answer record. */
int32_t ob_lower(ob_backend* lib, const char* dump, size_t dump_len, const char* dialects,
    const char* request, size_t request_len, ob_answer** out);

/** The text of a data document the library holds, by name; a name it does not hold is refused by
   name. */
int32_t ob_card(ob_backend* lib, const char* name, ob_answer** out);

/** The library's writer record: exactly the `writer` member of its facts answer, compiled
   constants, asked of no machine. One part, a JSON object the caller hands on unread (a request's
   `writers`). A library built before this entry speaks door 15 and is refused at ob_open by its
   door number. */
int32_t ob_writer(ob_backend* lib, ob_answer** out);

/** The machine the library's tools run on, for the build a caller makes: ask in, the backend's
   machine record out. A caller hands the answer, as given, to ob_lower and to ob_build. */
int32_t ob_machine(ob_backend* lib, const char* ask, ob_answer** out);

/** Builds one unit through the library's tool and the store under root (a folder, created when
   missing): the unit request in, the toolkit's build record out. A second call for the same unit
   on the same machine runs no tool. */
int32_t ob_build(
    ob_backend* lib, const char* unit, size_t unit_len, const char* root, ob_answer** out);

/** Links the library of a set: parts is a JSON list of the answers of ob_build, as given; answer is
   the merged answer of the kernel (ob_merge), from which the library makes the text of the set;
   name is the library's file name. The answer is the toolkit's link record. */
int32_t ob_link(ob_backend* lib, const char* parts, size_t parts_len, const char* answer,
    size_t answer_len, const char* name, const char* root, ob_answer** out);

/** The store counters of this process under root, as the toolkit states them. */
int32_t ob_state(ob_backend* lib, const char* root, ob_answer** out);

/** Merges the answers the libraries of one build gave for one kernel (a JSON list) into one answer
   of the lowering's answer record. */
int32_t ob_merge(ob_backend* lib, const char* answers, size_t answers_len, ob_answer** out);

/** Raises C++ kernel bodies into the IR. request is JSON of the author's build only: {"entry": <the
   translation unit that includes the kernels>, "kernels": [<qualified names>], "roots": [<folders
   whose files are the project's>], "include": [<folders>], "define": ["NAME" or "NAME=VALUE"],
   "std": <language standard, "c++20" when left out>, "response_files": [<compiler response files
   that state any of these>], "out": <the folder the raise works in, created when missing>}. The
   library supplies the rest from itself: its C++ compiler, the trace headers and the recording
   archive (written under out). A request that names a compiler ("cxx", "compiler" or --cxx in a
   response file), the trace headers, the IR folder or a link argument is refused by name, and so
   is a library whose facts state no C++ compiler. The answer is {"kernels": [{"name", "ir": <the
   canonical dump text of the kernel's IR>, "planes": <its plane report>}, ...], "project": [<the
   files under the roots and the include folders that the translation unit read, absolute and
   sorted>]}, the kernels in the order they were asked for (the library's own headers and the
   compiler's are not in "project": it is what a build watches to know the raised kernels are
   current). The library's headers come before the request's include folders, so a folder of the
   request that holds a copy of them is not searched for them. A kernel the raise refuses (an
   unbounded loop on a traced value, a name that is not defined) refuses the call, naming the step
   and the source line. */
int32_t ob_raise(ob_backend* lib, const char* request, size_t request_len, ob_answer** out);

/** The C++ text of one kernel as an author would write it: roots are the kernel's statements (nodes
   of ctx, in the order the kernel lists them) and name the function the text defines. companions
   is the correction planes the kernel declares, a JSON array of [correction plane, plane it
   corrects] pairs ("[]" for none); a compensated accumulate whose plane has no pair is refused by
   name. The nodes are loaded into a context of the library, which answers the includes and one
   function; raising that text gives back the same IR. A construct with no author spelling refuses
   the call, naming the kernel and the construct. ctx NULL is refused "author: no context given";
   ctx is read for the call only, by the thread that holds it. */
int32_t ob_author(rx_ctx* ctx, ob_backend* lib, const rx_node* roots, size_t n_roots,
    const char* name, const char* companions, size_t companions_len, ob_answer** out);

/** Publishes a build under root: inputs is the JSON text of one build ("where" says what root is,
   "store" for the cache a front end names or "folder" for a work folder a user names; the key, the
   library's file stem, the merged answer, the answer of each build call and the link's answer; the
   files are read from the paths those answers name). The build lands whole or not at all in its
   place <root>/builds/<key>/, and the answer is the build record that place holds, as ob_published
   answers it, with "place": that folder. A place that already holds the whole build is answered
   as it is and nothing of it is written. Builds of other keys never meet in a place, so a work
   folder holds many builds; a work folder also gets names/<sha256 of a unit name>, one entry per
   unit of the build, {"unit", "key"}, written to a sibling and renamed over the entry, and the
   later build of a unit name takes it (a repeat answered from the folder takes it too; the older
   build is kept). A store root is marked, a work folder never is. A malformed inputs text is
   refused by name (bad_request); a folder or file that cannot be written or read, a place that
   holds an entry a build does not write, a name entry this library did not write, and a root that
   is the place of a build ("<root> is the place of the build <key>; build into the work folder, not
   into a build's place") by io. */
int32_t ob_publish(
    ob_backend* lib, const char* inputs, size_t inputs_len, const char* root, ob_answer** out);

/* The checking side. These entries need no library: they state what a valid manifest and target
   id are, so that a caller passes paths and names and gets back checked facts. */

/** The canonical spelling of a target name, the one spelling a user reads and types: lowercase,
   each run of whitespace, dashes and underscores written as one dash ("Cu_Da" is "cu-da",
   "Embedded_C" is "embedded-c"); the result must be a letter followed by letters, digits and
   dashes, else the name is refused. The dash is part of the id: "embeddedc" is another name. */
int32_t ob_target_id(const char* name, ob_answer** out);

/** The roster of the backend folders of a search. folders is a JSON list of paths; each holds a
   manifest aerie.json. The answer is {"aeries": [{"folder", "name", "version", "shown", "targets":
   [<rows, request in its canonical spelling>]}, ...] ("name" is the machine form that stems the
   library's file and entry point, "shown" the same with each underscore written as a dash, the
   form a user reads), "refused": {<folder>: <sentence>}, "searched": [<the
   folders given>], "host": <the name of the backend that enters host memory> | null,
   "host_backend": <its "shown"> | null}: a folder whose manifest is refused is listed in "refused"
   and the others are kept; a folder whose backend has the name of an earlier one is skipped. Two
   backends serving one canonical target id are refused by name, and so are two backends that enter
   host memory: "two libraries enter host memory: <a> and <b>; remove one from the search path". */
int32_t ob_roster(const char* folders, ob_answer** out);

/** The backend that serves a target, over a roster as ob_roster answered it: {"id": <canonical id>,
   "aerie": <its name, the machine form that stems files>, "backend": <the same as a user reads
   it>}, with "ordinal": 0 when the row is entered on a device. target is any spelling of the id; a
   name that is no target id, and an id nobody serves, are refused (the second names the served ids,
   the folders searched and every refused folder with its reason). target
   "<id>:<ordinal>" names the place of a device row and answers its ordinal; a place whose id is no
   device row served, or whose ordinal is not decimal digits, is refused naming the place and the
   device targets served. */
int32_t ob_serving(const char* roster, const char* target, ob_answer** out);

/** The plan of a build over a roster as ob_roster answered it: targets is a JSON list of target
   ids. The answer is the steps of the build, its linker and its loader, each backend stated twice:
   by its machine name ("aerie", "linker", "loads": what files and symbols are named by) and by the
   word a user reads ("backend", "linker_backend", "loads_backend"); a target the
   roster does not serve, and a plan that has two leading steps, are refused by name (bad_request).
   The answer also states "stored": false for an ask made only of rows made as source text (those
   rows are its steps, with no companions, following none, linked by their backend, loaded by none)
   and true for every other ask, which keeps its source rows in "alone". */
int32_t ob_plan(const char* roster, const char* targets, ob_answer** out);

/** The key under which a build is stored: inputs is the JSON text of the build's steps (identity
   and machine key of each), requests and dumps; the answer is {"key": <64 hex>}. */
int32_t ob_build_key(const char* inputs, ob_answer** out);

/** The build record ask names in folder, read back after every file is checked against its digest.
   ask is the JSON text {"key": <key>|null, "unit": <name>|null}, at most one of them given. A
   folder that holds a published.json is one build's place and answers that build (an ask it does
   not hold is refused by name). Else key reads <folder>/builds/<key>, and a key nobody published
   answers {"place": null}, not a refusal; unit reads the build its name entry states; with neither,
   the folder's one build is read, and a folder of several is refused "<folder>: holds <n> builds
   (<unit names, sorted>); name the kernel to load or read a build's place". A unit nobody built is
   refused "<folder>: holds no build of '<unit>' (built: <names, sorted>)", also when its name entry
   points at a build that is gone; a name entry this library did not write is refused "<folder>/
   names/<entry>: is not a name entry this library wrote; nothing was read or written". Every answer
   is the record plus "place", the build's folder. A folder without a build, or with a file that
   differs, is refused by name (io). */
int32_t ob_published(const char* folder, const char* ask, ob_answer** out);

/** An operation over the store under root. op "reset" removes the folders the store wrote under
   root and nothing else, and refuses a root it never wrote; any other op is refused
   by name (bad_request). The counters of a library are its own entry, ob_state. */
int32_t ob_store(const char* op, const char* root, ob_answer** out);

#ifdef __cplusplus
}
#endif
#endif
