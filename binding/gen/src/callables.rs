//! Check 9 of the generator: a host node's callables are one Python object (`Callables`) that the door reaches only through a weak
//! reference and the handles that can run the node keep with a counted reference (the rule at `Handle` in door.c). The members
//! `fn` and `vjp` of that object are therefore read in exactly these functions: `Callables_traverse` and `Callables_clear` (the
//! collector's), `callables_make` (the object is not shared yet) and `host_call_python`, which reads them only after
//! `callables_hold` gave it a counted reference. Any other function that reaches `->fn` or `->vjp` is red, named by line, and so is
//! a `host_call_python` that reads before it holds. A reader that finds no access in `host_call_python` or `Callables_clear` is
//! red: it examined nothing. Two more rules keep the race from coming back: `host_call_python` takes its own reference to the
//! callable before it releases the callables object and releases its own only after `PyObject_CallObject`, and no graph, runner or
//! host node handle is made by `handle_make` (only `handle_make_keeping` gives them their keeps).
use crate::policy::{blanked, functions, identifiers, line_of};

/// The functions that may reach a callables object's members.
const MAY_REACH: [&str; 4] = [
    "Callables_traverse",
    "Callables_clear",
    "callables_make",
    "host_call_python",
];

/// The functions that must hold at least one access: the call and the clear the race lies between.
const REQUIRED: [&str; 2] = ["host_call_python", "Callables_clear"];

/// Check 9 over the text of `door.c`: the reds, the accesses read and how many of them are the held call's.
#[must_use]
pub fn check(src: &str) -> (Vec<String>, usize, usize) {
    let text = blanked(src);
    let idents = identifiers(&text);
    let bodies = functions(&text);
    let (mut red, mut accesses, mut held) = (vec![], 0usize, 0usize);
    let mut seen: Vec<String> = vec![];
    for (at, word) in &idents {
        // `->fn` and `->vjp`, but not the Door's table of runtime functions (`d->fn.eg_*`)
        if !(*word == "fn" || *word == "vjp") || !text[..*at].trim_end().ends_with("->") {
            continue;
        }
        if *word == "fn" && text[at + word.len()..].starts_with('.') {
            continue;
        }
        accesses += 1;
        let Some((name, open, _)) = bodies.iter().find(|(_, o, c)| o < at && at < c) else {
            red.push(format!(
                "door.c:{}: ->{word} is used outside a function",
                line_of(&text, *at)
            ));
            continue;
        };
        seen.push(name.clone());
        if !MAY_REACH.contains(&name.as_str()) {
            red.push(format!(
                "door.c:{}: {name} reaches ->{word} of a callables object: only {} may",
                line_of(&text, *at),
                MAY_REACH.join(", ")
            ));
        } else if name == "host_call_python" {
            let holds = idents
                .iter()
                .any(|(i, w)| *w == "callables_hold" && open < i && i < at);
            if holds {
                held += 1;
            } else {
                red.push(format!(
                    "door.c:{}: host_call_python reads ->{word} before callables_hold gave it a reference",
                    line_of(&text, *at)
                ));
            }
        }
    }
    own_reference(&text, &idents, &bodies, &mut red);
    handle_makers(&text, &idents, &mut red);
    for name in REQUIRED {
        if !seen.iter().any(|found| found == name) {
            red.push(format!(
                "door.c: {name} holds no access: the check has nothing to hold it to"
            ));
        }
    }
    (red, accesses, held)
}

/// `host_call_python` holds its own reference to the callable across the call: `Py_INCREF(callable)` before `PyObject_CallObject`
/// and `Py_DECREF(callable)` after it.
fn own_reference(
    text: &str,
    idents: &[(usize, &str)],
    bodies: &[(String, usize, usize)],
    red: &mut Vec<String>,
) {
    let Some((_, open, close)) = bodies
        .iter()
        .find(|(name, _, _)| name == "host_call_python")
    else {
        return;
    };
    let on = |word: &str, arg: &str| -> Vec<usize> {
        idents
            .iter()
            .filter(|(at, w)| {
                *w == word
                    && open < at
                    && at < close
                    && text[at + w.len()..].trim_start().starts_with(arg)
            })
            .map(|(at, _)| *at)
            .collect()
    };
    let call = on("PyObject_CallObject", "(")
        .first()
        .copied()
        .unwrap_or(usize::MAX);
    let took = on("Py_INCREF", "(callable)");
    let gave = on("Py_DECREF", "(callable)");
    if !took.iter().any(|at| *at < call) {
        red.push("door.c: host_call_python takes no reference of its own to the callable before the call".to_string());
    }
    if !gave.iter().any(|at| *at > call) {
        red.push("door.c: host_call_python releases its reference to the callable before the call ends, or never".to_string());
    }
}

/// The kinds of handle that can run a host node.
const RUNNING_KINDS: [&str; 3] = ["KIND_GRAPH", "KIND_RUNNER", "KIND_HOST_NODE"];

/// The top-level arguments of the call whose name ends at `from` in `text` (empty when no call follows).
fn call_arguments(text: &str, from: usize) -> Vec<String> {
    let rest = text[from..].trim_start();
    let Some(inner) = rest.strip_prefix('(') else {
        return vec![];
    };
    let (mut depth, mut args, mut current) = (0usize, vec![], String::new());
    for c in inner.chars() {
        match c {
            '(' | '{' | '[' => depth += 1,
            ')' | '}' | ']' if depth == 0 => break,
            ')' | '}' | ']' => depth -= 1,
            ',' if depth == 0 => {
                args.push(std::mem::take(&mut current));
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    args.push(current);
    args.iter().map(|a| a.trim().to_string()).collect()
}

/// A handle that can run a host node is made only by `handle_make_keeping` with a keeps list that is not the empty literal; `handle_make`
/// takes a kind that is spelled as one of the other `KIND_` words (a kind in a variable, or one of the three, is red), whatever its
/// first argument is called.
fn handle_makers(text: &str, idents: &[(usize, &str)], red: &mut Vec<String>) {
    for (at, word) in idents {
        if *word != "handle_make" && *word != "handle_make_keeping" {
            continue;
        }
        let args = call_arguments(text, at + word.len());
        let Some(kind) = args.get(1) else { continue };
        if kind.starts_with("Kind ") {
            continue; // the definition
        }
        let running = RUNNING_KINDS.contains(&kind.as_str());
        let line = line_of(text, *at);
        if *word == "handle_make" && (running || !kind.starts_with("KIND_")) {
            red.push(format!(
                "door.c:{line}: handle_make makes a handle of kind `{kind}`, which may run a host node: spell a kind that does not, or use handle_make_keeping"
            ));
        }
        if *word == "handle_make_keeping"
            && running
            && args.get(3).is_none_or(|k| k.contains("NULL"))
        {
            red.push(format!(
                "door.c:{line}: handle_make_keeping makes a {kind} handle with an empty keeps list"
            ));
        }
    }
}
