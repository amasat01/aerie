//! Check 9 of the generator: a host node's callables and a handle's list of owned nodes are shared with the garbage collector,
//! which on a free-threaded interpreter runs `tp_clear` while other threads are live. Every access of a node's `fn` or `vjp` and
//! every use of a handle's `owned` or `n_owned` therefore sits between `SECTION_BEGIN` and `SECTION_END` of the Door's records,
//! in the function that makes it, with these exceptions, each stated with the reason it holds:
//! `Handle_traverse` is `tp_traverse`, which the collector runs with the world stopped; `m_host_node` is a Door method, whose
//! wrapper takes the records section around it; `handle_free`, `handle_owns` and `host_node_disown` are called only by code that holds it (the Door's free methods, which its
//! wrapper puts in the section, and the release and the clear, which take it).
//! A reader that finds no access at all, or none inside a section, is red: it examined nothing.
use crate::policy::{blanked, functions, identifiers, line_of};

/// The functions whose accesses need no section of their own, with the reason (stated above).
const HELD_BY_CALLER: [&str; 5] = [
    "handle_free",
    "Handle_traverse",
    "m_host_node",
    "handle_owns",
    "host_node_disown",
];

/// The members shared with the collector: reached through `->` and, for `fn`, not the Door's table of runtime functions
/// (`d->fn.eg_*`).
const MEMBERS: [&str; 4] = ["fn", "vjp", "owned", "n_owned"];

/// The functions that must hold at least one access, in a section: the two paths the race lies between.
const REQUIRED: [&str; 2] = ["host_call_python", "Handle_clear"];

/// Check 9 over the text of `door.c`: the reds, the accesses read and how many of them sit inside a section.
#[must_use]
pub fn check(src: &str) -> (Vec<String>, usize, usize) {
    let text = blanked(src);
    let idents = identifiers(&text);
    let bodies = functions(&text);
    let (mut red, mut accesses, mut held) = (vec![], 0usize, 0usize);
    let mut held_in: Vec<String> = vec![];
    for (at, word) in &idents {
        if !MEMBERS.contains(word) {
            continue;
        }
        let before = text[..*at].trim_end();
        if !before.ends_with("->") {
            continue;
        }
        if *word == "fn" && text[at + word.len()..].starts_with('.') {
            continue;
        }
        accesses += 1;
        let Some((name, open, close)) = bodies.iter().find(|(_, o, c)| o < at && at < c) else {
            red.push(format!(
                "door.c:{}: ->{word} is used outside a function",
                line_of(&text, *at)
            ));
            continue;
        };
        let begins: Vec<usize> = idents
            .iter()
            .filter(|(i, w)| *w == "SECTION_BEGIN" && open < i && i < close)
            .map(|(i, _)| *i)
            .collect();
        let ends: Vec<usize> = idents
            .iter()
            .filter(|(i, w)| *w == "SECTION_END" && open < i && i < close)
            .map(|(i, _)| *i)
            .collect();
        let inside = begins.iter().any(|b| {
            b < at
                && ends
                    .iter()
                    .any(|e| e > at && ends.iter().all(|x| x > at || x < b))
        });
        if inside {
            held += 1;
            held_in.push(name.clone());
        } else if !HELD_BY_CALLER.contains(&name.as_str()) {
            red.push(format!(
                "door.c:{}: {name} reaches ->{word} outside the records section (SECTION_BEGIN .. SECTION_END)",
                line_of(&text, *at)
            ));
        }
    }
    for name in REQUIRED {
        if !held_in.iter().any(|held| held == name) {
            red.push(format!(
                "door.c: {name} holds no access inside a section: the check has nothing to hold it to"
            ));
        }
    }
    (red, accesses, held)
}
