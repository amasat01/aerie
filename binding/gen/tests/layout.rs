//! Check 8 of the generator: the door header is checked by what it is. Each planted change of a copy of `contract/aerie.h` that
//! moves its binary layout without moving its door number must turn the check red, naming the door number.
use std::path::{Path, PathBuf};
use std::process::Command;

/// The repository root, two folders above this crate.
fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Runs check 8 over `header` (the header's text) in a fresh folder named `case`; returns whether it passed and its output.
fn check(case: &str, header: &str) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!("aerie_layout_{}_{case}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let path = dir.join("aerie.h");
    std::fs::write(&path, header).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let run = Command::new(env!("CARGO_BIN_EXE_gen"))
        .arg("--layout")
        .arg("--door")
        .arg(&path)
        .arg("--layouts")
        .arg(repo().join("binding/gen/abi_layouts.txt"))
        .arg("--header-check")
        .arg(dir.join("header_check.c"))
        .arg("--rust")
        .arg(repo().join("components/record/src/abi/aerie_h.rs"))
        .output()
        .unwrap_or_else(|e| panic!("gen: {e}"));
    std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let text =
        String::from_utf8_lossy(&run.stdout).into_owned() + &String::from_utf8_lossy(&run.stderr);
    (run.status.success(), text)
}

/// The checked-in header.
fn header() -> String {
    std::fs::read_to_string(repo().join("contract/aerie.h"))
        .unwrap_or_else(|e| panic!("contract/aerie.h: {e}"))
}

/// The header with `from` replaced by `to`; `from` must occur exactly once.
fn planted(from: &str, to: &str) -> String {
    let text = header();
    assert_eq!(
        text.matches(from).count(),
        1,
        "the planted text occurs once: {from}"
    );
    text.replacen(from, to, 1)
}

/// The header with the declaration lines `first` and `second` of the struct `name` swapped. The
/// members are found by their declarations alone, so the text between them is free to change.
fn swapped(name: &str, first: &str, second: &str) -> String {
    let text = header();
    let end = text
        .find(&format!("}} {name};"))
        .unwrap_or_else(|| panic!("the header closes {name}"));
    let start = text[..end]
        .rfind("typedef struct {")
        .unwrap_or_else(|| panic!("the header opens {name}"));
    let body = &text[start..end];
    for member in [first, second] {
        assert_eq!(
            body.matches(member).count(),
            1,
            "{name} declares it once: {member}"
        );
    }
    let hold = "\u{0}";
    let body = body
        .replacen(first, hold, 1)
        .replacen(second, first, 1)
        .replacen(hold, second, 1);
    format!("{}{body}{}", &text[..start], &text[end..])
}

/// The door number the checked-in header defines.
fn door_number() -> String {
    let header = header();
    let line = header
        .lines()
        .find_map(|line| line.strip_prefix("#define OB_ABI "));
    line.map_or_else(
        || panic!("the header defines OB_ABI"),
        |n| n.trim().to_string(),
    )
}

/// Asserts that check 8 is red on the planted header because its layout no longer matches its door number.
fn red_on_layout(case: &str, header: &str) {
    let (passed, text) = check(case, header);
    assert!(!passed, "{case}: check 8 passed a changed layout:\n{text}");
    assert!(
        text.contains(&format!("the layout of door {}", door_number())),
        "{case}: red for another reason:\n{text}"
    );
}

/// The line of the table member `name` in the header (one line per member).
fn table_line(name: &str) -> String {
    let needle = format!("(*{name})(");
    header()
        .lines()
        .find(|line| line.contains(&needle))
        .unwrap_or_else(|| panic!("the table has a member {name}"))
        .to_string()
}

#[test]
fn the_checked_in_header_matches_its_door_number() {
    let (passed, text) = check("as_is", &header());
    assert!(passed, "{text}");
}

#[test]
fn two_table_members_swapped_turn_check_8_red() {
    let (merge, raise) = (table_line("merge"), table_line("raise"));
    let swapped = header()
        .replacen(&merge, "@MERGE@", 1)
        .replacen(&raise, &merge, 1)
        .replacen("@MERGE@", &raise, 1);
    red_on_layout("swapped", &swapped);
}

#[test]
fn a_table_member_added_turns_check_8_red() {
    let raise = table_line("raise");
    let added = format!("{raise}\n    int32_t (*rise)(const char*, size_t, ob_reply*);");
    red_on_layout("added", &planted(&raise, &added));
}

#[test]
fn a_table_member_deleted_turns_check_8_red() {
    red_on_layout(
        "deleted",
        &planted(&format!("{}\n", table_line("raise")), ""),
    );
}

#[test]
fn a_table_member_given_another_argument_turns_check_8_red() {
    let card = table_line("card");
    let retyped = card.replacen(
        "(const char*, ob_reply*)",
        "(const char*, size_t, ob_reply*)",
        1,
    );
    red_on_layout("retyped", &planted(&card, &retyped));
}

#[test]
fn two_view_members_reordered_turn_check_8_red() {
    let reordered = swapped(
        "ob_view",
        "    const char* code;\n",
        "    const char* text;\n",
    );
    red_on_layout("reordered_view", &reordered);
}

#[test]
fn two_reply_members_reordered_turn_check_8_red() {
    let reordered = swapped(
        "ob_reply",
        "    size_t part_lens[4];\n",
        "    void* keep;\n",
    );
    red_on_layout("reordered_reply", &reordered);
}

#[test]
fn a_view_member_dropped_turns_check_8_red() {
    red_on_layout(
        "dropped",
        &planted("    uint32_t reserved;\n} ob_view;", "} ob_view;"),
    );
}

#[test]
fn an_entry_added_turns_check_8_red() {
    let close = "int32_t ob_close(ob_backend* lib, ob_answer** out);";
    let added = format!("{close}\nint32_t ob_reopen(ob_backend* lib, ob_answer** out);");
    red_on_layout("entry", &planted(close, &added));
}

#[test]
fn a_declaration_the_generator_cannot_read_is_refused_by_name() {
    let close = "int32_t ob_close(ob_backend* lib, ob_answer** out);";
    let odd = format!("{close}\nint32_t ob_odd(int (*callback)(void), ob_answer** out);");
    let (passed, text) = check("unreadable", &planted(close, &odd));
    assert!(!passed, "{text}");
    assert!(
        text.contains("ob_odd"),
        "the refusal names the declaration:\n{text}"
    );
}
