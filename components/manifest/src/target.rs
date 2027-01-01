//! The one spelling of a target id.

/// The canonical spelling of the target name `name`, which is also the one a user reads and types: lowercase, each run of
/// whitespace, dashes and underscores written as one dash, none at either end (`" Ab_Cd "` is `ab-cd`, `Embedded_C` is
/// `embedded-c`). That form must be a letter followed by letters, digits and dashes (ASCII, lowercase). The dash is kept because
/// no id is ever a file stem or a symbol part (the machine form of a backend's name is [`shown`]'s argument, which is); a rule
/// that dropped it would show a spelling nobody writes (`embeddedc`).
///
/// # Errors
/// The sentence that names `name` and the rule, when the canonical form is not a lowercase letter followed by lowercase
/// letters, digits and dashes.
pub fn canonical(name: &str) -> Result<String, String> {
    let spelled = name
        .split(|c: char| c.is_whitespace() || c == '_' || c == '-')
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join("-");
    let mut chars = spelled.chars();
    let letter = chars.next().is_some_and(|c| c.is_ascii_lowercase());
    if letter && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
        Ok(spelled)
    } else {
        Err(not_an_id(&aerie_record::json::quote(name)))
    }
}

/// The spelling a user reads of a backend's `name`: the name is the machine form (the stem of its library file, its entry point and
/// its folder, so it has underscores), and the shown form writes each underscore as a dash (`embedded_c` is `embedded-c`), as the
/// distribution name of its wheel does. Refusal sentences print this form.
#[must_use]
pub fn shown(name: &str) -> String {
    name.replace('_', "-")
}

/// The refusal sentence for a target id that reads `shown` in a sentence.
#[must_use]
pub fn not_an_id(shown: &str) -> String {
    format!(
        "the target id {shown} is not a target id: lowercased, with each run of whitespace, dashes and underscores written as one \
         dash, it must be a letter followed by letters, digits and dashes"
    )
}
