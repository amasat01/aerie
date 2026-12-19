//! Check 7 of the generator: the hand-written face of the binding (`types.c`, `module.h`, `door.c`) holds no policy. It converts,
//! calls and raises; which library, which device and which words a backend uses are the libraries' own to state. Each rule below
//! names a pattern that would put such a choice, or an unchecked conversion, into the face; a hit is red and named by file and line.
//! Comments are not read: a rule judges code and the text a string literal hands out.

/// The face's files, read from the template folder.
pub const FILES: [&str; 3] = ["types.c", "module.h", "door.c"];

/// The one loader entry the face may call: it finds a run-door function in an opened library. Every other `ob_*` entry is a
/// generated wrapper's.
const LOADER_CALL: &str = "ob_runtime_symbol";

/// The device types of `DLPack` other than `kDLCPU`: a device's type is the door's to state (`eg_ctx_info.device_type`), never the face's.
const DEVICE_CONSTANTS: [&str; 15] = [
    "kDLCUDA",
    "kDLCUDAHost",
    "kDLOpenCL",
    "kDLVulkan",
    "kDLMetal",
    "kDLVPI",
    "kDLROCM",
    "kDLROCMHost",
    "kDLExtDev",
    "kDLCUDAManaged",
    "kDLOneAPI",
    "kDLWebGPU",
    "kDLHexagon",
    "kDLMAIA",
    "kDLTrn",
];

/// Target and platform words, compared with a whole string literal without regard to case: the door states its platform word.
const TARGET_WORDS: [&str; 5] = ["cpu", "cuda", "host", "embeddedc", "embedded-c"];

/// The four checked conversions, the only functions that may read a Python integer (`PyLong_As*`).
const CHECKED_CONVERSIONS: [&str; 4] = ["arg_i32", "arg_u32", "arg_i64", "arg_size"];

/// The members of the door's host node descriptor that take a function the door calls back on any thread.
const HOST_CALLBACK_MEMBERS: [&str; 3] = ["fn", "vjp", "release"];

/// A source with its comments blanked (each comment character a space, newlines kept, so offsets and lines stay) and its string
/// literals, each with the line it starts on.
struct Code {
    /// The text with comments blanked; string and character literals stay.
    text: String,
    /// The contents of each string literal, with its line.
    strings: Vec<(usize, String)>,
}

/// The source with its comments blanked (string and character literals stay).
pub(crate) fn blanked(src: &str) -> String {
    read_code(src).text
}

/// Blanks the comments of a C source and collects its string literals.
fn read_code(src: &str) -> Code {
    let chars: Vec<char> = src.chars().collect();
    let mut text = String::with_capacity(src.len());
    let mut strings = vec![];
    let (mut i, mut line) = (0usize, 1usize);
    let blank = |c: char| if c == '\n' { '\n' } else { ' ' };
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '/' && next == Some('*') {
            let mut j = i + 2;
            while j < chars.len() && !(chars[j] == '*' && chars.get(j + 1) == Some(&'/')) {
                j += 1;
            }
            let end = (j + 2).min(chars.len());
            for &k in &chars[i..end] {
                line += usize::from(k == '\n');
                text.push(blank(k));
            }
            i = end;
        } else if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                text.push(' ');
                i += 1;
            }
        } else if c == '"' || c == '\'' {
            let start = line;
            let mut literal = String::new();
            text.push(c);
            i += 1;
            while i < chars.len() && chars[i] != c {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    literal.push(chars[i]);
                    text.push(chars[i]);
                    i += 1;
                }
                line += usize::from(chars[i] == '\n');
                literal.push(chars[i]);
                text.push(chars[i]);
                i += 1;
            }
            if i < chars.len() {
                text.push(c);
                i += 1;
            }
            if c == '"' {
                strings.push((start, literal));
            }
        } else {
            line += usize::from(c == '\n');
            text.push(c);
            i += 1;
        }
    }
    Code { text, strings }
}

/// Every identifier of the code with its byte offset.
pub(crate) fn identifiers(text: &str) -> Vec<(usize, &str)> {
    let mut out = vec![];
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push((start, &text[start..i]));
        } else if c.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else if c == b'"' || c == b'\'' {
            i += 1;
            while i < bytes.len() && bytes[i] != c {
                i += if bytes[i] == b'\\' { 2 } else { 1 };
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

/// The line of a byte offset.
pub(crate) fn line_of(text: &str, at: usize) -> usize {
    text[..at].matches('\n').count() + 1
}

/// The functions defined at file level: name, the offset of the body's opening brace and of its closing brace.
pub(crate) fn functions(text: &str) -> Vec<(String, usize, usize)> {
    let bytes = text.as_bytes();
    let mut out = vec![];
    let (mut depth, mut open, mut i) = (0usize, 0usize, 0usize);
    while i < bytes.len() {
        match bytes[i] {
            b'"' | b'\'' => {
                let quote = bytes[i];
                i += 1;
                while i < bytes.len() && bytes[i] != quote {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'{' => {
                if depth == 0 {
                    open = i;
                }
                depth += 1;
            }
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    // a body follows a parameter list: `name(...) {`; an initializer or a struct does not
                    let head = text[..open].trim_end();
                    if head.ends_with(')') {
                        if let Some(name) = function_name(head) {
                            out.push((name, open, i));
                        }
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// The name before the parameter list that `head` ends with.
fn function_name(head: &str) -> Option<String> {
    let bytes = head.as_bytes();
    let mut depth = 0usize;
    for at in (0..bytes.len()).rev() {
        match bytes[at] {
            b')' => depth += 1,
            b'(' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let before = head[..at].trim_end();
                    let name: String = before
                        .chars()
                        .rev()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    return (!name.is_empty()).then_some(name);
                }
            }
            _ => {}
        }
    }
    None
}

/// The functions the door's host node descriptor is handed (`.fn = f`, `.vjp = cond ? f : NULL`, `.release = f`) among `defined`.
fn host_callbacks(text: &str, defined: &[(String, usize, usize)]) -> Vec<String> {
    let mut out = vec![];
    for member in HOST_CALLBACK_MEMBERS {
        let key = format!(".{member}");
        let mut from = 0;
        while let Some(at) = text[from..].find(&key) {
            let after = from + at + key.len();
            from = after;
            let rest = text[after..].trim_start();
            if !rest.starts_with('=') || rest.starts_with("==") {
                continue;
            }
            let value: String = rest[1..]
                .chars()
                .take_while(|c| *c != ',' && *c != '}')
                .collect();
            for (_, word) in identifiers(&value) {
                if defined.iter().any(|(name, _, _)| name == word) && !out.iter().any(|n| n == word)
                {
                    out.push(word.to_string());
                }
            }
        }
    }
    out
}

/// The reds of one file of the face, each naming the file, the line and the rule.
#[must_use]
pub fn check_file(file: &str, src: &str) -> Vec<String> {
    let code = read_code(src);
    let text = &code.text;
    let defined = functions(text);
    let mut red = vec![];
    for (at, word) in identifiers(text) {
        let line = line_of(text, at);
        let called = text[at + word.len()..].trim_start().starts_with('(');
        if word.starts_with("ob_") && called && word != LOADER_CALL {
            red.push(format!(
                "{file}:{line}: calls the loader entry {word}; only {LOADER_CALL} is the face's"
            ));
        }
        if DEVICE_CONSTANTS.contains(&word) {
            red.push(format!(
                "{file}:{line}: names the device type {word}; the door states its device type"
            ));
        }
        if word == "getenv" || word == "secure_getenv" {
            red.push(format!("{file}:{line}: reads the environment ({word})"));
        }
        if word.starts_with("PyLong_As") {
            let inside = defined
                .iter()
                .find(|(_, open, close)| *open < at && at < *close)
                .map(|(name, _, _)| name.as_str());
            if !inside.is_some_and(|name| CHECKED_CONVERSIONS.contains(&name)) {
                red.push(format!(
                    "{file}:{line}: {word} outside the checked conversions {}",
                    CHECKED_CONVERSIONS.join(" ")
                ));
            }
        }
    }
    for (line, literal) in &code.strings {
        let lower = literal.to_ascii_lowercase();
        if TARGET_WORDS.contains(&lower.as_str()) {
            red.push(format!("{file}:{line}: the quoted target or platform word \"{literal}\"; the door states it"));
        }
        if lower.contains("libaerie") || lower.contains(".dylib") || is_library_name(&lower) {
            red.push(format!(
                "{file}:{line}: the library file name \"{literal}\"; the loader finds a library"
            ));
        }
    }
    for name in host_callbacks(text, &defined) {
        if let Some((_, open, close)) = defined.iter().find(|(n, _, _)| *n == name) {
            let body = text[open + 1..*close].trim_start();
            let first = body.split(';').next().unwrap_or("");
            if !first.contains("PyGILState_Ensure") {
                red.push(format!(
                    "{file}:{}: the host callback {name} does not take the interpreter lock (PyGILState_Ensure) in its first statement",
                    line_of(text, *open)
                ));
            }
        }
    }
    red
}

/// Whether a literal holding `.so` names a shared object: `.so` at its end or before a version (`.so.1`).
fn is_library_name(lower: &str) -> bool {
    lower.match_indices(".so").any(|(at, _)| {
        let rest = &lower[at + 3..];
        rest.is_empty() || rest.starts_with('.') || rest.starts_with('"')
    })
}

/// Check 7 over the face in `template`: the reds, and the count of files read.
#[must_use]
pub fn check(template: &str) -> (Vec<String>, usize) {
    let mut red = vec![];
    let mut files_read = 0;
    for file in FILES {
        let path = format!("{template}/{file}");
        match std::fs::read_to_string(&path) {
            Ok(src) => {
                files_read += 1;
                red.extend(check_file(file, &src));
            }
            Err(e) => red.push(format!("{path}: {e}")),
        }
    }
    (red, files_read)
}
