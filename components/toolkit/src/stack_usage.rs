//! The reading of a compiler's stack-usage report (the `.su` file `-fstack-usage` writes) into the stack figures of the
//! object it describes: the sum of the frames of all its functions, and the functions whose frame the compiler could not bound.
//! The sum bounds the stack any call path through the object takes when no function of it calls itself.
use crate::wire;
use codec::json::J;

/// One line of a stack-usage report: the function's symbol, its frame in bytes and the kind of that figure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// The function's symbol.
    pub function: String,
    /// The bytes the compiler states for its frame.
    pub bytes: u64,
    /// `static`, `dynamic,bounded` or `dynamic`.
    pub kind: String,
}

/// The kinds whose figure bounds what the function takes: `static`, and `dynamic,bounded`, which a compiler writes for a function that realigns its
/// stack. A plain `dynamic` frame has no bound.
pub const BOUNDED_KINDS: [&str; 2] = ["static", "dynamic,bounded"];

/// The function a line of a report names. One compiler writes `file:line:column:name`, another `file:line:column:return-type
/// name(signature)`. The name is the last word before the first `(`, or the field after its third `:` without one.
fn function_of(field: &str) -> String {
    let head = field.split_once('(').map_or(field, |(before, _)| before);
    match head.rsplit_once(char::is_whitespace) {
        Some((_, name)) => name.to_string(),
        None => head.splitn(4, ':').last().unwrap_or(head).to_string(),
    }
}

/// The line `line` of a report as a frame: the last two tab-separated fields are the bytes and the kind, whatever the compiler
/// writes before them; none for a line of another shape.
fn frame_of(line: &str) -> Option<Frame> {
    let mut fields = line.rsplitn(3, '\t');
    let kind = fields.next()?.to_string();
    let bytes = fields.next()?.parse().ok()?;
    let function = function_of(fields.next()?);
    Some(Frame {
        function,
        bytes,
        kind,
    })
}

/// The frames of `report`, one per non-empty line; a line of another shape is answered as itself (`Err`), so no line is passed
/// over unread.
#[must_use]
pub fn frames(report: &str) -> Vec<Result<Frame, String>> {
    report
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| frame_of(line).ok_or_else(|| line.to_string()))
        .collect()
}

/// The grammar `stack_usage` over the text of a report (the image is not read): `{"stack_bytes": <the sum of the figure of every
/// line>, "dynamic": [<the function of every line whose frame has no bound>]}`.
///
/// # Errors
/// Refuses, rather than read as a smaller stack, a report it cannot trust: a line whose frame is not a number of bytes, named as
/// written, and a report that names no function. Every report it reads is of a compile of a unit with an entry, so a report
/// without a line is one the compile did not write in full.
pub fn grammar(text: &str, _image: &[u8]) -> Result<J, String> {
    let (mut sum, mut unbounded) = (0u64, vec![]);
    let read = frames(text);
    if read.is_empty() {
        return Err(
            "the report names no function, and a compiled unit holds its entry at least".into(),
        );
    }
    for frame in read {
        let frame = frame.map_err(|line| format!("the line {line:?} states no frame in bytes"))?;
        sum = sum
            .checked_add(frame.bytes)
            .ok_or_else(|| format!("the frames of the report pass {} bytes", u64::MAX))?;
        if !BOUNDED_KINDS.contains(&frame.kind.as_str()) {
            unbounded.push(frame.function);
        }
    }
    Ok(wire::obj(vec![
        ("stack_bytes", wire::n(sum)),
        ("dynamic", wire::strs(&unbounded)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One line each of two compilers' reports of the same function: one writes the return type and the whole signature before
    /// the tab and may call a function that realigns its stack `dynamic,bounded`, the other writes the bare name after a path.
    const SIGNATURE_LINE: &str = "k.cpp:119:6:void ordered_sum_host(void* const*, std::int64_t, std::int64_t, std::int64_t, void*)\t50848\tdynamic,bounded";
    const NAME_LINE: &str = "/tmp/frames/k.cpp:119:6:ordered_sum_host\t50848\tstatic";

    #[test]
    fn a_line_of_either_compiler_gives_the_functions_name_its_bytes_and_its_kind() {
        let frame = |function: &str, kind: &str| {
            Ok(Frame {
                function: function.into(),
                bytes: 50848,
                kind: kind.into(),
            })
        };
        assert_eq!(
            frames(SIGNATURE_LINE),
            [frame("ordered_sum_host", "dynamic,bounded")]
        );
        assert_eq!(frames(NAME_LINE), [frame("ordered_sum_host", "static")]);
    }

    #[test]
    fn the_figure_is_the_sum_of_every_frame_and_an_unbounded_line_is_listed() {
        let report = format!(
            "{SIGNATURE_LINE}\nk.cpp:3:1:small\t64\tstatic\nk.cpp:9:1:grows\t48\tdynamic\n\n"
        );
        assert_eq!(
            grammar(&report, &[]).map(|j| wire::render(&j)),
            Ok(r#"{"stack_bytes":50960,"dynamic":["grows"]}"#.to_string())
        );
    }

    #[test]
    fn a_line_of_another_shape_or_an_empty_report_is_refused_and_never_read_as_no_stack() {
        let report = format!("{SIGNATURE_LINE}\nnot a frame\n");
        assert_eq!(
            grammar(&report, &[]),
            Err(r#"the line "not a frame" states no frame in bytes"#.to_string())
        );
        assert!(grammar(" \n", &[])
            .unwrap_err()
            .starts_with("the report names no function"));
    }
}
