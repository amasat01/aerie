//! The reading of a compiler's stack-usage report (the `.su` file `-fstack-usage` writes) into the frame figures of the
//! object it describes: the largest frame a compiler could bound, and the functions whose frame it could not.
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

/// The grammar `stack_usage` over the text of a report (the image is not read): `{"frame_bytes": <the largest figure of every
/// static and dynamic,bounded line, 0 for none>, "dynamic": [<the function of every line whose frame has no bound>]}`. A line of
/// another shape bounds nothing and is listed in `dynamic` as written.
#[must_use]
pub fn grammar(text: &str, _image: &[u8]) -> J {
    let (mut largest, mut unbounded) = (0, vec![]);
    for frame in frames(text) {
        match frame {
            Ok(frame) if BOUNDED_KINDS.contains(&frame.kind.as_str()) => {
                largest = largest.max(frame.bytes);
            }
            Ok(frame) => unbounded.push(frame.function),
            Err(line) => unbounded.push(line),
        }
    }
    wire::obj(vec![
        ("frame_bytes", wire::n(largest)),
        ("dynamic", wire::strs(&unbounded)),
    ])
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
    fn the_figure_is_the_largest_bounded_frame_and_an_unbounded_or_unread_line_is_listed() {
        let report = format!("{SIGNATURE_LINE}\nk.cpp:3:1:small\t64\tstatic\nk.cpp:9:1:grows\t48\tdynamic\n\nnot a frame\n");
        assert_eq!(
            wire::render(&grammar(&report, &[])),
            r#"{"frame_bytes":50848,"dynamic":["grows","not a frame"]}"#
        );
        assert_eq!(
            wire::render(&grammar("", &[])),
            r#"{"frame_bytes":0,"dynamic":[]}"#
        );
    }
}
