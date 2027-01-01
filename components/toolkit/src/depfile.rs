//! The one reader of a compiler's dependency file (make syntax: `-MMD -MF <file>`), for the compiles of the toolkit and of the
//! backends' build scripts: which files a compile read.

/// The prerequisites a make-style dependency file lists after its target: words split at unescaped blanks, `\ ` a blank inside a
/// word, a backslash before a line break a continuation.
#[must_use]
pub fn paths(text: &str) -> Vec<String> {
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut words = vec![];
    let mut word = String::new();
    let mut chars = joined.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&' ') => {
                word.push(' ');
                chars.next();
            }
            c if c.is_whitespace() => {
                if !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
            }
            c => word.push(c),
        }
    }
    words.extend((!word.is_empty()).then_some(word));
    // the first word is the target, which ends in the colon
    match words.iter().position(|w| w.ends_with(':')) {
        Some(at) => words.split_off(at + 1),
        None => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: a dependency file of the form compilers write with `-MMD`, transcribed by hand.
    #[test]
    fn the_prerequisites_are_the_words_after_the_target() {
        let text = "obj/Context.o: eagle/door/Context.cpp \\\n  eagle/door/Context.h /usr/include/stdio.h\n";
        assert_eq!(
            paths(text),
            [
                "eagle/door/Context.cpp",
                "eagle/door/Context.h",
                "/usr/include/stdio.h"
            ]
        );
    }

    #[test]
    fn an_escaped_blank_stays_inside_its_path_and_a_crlf_continuation_joins() {
        let text = "a.o: /a\\ folder/x.h \\\r\n /b/y.h\r\n";
        assert_eq!(paths(text), ["/a folder/x.h", "/b/y.h"]);
    }

    #[test]
    fn a_text_without_a_rule_names_no_file() {
        assert_eq!(paths(""), [] as [String; 0]);
        assert_eq!(paths("no rule here"), [] as [String; 0]);
    }
}
