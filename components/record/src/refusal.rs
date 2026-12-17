//! A step of the record declining a well-formed call: its kind, whose name is the door's code, and the sentence.

/// The kind of a refusal; [`Kind::code`] is the code the door answers with (the record uses two of the door's codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A text the record will not take: malformed JSON, a member missing or unknown, a value outside its rule.
    BadRequest,
    /// A file or folder of the store could not be read or written.
    Io,
}

impl Kind {
    /// The door's code of the kind, as the C string the door's reply carries.
    #[must_use]
    pub fn c_code(self) -> &'static std::ffi::CStr {
        match self {
            Kind::BadRequest => c"bad_request",
            Kind::Io => c"io",
        }
    }

    /// The door's code of the kind.
    #[must_use]
    pub fn code(self) -> &'static str {
        self.c_code().to_str().unwrap_or_default()
    }
}

/// A refusal: its kind and the sentence that names the thing refused and the way out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// What kind of step declined.
    pub kind: Kind,
    /// The sentence, without the door's step.
    pub message: String,
}

impl Refusal {
    /// A text the record will not take.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Refusal {
            kind: Kind::BadRequest,
            message: message.into(),
        }
    }

    /// A file or folder that could not be read or written: `what` names it, `error` is the system's reason.
    #[must_use]
    pub fn io(what: &str, error: &std::io::Error) -> Self {
        Refusal {
            kind: Kind::Io,
            message: format!("{what}: {error}"),
        }
    }
}

/// A JSON text that does not parse, refused naming what it was meant to be.
pub(crate) fn not_json(what: &str, why: &str) -> Refusal {
    Refusal::bad_request(format!("the {what} cannot be read as JSON: {why}"))
}
