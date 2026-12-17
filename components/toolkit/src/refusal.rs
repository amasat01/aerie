//! The named refusals of the tool side: what a caller is told when a request cannot be served.
use std::fmt;
use std::io;

/// Why a request was refused; each kind has a stable name the door carries to its caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The request or the build facts it carries are malformed.
    BadRequest,
    /// A tool the request needs is not on this machine.
    ToolAbsent,
    /// A source text is over the compile budget.
    OverBudget,
    /// A tool did not finish within the wall-clock limit.
    TimedOut,
    /// A tool ran out of memory under the address-space cap.
    OutOfMemory,
    /// A tool ran and failed.
    ToolFailed,
    /// A file or folder the tool side needs could not be read or written.
    Io,
}

impl Kind {
    /// The name of the kind, as the door states it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Kind::BadRequest => "bad_request",
            Kind::ToolAbsent => "tool_absent",
            Kind::OverBudget => "over_budget",
            Kind::TimedOut => "timed_out",
            Kind::OutOfMemory => "out_of_memory",
            Kind::ToolFailed => "tool_failed",
            Kind::Io => "io",
        }
    }
}

/// A refusal: its kind and a text that names the thing and the way out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// What kind of refusal this is.
    pub kind: Kind,
    /// The text for the person who reads it.
    pub message: String,
}

impl Refusal {
    /// A refusal of `kind` with `message`.
    pub fn new(kind: Kind, message: impl Into<String>) -> Self {
        Refusal {
            kind,
            message: message.into(),
        }
    }

    /// A malformed-request refusal.
    pub fn bad(message: impl Into<String>) -> Self {
        Self::new(Kind::BadRequest, message)
    }

    /// An I/O refusal naming what was being done and the path involved.
    #[must_use]
    pub fn io(what: &str, path: &std::path::Path, error: &io::Error) -> Self {
        Self::new(Kind::Io, format!("{what} {}: {error}", path.display()))
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}

impl std::error::Error for Refusal {}

impl From<aerie_record::refusal::Refusal> for Refusal {
    fn from(refused: aerie_record::refusal::Refusal) -> Self {
        let kind = match refused.kind {
            aerie_record::refusal::Kind::BadRequest => Kind::BadRequest,
            aerie_record::refusal::Kind::Io => Kind::Io,
        };
        Refusal::new(kind, refused.message)
    }
}

/// The result type of the tool side.
pub type Done<T> = Result<T, Refusal>;

#[cfg(test)]
mod tests {
    use super::{Kind, Refusal};
    use aerie_record::refusal as record;

    #[test]
    fn each_record_kind_becomes_the_tool_side_kind_of_the_same_name() {
        for (from, to) in [
            (record::Kind::BadRequest, Kind::BadRequest),
            (record::Kind::Io, Kind::Io),
        ] {
            let refused = Refusal::from(record::Refusal {
                kind: from,
                message: "why".into(),
            });
            assert_eq!(refused.kind, to, "{from:?}");
            assert_eq!(refused.kind.name(), from.code(), "{from:?}");
            assert_eq!(refused.message, "why", "{from:?}");
        }
    }
}
