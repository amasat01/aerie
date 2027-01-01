//! The machine facts the writers need, read from data documents and from a probe of the running machine. The documents (JSON,
//! compiled into the library at its build) state the profile lists, the per-instruction-set rules and
//! the select weights; the probe states the instruction set and the cache sizes. The answer is the JSON of the typed
//! contract's `machine` record, which the caller hands back to a render without reading it. A file that does not match its
//! schema is refused by name at load.
use crate::backend::{unserved, Backend};
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, fault, Refusal};
pub use raptor_wings::chain::FusionRow;

/// Why a facts question failed: the caller asked something that cannot be answered (a malformed stated machine, an unknown target
/// or profile), or a data file of the library is broken.
#[derive(Debug)]
pub enum Failed {
    /// The question is malformed or names what the cards do not have.
    Bad(String),
    /// A data file of the library cannot be read or does not hold what its schema says.
    Card(String),
}

impl From<String> for Failed {
    /// A failure of a data file, which is what every plain text failure of the loaders is.
    fn from(reason: String) -> Failed {
        Failed::Card(reason)
    }
}

impl Failed {
    /// The refusal of the lowering library: a malformed question is the caller's bad request, a broken data file is the
    /// library's fault.
    pub fn refusal(self) -> Refusal {
        match self {
            Failed::Bad(reason) => bad(reason),
            Failed::Card(reason) => fault(reason),
        }
    }
}

impl From<Failed> for String {
    /// The reason in words.
    fn from(failed: Failed) -> String {
        match failed {
            Failed::Bad(reason) | Failed::Card(reason) => reason,
        }
    }
}

/// Parses the text of a data document; `file` names it in a refusal.
pub fn parse_card(text: &str, file: &str) -> Result<Json, String> {
    Ok(Contract::parse(text).map_err(|e| format!("{file}: {e}"))?.0)
}

/// The text of the data document `name` the backend holds; a name outside its documents is refused by name.
///
/// # Errors
/// Refuses a document the backend does not hold.
pub fn shipped_card<B: Backend>(backend: &B, name: &str) -> Result<String, Failed> {
    let cards = CardSet::new(backend.documents());
    cards.knows(name)?;
    Ok(cards.text(name)?)
}

/// The refusal of a stated card, by name: the library's cards are compiled in, and no request or stated machine replaces one.
pub const CARDS_COMPILED_IN: &str =
    "the library's cards are compiled in; a stated card is not taken";

/// The data documents of a library: its facts, compiled into it at its build. Every reader takes the text of its document from
/// here, and a defect in one is a fault of the library, never a mistake of a caller.
#[derive(Clone, Copy)]
pub struct CardSet<'a> {
    /// The documents, each a name and its whole text.
    documents: &'a [(&'a str, &'a str)],
}

impl<'a> CardSet<'a> {
    /// The set of the documents `documents`, each a file name and its text.
    #[must_use]
    pub fn new(documents: &'a [(&'a str, &'a str)]) -> CardSet<'a> {
        CardSet { documents }
    }

    /// Refuses a document name the library does not hold, naming the documents it does.
    ///
    /// # Errors
    /// Refuses a name outside the set.
    pub fn knows(&self, name: &str) -> Result<(), Failed> {
        match self.documents.iter().any(|(held, _)| *held == name) {
            true => Ok(()),
            false => Err(Failed::Bad(format!(
                "card: the unknown document {name}; the documents are {}",
                self.documents
                    .iter()
                    .map(|(held, _)| *held)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    /// The failure of a defect found while reading the document `file`: a broken document of the library.
    #[must_use]
    pub fn defect(&self, _file: &str, reason: String) -> Failed {
        Failed::Card(reason)
    }

    /// The text of the document `file`.
    ///
    /// # Errors
    /// Refuses a document the set does not hold.
    pub fn text(&self, file: &str) -> Result<String, String> {
        self.documents
            .iter()
            .find(|(held, _)| *held == file)
            .map(|(_, text)| (*text).to_string())
            .ok_or_else(|| format!("no document {file}"))
    }

    /// The parsed document `file`.
    ///
    /// # Errors
    /// Refuses a document the set does not hold or that is not JSON.
    pub fn json(&self, file: &str) -> Result<Json, String> {
        parse_card(&self.text(file)?, file)
    }
}

/// The members of a card as a closed set: a key outside `keys` is refused by name.
pub fn closed<'a>(
    card: &'a Json,
    file: &str,
    keys: &[&str],
) -> Result<&'a [(String, Json)], String> {
    let Json::Obj(members) = card else {
        return Err(format!("{file} is not an object"));
    };
    match members
        .iter()
        .find(|(key, _)| !keys.contains(&key.as_str()))
    {
        Some((key, _)) => Err(format!("{file} has the unknown key {key}")),
        None => Ok(members),
    }
}

/// The value of a key a card must hold.
pub fn member<'a>(card: &'a Json, file: &str, key: &str) -> Result<&'a Json, String> {
    card.get(key)
        .ok_or_else(|| format!("{file} lacks the key {key}"))
}

/// A key of a card that must be a text.
pub fn text_of(card: &Json, file: &str, key: &str) -> Result<String, String> {
    match member(card, file, key)? {
        Json::Str(text) => Ok(text.clone()),
        _ => Err(format!("{file}: {key} is not a text")),
    }
}

/// A key of a card that must be a flag.
pub fn flag_of(card: &Json, file: &str, key: &str) -> Result<bool, String> {
    match member(card, file, key)? {
        Json::Bool(flag) => Ok(*flag),
        _ => Err(format!("{file}: {key} is not a flag")),
    }
}

/// A key of a card that must be a list of texts.
pub fn names_of(card: &Json, file: &str, key: &str) -> Result<Vec<String>, String> {
    let Json::Arr(items) = member(card, file, key)? else {
        return Err(format!("{file}: {key} is not a list"));
    };
    let name = |item: &Json| item.str().map(String::from);
    items
        .iter()
        .map(name)
        .collect::<Option<_>>()
        .ok_or_else(|| format!("{file}: {key} holds an item that is not a text"))
}

/// A number of a card that must be positive.
pub fn positive(value: &Json, what: &str) -> Result<f64, String> {
    match value {
        Json::Num(n) => n
            .parse::<f64>()
            .ok()
            .filter(|w| *w > 0.0)
            .ok_or_else(|| format!("{what} is not positive")),
        _ => Err(format!("{what} is not a number")),
    }
}

/// The `select_weight` key of a card: the weights for `float64` and `float32` (`defaults`, each positive), replaced for a
/// device `arch` by the rows (`cc`, `dtype`, `select_weight`) that name it.
pub fn weights_of(card: &Json, file: &str, arch: Option<&str>) -> Result<[f64; 2], String> {
    let table = member(card, file, "select_weight")?;
    closed(table, file, &["defaults", "rows"])?;
    let defaults = member(table, file, "defaults")?;
    closed(defaults, file, &["float64", "float32"])?;
    let default = |scalar: &str| {
        positive(
            member(defaults, file, scalar)?,
            &format!("{file}: select_weight {scalar}"),
        )
    };
    let mut weights = [default("float64")?, default("float32")?];
    for row in table.get("rows").map_or(&[][..], Json::arr) {
        closed(row, file, &["cc", "dtype", "select_weight"])?;
        let weight = positive(
            member(row, file, "select_weight")?,
            &format!("{file}: a select_weight row"),
        )?;
        let at = match text_of(row, file, "dtype")?.as_str() {
            "float64" => 0,
            "float32" => 1,
            other => {
                return Err(format!(
                    "{file}: a select_weight row names the type {other}"
                ))
            }
        };
        if arch == Some(text_of(row, file, "cc")?.as_str()) {
            weights[at] = weight;
        }
    }
    Ok(weights)
}

/// A number of a fusion row that is a whole number, or null for a cost that is not measured.
pub fn optional_cost(row: &Json, file: &str, key: &str) -> Result<Option<f64>, String> {
    match member(row, file, key)? {
        Json::Null => Ok(None),
        value => positive(value, &format!("{file}: fusion row {key}")).map(Some),
    }
}

/// A fusion row of a card file, its keys closed and its numbers checked.
pub fn fusion_row(row: &Json, file: &str) -> Result<FusionRow, String> {
    let keys = [
        "regs_base",
        "regs_file",
        "launch_us",
        "plane_us_per_byte",
        "local_over_plane",
    ];
    closed(row, file, &keys)?;
    let whole = |key: &str| match member(row, file, key)?.int() {
        Some(n) if n >= 0 => Ok(n),
        _ => Err(format!("{file}: fusion row {key} is not a whole number")),
    };
    Ok(FusionRow {
        regs_base: whole("regs_base")?,
        regs_file: whole("regs_file")?,
        launch_us: optional_cost(row, file, "launch_us")?,
        plane_us_per_byte: optional_cost(row, file, "plane_us_per_byte")?,
        local_over_plane: optional_cost(row, file, "local_over_plane")?,
    })
}

/// A number as the wire writes it.
pub fn number(n: impl ToString) -> Json {
    Json::Num(n.to_string())
}

/// The select weights as the wire's record.
pub fn weights_json(weights: [f64; 2]) -> Json {
    Json::Obj(vec![
        ("float64".into(), number(weights[0])),
        ("float32".into(), number(weights[1])),
    ])
}

/// The record a caller states for a machine: a JSON object. A `cards` member is refused by name: the library's cards are compiled
/// in.
///
/// # Errors
/// Refuses text that is not a JSON object and a record that states `cards`.
pub fn stated_record(text: &str) -> Result<Json, Failed> {
    let record = Contract::parse(text)
        .map_err(|e| Failed::Bad(format!("stated machine: {e}")))?
        .0;
    let Json::Obj(members) = &record else {
        return Err(Failed::Bad("stated machine: not an object".into()));
    };
    if members.iter().any(|(key, _)| key == "cards") {
        return Err(Failed::Bad(format!("stated machine: {CARDS_COMPILED_IN}")));
    }
    Ok(record)
}

/// Refuses a member of a stated record that `keys` do not list, by name.
///
/// # Errors
/// Refuses the first member outside `keys`.
pub fn stated_closed(record: &Json, keys: &[&str]) -> Result<(), Failed> {
    let Json::Obj(members) = record else {
        return Err(Failed::Bad("stated machine: not an object".into()));
    };
    match members
        .iter()
        .find(|(key, _)| !keys.contains(&key.as_str()))
    {
        Some((key, _)) => Err(Failed::Bad(format!("stated machine: unknown key {key}"))),
        None => Ok(()),
    }
}

/// The text member `key` of a stated record, absent when the record does not state it.
///
/// # Errors
/// Refuses a member that is no text.
pub fn stated_text(record: &Json, key: &str) -> Result<Option<String>, Failed> {
    match record.get(key) {
        None => Ok(None),
        Some(Json::Str(text)) => Ok(Some(text.clone())),
        Some(_) => Err(Failed::Bad(format!("stated machine: {key} is not a text"))),
    }
}

/// The positive whole number member `key` of a stated record, absent when the record does not state it.
///
/// # Errors
/// Refuses a member that is no positive integer.
pub fn stated_size(record: &Json, key: &str) -> Result<Option<i64>, Failed> {
    match record.get(key) {
        None => Ok(None),
        Some(value) => {
            value.int().filter(|n| *n > 0).map(Some).ok_or_else(|| {
                Failed::Bad(format!("stated machine: {key} is not a positive integer"))
            })
        }
    }
}

/// The facts answer of the backend for a compiler identity, from the library's compiled cards, the backend's probe and the machine
/// the caller states: the JSON of the contract's `machine` record. A card that does not match its schema and an identity that is
/// not well formed are refused with the reason.
///
/// # Errors
/// Refuses what the cards or the identity cannot answer.
pub fn answer<B: Backend>(
    backend: &B,
    compiler: &str,
    probe: &B::Probe,
    stated: &B::Stated,
) -> Result<String, Failed> {
    answer_over(
        &CardSet::new(backend.documents()),
        backend,
        compiler,
        probe,
        stated,
    )
}

/// The facts answer of the backend as `answer` makes it, over the documents of `cards` in place of the library's own: the way a test
/// gives a backend a document of another content.
///
/// # Errors
/// Refuses what the cards or the identity cannot answer.
pub fn answer_over<B: Backend>(
    cards: &CardSet,
    backend: &B,
    compiler: &str,
    probe: &B::Probe,
    stated: &B::Stated,
) -> Result<String, Failed> {
    let mut machine = backend.machine(cards, compiler, probe, stated)?;
    let Json::Obj(members) = &mut machine else {
        return Err(Failed::Card("the machine record is not an object".into()));
    };
    let writer = backend
        .writer()
        .facts()
        .map_err(|why| Failed::Card(why.reason))?;
    members.push(("writer".into(), writer));
    Ok(machine.to_text())
}

/// The refusal of a facts question for a target other than the one the backend serves.
pub fn serves<B: Backend>(backend: &B, asked: &str) -> Result<(), Failed> {
    match asked == backend.target_id() {
        true => Ok(()),
        false => Err(Failed::Bad(unserved(backend, asked).reason)),
    }
}
