//! The plan of a build over the roster: which backend lowers each target (the steps, in target-id order), which targets are
//! built alone, which backend links and which one's runtime loads. Each row's `entry` (host, device or source) decides; a
//! build holds at most one host step and one device step, and no library's step depends on another's.
use crate::json::{emit, quote};
use crate::refusal::{not_json, Refusal};
use codec::json::{parse, J};

/// One step of the plan: a target lowered by its backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The target id of the step.
    pub target: String,
    /// The machine name of the backend that serves it: the stem of its files.
    pub aerie: String,
    /// The same backend as a user reads it.
    pub backend: String,
}

/// A target built alone (its row enters as source): its id and its backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alone {
    /// The target id.
    pub target: String,
    /// The machine name of the backend that serves it.
    pub aerie: String,
    /// The same backend as a user reads it.
    pub backend: String,
}

/// The plan of one build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The steps, in target-id order.
    pub steps: Vec<Step>,
    /// The machine name of the backend that merges, links and publishes.
    pub linker: String,
    /// The same backend as a user reads it.
    pub linker_backend: String,
    /// The machine name of the backend whose runtime loads the build; none for a build of targets built alone.
    pub loads: Option<String>,
    /// The same backend as a user reads it.
    pub loads_backend: Option<String>,
    /// The targets built alone, in the order asked, when the ask mixes them with rows that are linked.
    pub alone: Vec<Alone>,
    /// Whether the build is stored: false for an ask made only of source rows, whose steps no library holds.
    pub stored: bool,
}

/// How a row's code is entered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// Called on the host.
    Host,
    /// Launched on a device.
    Device,
    /// Made as source text and built alone.
    Source,
}

/// The row that serves one asked target.
#[derive(Debug)]
struct Row {
    /// The target id.
    target: String,
    /// The machine name of the backend that serves it.
    aerie: String,
    /// The same backend as a user reads it.
    backend: String,
    /// How its code is entered.
    entry: Entry,
}

/// The plan of `targets` (a JSON list of target ids) over `roster` (the roster as the manifest component answers it),
/// as JSON text.
///
/// # Errors
/// A sentence naming the targets: two steps that enter on the host or on the device, a target no backend serves, a row
/// without its entry, a list that is not one of distinct ids.
pub fn plan(roster: &str, targets: &str) -> Result<String, Refusal> {
    let roster = parse(roster).map_err(|why| not_json("roster", &why))?;
    let asked = asked_ids(targets)?;
    let rows = asked
        .iter()
        .map(|id| row_of(&roster, id))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Plan::of(&rows)?.to_json())
}

/// The distinct target ids of the JSON list `targets`.
fn asked_ids(targets: &str) -> Result<Vec<String>, Refusal> {
    let not_ids = || Refusal::bad_request("the targets are not a JSON list of target ids");
    let J::Arr(items) = parse(targets).map_err(|why| not_json("list of targets", &why))? else {
        return Err(not_ids());
    };
    let mut ids: Vec<String> = vec![];
    for item in items.iter() {
        let id = item.str().ok_or_else(not_ids)?;
        if ids.iter().any(|seen| seen == id) {
            return Err(Refusal::bad_request(format!(
                "target {} is asked twice",
                quote(id)
            )));
        }
        ids.push(id.to_string());
    }
    if ids.is_empty() {
        return Err(Refusal::bad_request("a plan is asked for no target"));
    }
    Ok(ids)
}

/// The row of `roster` that serves target `id`, with its role.
fn row_of(roster: &J, id: &str) -> Result<Row, Refusal> {
    for aerie in roster.get("aeries").map_or(&[][..], J::arr) {
        let name = aerie.get("name").and_then(J::str).unwrap_or_default();
        let Some(row) = aerie
            .get("targets")
            .map_or(&[][..], J::arr)
            .iter()
            .find(|r| r.get("request").and_then(J::str) == Some(id))
        else {
            continue;
        };
        let whose = format!(
            "the row of target {} (served by {})",
            quote(id),
            quote(name)
        );
        let member = |m: &str| {
            row.get(m)
                .and_then(J::str)
                .ok_or_else(|| Refusal::bad_request(format!("{whose} states no {m}")))
        };
        let entry = match member("entry")? {
            "host" => Entry::Host,
            "device" => Entry::Device,
            "source" => Entry::Source,
            other => {
                return Err(Refusal::bad_request(format!(
                    "{whose} states entry {}; a row enters as host, device or source",
                    quote(other)
                )))
            }
        };
        let backend = aerie.get("shown").and_then(J::str).ok_or_else(|| {
            Refusal::bad_request(format!(
                "the manifest of {} states no shown name",
                quote(name)
            ))
        })?;
        return Ok(Row {
            target: id.to_string(),
            aerie: name.to_string(),
            backend: backend.to_string(),
            entry,
        });
    }
    Err(Refusal::bad_request(unserved(roster, id)))
}

/// The served targets as a tuple is spelled in a sentence; `none` for no target.
fn served(words: &[&str]) -> String {
    match words {
        [] => "none".into(),
        [one] => format!("({},)", quote(one)),
        many => format!(
            "({})",
            many.iter().map(|i| quote(i)).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// The sentence for target `id` when no backend of `roster` serves it: the served targets, the folders searched and every
/// folder refused with its reason.
#[must_use]
pub fn unserved(roster: &J, id: &str) -> String {
    let words: Vec<&str> = roster
        .get("aeries")
        .map_or(&[][..], J::arr)
        .iter()
        .flat_map(|aerie| aerie.get("targets").map_or(&[][..], J::arr))
        .filter_map(|row| row.get("request").and_then(J::str))
        .collect();
    let mut why = String::new();
    for (_, reason) in roster.get("refused").map_or(&[][..], J::obj) {
        why.push_str("; refused: ");
        why.push_str(reason.str().unwrap_or_default());
    }
    let searched: Vec<&str> = roster
        .get("searched")
        .map_or(&[][..], J::arr)
        .iter()
        .filter_map(J::str)
        .collect();
    let searched = if searched.is_empty() {
        "no folder".to_string()
    } else {
        searched.join(", ")
    };
    format!(
        "target {} is served by no backend found; the served targets are {} (searched: {searched}){why}",
        quote(id),
        served(&words)
    )
}

/// The refusal of two rows that share a role only one of them may hold.
fn two(first: &Row, second: &Row, role: &str) -> Refusal {
    Refusal::bad_request(format!(
        "the targets {} (served by {}) and {} (served by {}) both {role}",
        quote(&first.target),
        quote(&first.aerie),
        quote(&second.target),
        quote(&second.aerie)
    ))
}

/// The members of a plan record.
const PLAN_MEMBERS: [&str; 7] = [
    "steps",
    "linker",
    "linker_backend",
    "loads",
    "loads_backend",
    "alone",
    "stored",
];
/// The members of a step of a plan.
const STEP_MEMBERS: [&str; 3] = ["target", "aerie", "backend"];

/// Refuses `record` (named `what` in the sentence, `kind` as the record it is) when it states a member outside `members`,
/// naming each such member.
fn closed(record: &J, what: &str, kind: &str, members: &[&str]) -> Result<(), Refusal> {
    let outside: Vec<String> = record
        .obj()
        .iter()
        .filter(|(member, _)| !members.contains(&&**member))
        .map(|(member, _)| quote(member))
        .collect();
    if outside.is_empty() {
        return Ok(());
    }
    let (last, rest) = members.split_last().unwrap_or((&"", &[]));
    Err(Refusal::bad_request(format!(
        "{what} states {}; {kind} states {} and {last}",
        outside.join(", "),
        rest.join(", ")
    )))
}

impl Plan {
    /// The plan of the asked `rows`: the steps in target-id order, the targets built alone in the order asked.
    fn of(rows: &[Row]) -> Result<Plan, Refusal> {
        let (alone, mut stepped): (Vec<&Row>, Vec<&Row>) =
            rows.iter().partition(|r| r.entry == Entry::Source);
        for (entry, role) in [
            (Entry::Host, "enter on the host; one step of a build does"),
            (
                Entry::Device,
                "enter on the device; a build holds one device target",
            ),
        ] {
            let entering: Vec<&&Row> = stepped.iter().filter(|r| r.entry == entry).collect();
            if let [first, second, ..] = entering[..] {
                return Err(two(first, second, role));
            }
        }
        let step = |row: &&Row| Step {
            target: row.target.clone(),
            aerie: row.aerie.clone(),
            backend: row.backend.clone(),
        };
        if stepped.is_empty() {
            let mut steps: Vec<Step> = alone.iter().map(step).collect();
            steps.sort_by(|a, b| a.target.cmp(&b.target));
            return Ok(Plan {
                linker: steps[0].aerie.clone(),
                linker_backend: steps[0].backend.clone(),
                steps,
                loads: None,
                loads_backend: None,
                alone: vec![],
                stored: false,
            });
        }
        stepped.sort_by(|a, b| a.target.cmp(&b.target));
        let steps = stepped.iter().map(step).collect::<Vec<_>>();
        // the host step's runtime loads the build; without one, the step of the lowest target id
        let runtime_row = stepped
            .iter()
            .find(|r| r.entry == Entry::Host)
            .unwrap_or(&stepped[0]);
        let (linker, linker_backend) = (runtime_row.aerie.clone(), runtime_row.backend.clone());
        let alone = alone
            .iter()
            .map(|r| Alone {
                target: r.target.clone(),
                aerie: r.aerie.clone(),
                backend: r.backend.clone(),
            })
            .collect();
        Ok(Plan {
            steps,
            loads: Some(linker.clone()),
            loads_backend: Some(linker_backend.clone()),
            linker,
            linker_backend,
            alone,
            stored: true,
        })
    }

    /// The plan as JSON text: `{"steps": [{"target", "aerie", "backend"}], "linker",
    /// "linker_backend", "loads", "loads_backend", "alone": [{"target", "aerie", "backend"}], "stored"}`: each backend is stated
    /// as its machine name (`aerie`, `linker`, `loads`: what files and symbols are named by) and as the word a user reads
    /// (`backend`, `linker_backend`, `loads_backend`).
    #[must_use]
    pub fn to_json(&self) -> String {
        let text = |t: &str| J::Str(t.to_string().into());
        let steps = self
            .steps
            .iter()
            .map(|s| {
                J::Obj(
                    vec![
                        ("target".into(), text(&s.target)),
                        ("aerie".into(), text(&s.aerie)),
                        ("backend".into(), text(&s.backend)),
                    ]
                    .into(),
                )
            })
            .collect();
        let alone = self
            .alone
            .iter()
            .map(|a| {
                J::Obj(
                    vec![
                        ("target".into(), text(&a.target)),
                        ("aerie".into(), text(&a.aerie)),
                        ("backend".into(), text(&a.backend)),
                    ]
                    .into(),
                )
            })
            .collect();
        emit(&J::Obj(
            vec![
                ("steps".into(), J::Arr(steps)),
                ("linker".into(), text(&self.linker)),
                ("linker_backend".into(), text(&self.linker_backend)),
                ("loads".into(), self.loads.as_deref().map_or(J::Null, text)),
                (
                    "loads_backend".into(),
                    self.loads_backend.as_deref().map_or(J::Null, text),
                ),
                ("alone".into(), J::Arr(alone)),
                ("stored".into(), J::Bool(self.stored)),
            ]
            .into(),
        ))
    }

    /// The plan `text` states, as [`Plan::to_json`] writes it: a closed record.
    ///
    /// # Errors
    /// A sentence naming the member that is absent or of another kind, or the members the record does not hold.
    pub fn from_json(text: &str) -> Result<Plan, Refusal> {
        let value = parse(text).map_err(|why| not_json("plan", &why))?;
        let bad = |what: &str| {
            Refusal::bad_request(format!("the plan's {what} is absent or of another kind"))
        };
        let text_at = |v: &J, m: &str| {
            v.get(m)
                .and_then(J::str)
                .map(str::to_string)
                .ok_or_else(|| bad(m))
        };
        let maybe_at = |v: &J, m: &str| match v.get(m) {
            Some(J::Null) => Ok(None),
            Some(J::Str(s)) => Ok(Some(s.to_string())),
            _ => Err(bad(m)),
        };
        let list = |v: &J, m: &str| match v.get(m) {
            Some(J::Arr(items)) => Ok(items.clone()),
            _ => Err(bad(m)),
        };
        closed(&value, "the plan", "a plan", &PLAN_MEMBERS)?;
        let mut steps = vec![];
        for s in list(&value, "steps")?.iter() {
            closed(s, "a step of the plan", "a step", &STEP_MEMBERS)?;
            steps.push(Step {
                target: text_at(s, "target")?,
                aerie: text_at(s, "aerie")?,
                backend: text_at(s, "backend")?,
            });
        }
        let alone = list(&value, "alone")?
            .iter()
            .map(|a| {
                Ok(Alone {
                    target: text_at(a, "target")?,
                    aerie: text_at(a, "aerie")?,
                    backend: text_at(a, "backend")?,
                })
            })
            .collect::<Result<_, Refusal>>()?;
        Ok(Plan {
            steps,
            linker: text_at(&value, "linker")?,
            linker_backend: text_at(&value, "linker_backend")?,
            loads: maybe_at(&value, "loads")?,
            loads_backend: maybe_at(&value, "loads_backend")?,
            alone,
            stored: match value.get("stored") {
                Some(J::Bool(stored)) => *stored,
                _ => return Err(bad("stored")),
            },
        })
    }
}
