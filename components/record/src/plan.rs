//! The plan of a build over the roster: which backend lowers each target, which step leads and which follow it, which
//! targets are built alone, which backend links and which one's runtime loads. The roster's rows state each library's role
//! (`cut`: leads or follows; `entry`: host, device or source); nothing else decides.
use crate::json::{emit, quote};
use crate::refusal::{not_json, Refusal};
use codec::json::{parse, J};

/// One step of the plan: a target lowered by its backend, with the targets of the other steps and the leader it follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The target id of the step.
    pub target: String,
    /// The machine name of the backend that serves it: the stem of its files.
    pub aerie: String,
    /// The same backend as a user reads it.
    pub backend: String,
    /// The target ids of the other steps, in step order.
    pub companions: Vec<String>,
    /// The leader's target id, when the step follows a leader.
    pub follows: Option<String>,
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
    /// The steps, the leader first, the others in the order asked.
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
    /// Whether the row leads.
    leads: bool,
    /// How its code is entered.
    entry: Entry,
}

/// The plan of `targets` (a JSON list of target ids) over `roster` (the roster as the manifest component answers it),
/// as JSON text.
///
/// # Errors
/// A sentence naming the targets: two rows that lead, two steps that enter on the host, a target no backend serves, a row
/// without its role, a list that is not one of distinct ids.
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
        let leads = match member("cut")? {
            "leads" => true,
            "follows" => false,
            other => {
                return Err(Refusal::bad_request(format!(
                    "{whose} states cut {}; a row leads or follows",
                    quote(other)
                )))
            }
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
            leads,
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

impl Plan {
    /// The plan of the asked `rows`, in the order asked.
    fn of(rows: &[Row]) -> Result<Plan, Refusal> {
        let (alone, stepped): (Vec<&Row>, Vec<&Row>) =
            rows.iter().partition(|r| r.entry == Entry::Source);
        let leaders: Vec<&&Row> = stepped.iter().filter(|r| r.leads).collect();
        if let [first, second, ..] = leaders[..] {
            return Err(two(first, second, "lead; one step of a build leads"));
        }
        let leader = leaders.first().copied();
        let hosts: Vec<&&Row> = stepped.iter().filter(|r| r.entry == Entry::Host).collect();
        if let [first, second, ..] = hosts[..] {
            return Err(two(
                first,
                second,
                "enter on the host; one step of a build does",
            ));
        }
        let mut order: Vec<&Row> = leader.into_iter().copied().collect();
        order.extend(stepped.iter().filter(|r| !r.leads));
        if !alone.is_empty() && order.is_empty() {
            let steps = alone
                .iter()
                .map(|row| Step {
                    target: row.target.clone(),
                    aerie: row.aerie.clone(),
                    backend: row.backend.clone(),
                    companions: vec![],
                    follows: None,
                })
                .collect();
            return Ok(Plan {
                steps,
                linker: alone[0].aerie.clone(),
                linker_backend: alone[0].backend.clone(),
                loads: None,
                loads_backend: None,
                alone: vec![],
                stored: false,
            });
        }
        let steps = order
            .iter()
            .map(|row| Step {
                target: row.target.clone(),
                aerie: row.aerie.clone(),
                backend: row.backend.clone(),
                companions: order
                    .iter()
                    .filter(|o| o.target != row.target)
                    .map(|o| o.target.clone())
                    .collect(),
                follows: leader
                    .filter(|l| l.target != row.target)
                    .map(|l| l.target.clone()),
            })
            .collect::<Vec<_>>();
        let runtime_row = hosts.first().copied().or(order.first());
        let loads = runtime_row.map(|r| r.aerie.clone());
        let loads_backend = runtime_row.map(|r| r.backend.clone());
        let linker = loads.clone().unwrap_or_default();
        let linker_backend = loads_backend.clone().unwrap_or_default();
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
            linker,
            linker_backend,
            loads,
            loads_backend,
            alone,
            stored: true,
        })
    }

    /// The plan as JSON text: `{"steps": [{"target", "aerie", "backend", "companions", "follows"}], "linker",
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
                        (
                            "companions".into(),
                            J::Arr(s.companions.iter().map(|c| text(c)).collect()),
                        ),
                        ("follows".into(), s.follows.as_deref().map_or(J::Null, text)),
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

    /// The plan `text` states, as [`Plan::to_json`] writes it.
    ///
    /// # Errors
    /// A sentence naming the member that is absent or of another kind.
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
        let mut steps = vec![];
        for s in list(&value, "steps")?.iter() {
            let companions = list(s, "companions")?
                .iter()
                .map(|c| c.str().map(str::to_string).ok_or_else(|| bad("companions")))
                .collect::<Result<_, _>>()?;
            steps.push(Step {
                target: text_at(s, "target")?,
                aerie: text_at(s, "aerie")?,
                backend: text_at(s, "backend")?,
                companions,
                follows: maybe_at(s, "follows")?,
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
