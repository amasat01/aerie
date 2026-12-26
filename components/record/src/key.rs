//! The name of a stored build: a SHA-256 over every input of the build. Every input a build reads (its defines, options,
//! kind, settings and derivative) is a member of a request, so the requests, the dumps of the kernels and each step's library
//! identity and machine key name the build whole; a caller composes nothing.
use crate::json::{emit, quote};
use crate::refusal::{not_json, Refusal};
use codec::json::{parse, J};

/// The first term of every key: the name of the key's rule, which a change of the rule changes.
const RULE: &str = "aerie-build/1";

/// What one step of a build adds to its key: the identity of its library and the key of its machine, both handed on unread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The identity of the step's library.
    pub identity: String,
    /// The key of the machine answer of the step.
    pub machine_key: String,
}

/// The inputs of a build's key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildInputs {
    /// One per step of the plan, in step order.
    pub steps: Vec<Step>,
    /// The request texts, in the order lowered.
    pub requests: Vec<String>,
    /// The kernels' dump texts, in the order lowered.
    pub dumps: Vec<String>,
}

/// The key of the build whose inputs `inputs` (`{"steps": [{"identity", "machine_key"}], "requests": [text], "dumps":
/// [text]}`) states: 64 lowercase hex digits. The order the members are written in does not move it.
///
/// # Errors
/// As [`BuildInputs::from_json`].
pub fn key(inputs: &str) -> Result<String, Refusal> {
    Ok(BuildInputs::from_json(inputs)?.key())
}

/// The answer of the key's door entry: `{"key": <the key>}`.
///
/// # Errors
/// As [`BuildInputs::from_json`].
pub fn answer(inputs: &str) -> Result<String, Refusal> {
    Ok(emit(&J::Obj(
        vec![("key".into(), J::Str(key(inputs)?.into()))].into(),
    )))
}

impl BuildInputs {
    /// The key: SHA-256 over the rule's name and, for each list in turn, its name, its count and each of its texts, every
    /// term followed by a NUL. The counts keep a text from moving between lists, or a step from vanishing, under one key.
    #[must_use]
    pub fn key(&self) -> String {
        let mut terms = vec![
            RULE.to_string(),
            "steps".into(),
            self.steps.len().to_string(),
        ];
        for step in &self.steps {
            terms.push(step.identity.clone());
            terms.push(step.machine_key.clone());
        }
        for (name, texts) in [("requests", &self.requests), ("dumps", &self.dumps)] {
            terms.push(name.into());
            terms.push(texts.len().to_string());
            terms.extend(texts.iter().cloned());
        }
        let mut bytes = vec![];
        for term in terms {
            bytes.extend_from_slice(term.as_bytes());
            bytes.push(0);
        }
        codec::sha256::hex(&bytes)
    }

    /// The inputs as JSON text, members in the order the rule names them.
    #[must_use]
    pub fn to_json(&self) -> String {
        let texts =
            |items: &[String]| J::Arr(items.iter().map(|t| J::Str(t.clone().into())).collect());
        let steps = self
            .steps
            .iter()
            .map(|s| {
                J::Obj(
                    vec![
                        ("identity".into(), J::Str(s.identity.clone().into())),
                        ("machine_key".into(), J::Str(s.machine_key.clone().into())),
                    ]
                    .into(),
                )
            })
            .collect();
        emit(&J::Obj(
            vec![
                ("steps".into(), J::Arr(steps)),
                ("requests".into(), texts(&self.requests)),
                ("dumps".into(), texts(&self.dumps)),
            ]
            .into(),
        ))
    }

    /// The inputs `text` states, its members in any order.
    ///
    /// # Errors
    /// A sentence naming the member: unknown, absent, not a text, or a text holding a NUL byte (the key's separator).
    pub fn from_json(text: &str) -> Result<BuildInputs, Refusal> {
        let value = parse(text).map_err(|why| not_json("build key's inputs", &why))?;
        let whose = "the build key's inputs";
        crate::json::once(&value, whose)?;
        closed(&value, &["steps", "requests", "dumps"], whose)?;
        let list = |name: &str| match value.get(name) {
            Some(J::Arr(items)) => Ok(items.clone()),
            _ => Err(Refusal::bad_request(format!("{whose} state no {name}"))),
        };
        let mut steps = vec![];
        for (at, step) in list("steps")?.iter().enumerate() {
            let place = format!("step {at} of {whose}");
            closed(step, &["identity", "machine_key"], &place)?;
            let member = |name: &str| {
                let found = step
                    .get(name)
                    .ok_or_else(|| Refusal::bad_request(format!("{place} states no {name}")))?;
                term(found, &format!("the {name} of {place}"))
            };
            steps.push(Step {
                identity: member("identity")?,
                machine_key: member("machine_key")?,
            });
        }
        let texts = |name: &str, one: &str| -> Result<Vec<String>, Refusal> {
            list(name)?
                .iter()
                .enumerate()
                .map(|(at, t)| term(t, &format!("{one} {at} of {whose}")))
                .collect()
        };
        Ok(BuildInputs {
            steps,
            requests: texts("requests", "request")?,
            dumps: texts("dumps", "dump")?,
        })
    }
}

/// Refuses a member of the object `value` outside `members`, naming `whose` it is.
fn closed(value: &J, members: &[&str], whose: &str) -> Result<(), Refusal> {
    let J::Obj(pairs) = value else {
        return Err(Refusal::bad_request(format!(
            "{whose} are not a JSON object"
        )));
    };
    match pairs.iter().find(|(name, _)| !members.contains(&&**name)) {
        Some((name, _)) => Err(Refusal::bad_request(format!(
            "{} is not a member of {whose}",
            quote(name)
        ))),
        None => Ok(()),
    }
}

/// The text of one term of the key, which holds no NUL byte.
fn term(value: &J, what: &str) -> Result<String, Refusal> {
    let text = value
        .str()
        .ok_or_else(|| Refusal::bad_request(format!("{what} is not a text")))?;
    if text.contains('\0') {
        return Err(Refusal::bad_request(format!(
            "{what} holds a NUL byte, which separates the key's terms"
        )));
    }
    Ok(text.to_string())
}
