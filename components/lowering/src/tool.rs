//! The tool side as a caller that knows nothing of the target uses it: `machine` takes what a build asks (target, options,
//! optimisation level, a cache root), `lower` derives its facts from the machine it is given, `build` and `link` read the library's
//! own build card. No compiler flag, header shape or tool identity crosses the door in either direction; the library states the
//! machine once and every later call carries that answer back as given.
use crate::backend::{unserved, Backend};
use crate::facts::{self, CardSet, Failed};
use crate::lower::unit_meta::image_symbols;
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, Refusal};
use std::path::Path;
use toolkit::Toolkit;

/// The text of the member `key` of `j`.
pub fn text<'a>(j: &'a Json, key: &str) -> Option<&'a str> {
    j.get(key).and_then(Json::str)
}

/// A refusal of the tool side with `reason` as a malformed request.
pub fn refuse(reason: impl Into<String>) -> toolkit::Refusal {
    toolkit::Refusal::bad(reason)
}

/// The parsed JSON of `source`, as a refusal of the tool side when it is not JSON.
pub fn parse(what: &str, source: &str) -> Result<Json, toolkit::Refusal> {
    Contract::parse(source)
        .map(|c| c.0)
        .map_err(|e| refuse(format!("{what} is not JSON: {}", e.reason)))
}

/// The machine the library's tools run on, for a build's ask: `{"target": <the library's target name>, "options": {...},
/// "opt_level": "...", "root": <cache root>?}`. The answer is the toolkit's (`key`, `stated`, `tools_absent`) with the ask echoed in
/// `stated.asked`, so the answer alone says what the build is for. The key covers the library's identity, the level and the options.
///
/// # Errors
/// Refuses an ask that is not JSON, names another target, or states an option the target does not declare.
pub fn machine<B: Backend>(backend: &B, ask: &str) -> Result<String, toolkit::Refusal> {
    let ask = parse("the machine ask", ask)?;
    let wanted = backend.target_id();
    if text(&ask, "target") != Some(wanted) {
        return Err(refuse(
            unserved(backend, text(&ask, "target").unwrap_or("")).reason,
        ));
    }
    if let Some(Json::Obj(stated)) = ask.get("options") {
        if let Some((key, _)) = stated
            .iter()
            .find(|(key, _)| !backend.option_names().contains(&key.as_str()))
        {
            return Err(refuse(format!(
                "the option {key:?} is declared by the target {wanted}: its options are {:?}",
                backend.option_names()
            )));
        }
    }
    let toolkit = backend.toolkit()?;
    let from_env = text(&ask, "opt_level").unwrap_or("").is_empty()
        && toolkit.ask_from_env("opt_level").is_some();
    let (level, options) = effective_ask(
        text(&ask, "opt_level").unwrap_or(""),
        ask.get("options").cloned().unwrap_or(Json::Obj(vec![])),
        toolkit.ask_from_env("opt_level"),
        &backend
            .env_option_asks()
            .iter()
            .map(|(option, ask)| (*option, toolkit.ask_from_env(ask)))
            .collect::<Vec<_>>(),
    );
    let (level, options) = resolved_ask(backend, toolkit, level, options)?;
    known_level(backend, toolkit, &level, from_env)?;
    let level = level.as_str();
    let terms = vec![
        Json::Str(backend.identity().into()),
        Json::Str(format!("opt_level:{level}")),
        Json::Str(format!("options:{}", options.to_text())),
    ];
    let tool_ask = tool_ask(backend, &ask, &options, terms)?;
    let answer = toolkit.machine(&tool_ask.to_text())?;
    let Json::Obj(mut parts) = parse("the toolkit's machine answer", &answer)? else {
        return Err(refuse("the toolkit's machine answer is not an object"));
    };
    let asked = Json::Obj(vec![
        ("opt_level".into(), Json::Str(level.into())),
        ("options".into(), options),
    ]);
    let extras = backend.stated_extras(&asked)?;
    for (name, value) in &mut parts {
        if let (Json::Obj(stated), "stated") = (value, name.as_str()) {
            stated.push(("asked".into(), asked.clone()));
            stated.extend(extras.clone());
        }
    }
    Ok(Json::Obj(parts).to_text())
}

/// Refuses a level the card does not list, by name: the text says where the level came from (the variable, when the ask stated
/// none) and which levels the card knows.
fn known_level<B: Backend>(
    backend: &B,
    toolkit: &Toolkit,
    level: &str,
    from_env: bool,
) -> Result<(), toolkit::Refusal> {
    let cards = CardSet::new(backend.documents());
    let known = backend
        .opt_levels(&cards)
        .map_err(|why| refuse(why.refusal().reason))?;
    if known.iter().any(|k| k == level) {
        return Ok(());
    }
    let source = match toolkit.ask_env_name("opt_level").filter(|_| from_env) {
        Some(variable) => format!("${variable}"),
        None => "the build's opt_level".to_string(),
    };
    Err(refuse(format!(
        "unknown opt level {level:?} (from {source}); the levels are {known:?}"
    )))
}

/// The ask the toolkit answers: the key's `terms` beyond what the machine states, the cache root with the reserved names, and the
/// members the backend adds for the probes it registered.
///
/// # Errors
/// The writer door's refusal of the library's writer record, or a record without its unit's include lines.
pub fn tool_ask<B: Backend>(
    backend: &B,
    ask: &Json,
    options: &Json,
    terms: Vec<Json>,
) -> Result<Json, toolkit::Refusal> {
    let mut members = vec![("key_terms".to_string(), Json::Arr(terms))];
    if let Some(root) = text(ask, "root") {
        members.push(("root".into(), Json::Str(root.into())));
        if backend.reserved_names_from_unit_includes() {
            let writer = backend.writer().facts().map_err(|why| refuse(why.reason))?;
            let prelude = writer
                .get("unit_includes")
                .and_then(Json::str)
                .ok_or_else(|| refuse("the writer record states no unit_includes"))?;
            let record = Json::Obj(vec![("prelude".into(), Json::Str(prelude.into()))]);
            members.push(("reserved_names".into(), record));
        }
    }
    members.extend(backend.machine_ask(options));
    Ok(Json::Obj(members))
}

/// The level and the options of an ask with the defaults the library's documents state put in, so that a build asked for nothing
/// and a build asked for the default are one ask: the key and the `stated.asked` record are made from the result. The level
/// default is the compile document's own; the profile default of a host build is its instruction set card's for the compiler the
/// machine finds, so the machine is asked once for the compiler before the key is made.
fn resolved_ask<B: Backend>(
    backend: &B,
    toolkit: &Toolkit,
    level: String,
    options: Json,
) -> Result<(String, Json), toolkit::Refusal> {
    let cards = CardSet::new(backend.documents());
    let failed = |why: Failed| refuse(why.refusal().reason);
    let level = if level.is_empty() {
        backend.default_opt_level(&cards).map_err(failed)?
    } else {
        level
    };
    let Json::Obj(mut members) = options else {
        return Ok((level, options));
    };
    let added = backend.default_options(&cards, toolkit, &Json::Obj(members.clone()))?;
    members.extend(added);
    Ok((level, in_name_order(Json::Obj(members))))
}

/// The level and the options a machine is stated for: what the ask states, else what the environment says (`env_level`,
/// `env_profile`), else nothing (the card's default). The answer's `stated` and `key` follow the result, so two builds under
/// different variables never share a cache entry. A value that names no level or profile is refused by name where the lowering
/// reads it, as the same ask in the options is.
fn effective_ask(
    level: &str,
    options: Json,
    env_level: Option<String>,
    env_options: &[(&str, Option<String>)],
) -> (String, Json) {
    let level = if level.is_empty() {
        env_level.unwrap_or_default()
    } else {
        level.to_string()
    };
    let options = match options {
        Json::Obj(mut members) => {
            for (name, value) in env_options {
                if let (Some(value), None) = (value, text_in(&members, name)) {
                    members.push(((*name).to_string(), Json::Str(value.clone())));
                }
            }
            Json::Obj(members)
        }
        options => options,
    };
    (level, in_name_order(options))
}

/// `value` with the members of every object in name order, so the same options stated in another order are one ask: the key text
/// and the stated record are made from the result.
pub fn in_name_order(value: Json) -> Json {
    match value {
        Json::Obj(mut members) => {
            members.sort_by(|a, b| a.0.cmp(&b.0));
            Json::Obj(
                members
                    .into_iter()
                    .map(|(name, member)| (name, in_name_order(member)))
                    .collect(),
            )
        }
        Json::Arr(items) => Json::Arr(items.into_iter().map(in_name_order).collect()),
        other => other,
    }
}

/// The text member `key` of an object's members.
pub fn text_in<'a>(members: &'a [(String, Json)], key: &str) -> Option<&'a str> {
    members
        .iter()
        .find(|(name, _)| name == key)
        .and_then(|(_, value)| value.str())
}

/// The facts answer of the library for the target, from a machine answer it gave: the compiler identity, the probe, the stated
/// machine and the header shape are derived here.
///
/// # Errors
/// Refuses a machine answer that states nothing usable, or the facts question the cards cannot answer.
pub fn facts_for<B: Backend>(backend: &B, machine: &Json) -> Result<String, Failed> {
    let cards = CardSet::new(backend.documents());
    let (identity, stated) = backend.stated_machine(&cards, machine)?;
    let record = facts::stated_record(&stated)?;
    facts::answer(
        backend,
        &identity,
        &backend.probe(),
        &backend.read_stated(&record)?,
    )
}

/// The request of a lowering and the library's facts answer for its target, which is no member of the request: the answer is
/// derived from the request's `machine` (the answer of the library's own machine entry, which the request keeps and the answer
/// hands on into the build asks), and the library states in the request what that machine adds.
///
/// # Errors
/// Refuses a request that is not a JSON object or states no `machine`, and a machine answer the facts cannot be derived from.
pub fn with_facts<B: Backend>(backend: &B, request: &str) -> Result<(String, String), Refusal> {
    let mut json = Contract::parse(request)?.0;
    let Json::Obj(parts) = &mut json else {
        return Err(bad("lower: the request is not a JSON object"));
    };
    let machine = parts
        .iter()
        .find(|(k, _)| k == "machine")
        .map(|(_, machine)| machine.clone())
        .ok_or_else(|| {
            bad("lower: the request states no `machine` (the answer of the library's machine)")
        })?;
    let answer = facts_for(backend, &machine).map_err(Failed::refusal)?;
    backend.with_facts_request(&machine, &answer, parts)?;
    Ok((json.to_text(), answer))
}

/// The strings of a JSON list.
pub fn strings(j: Option<&Json>) -> Vec<String> {
    j.map_or(vec![], |l| {
        l.arr()
            .iter()
            .filter_map(|s| s.str().map(str::to_string))
            .collect()
    })
}

/// Builds one unit from the ask the merge made for it: `{"name", "text", "machine", "defines"?}` and the members the merge states
/// besides (`key`, `meta`, `opt_level`, `block`), which the build does not read: `machine` is the text of the library's machine
/// answer, `defines` the list the compile gets. The answer is the toolkit's with what a caller publishes and links from it:
/// `artifact` (the object's file name), `source` (the source's), `format`, `seconds`, `files` (name to path) and `link_recipe`, the
/// opaque instructions the link needs, which the caller hands back untouched in `parts`. The build itself is the backend's
/// ([`Backend::build_unit`]).
///
/// # Errors
/// Refuses an ask without a machine or whose machine is not the text of an answer, a machine for another target, and what the
/// tool side refuses.
pub fn build<B: Backend>(
    backend: &B,
    request: &str,
    root: &Path,
) -> Result<String, toolkit::Refusal> {
    let req = parse("the build request", request)?;
    let machine = text(&req, "machine").ok_or_else(|| {
        refuse("build: the request carries no `machine` (the text of the machine answer)")
    })?;
    let machine = parse("the build request's machine", machine)?;
    if let Some(reason) = text(&machine, "tools_absent") {
        return Err(toolkit::Refusal::new(toolkit::Kind::ToolAbsent, reason));
    }
    backend.build_unit(&req, &machine, root)
}

/// The fact of a host target record that states the sum of the frames of the unit's compiled host functions, which bounds the
/// stack any call path through them takes; the runtime compares it with the stack of the thread that runs the unit.
const HOST_STACK_BYTES: &str = "host_stack_bytes";
/// The fact every host target record states (the scratch each host thread holds for the unit): the records that need a stack.
const HOST_SCRATCH_BYTES: &str = "host_scratch_bytes";

/// One build answer's measurement: the unit and target it compiled and the stack it states.
struct Measured<'a> {
    /// The unit the answer compiled.
    unit: &'a str,
    /// The target it compiled the unit for.
    target: &'a str,
    /// The stack the answer states, in bytes.
    bytes: i64,
}

/// The stack each build answer of `parts` measured: every answer whose `figures` state `stack_bytes`, with its `unit` and
/// `target`. An answer of another kind (a device image) states none and is not one.
///
/// # Errors
/// Refuses a stack that is not a whole number of bytes or is negative, an answer without its unit or target, and two answers for
/// one unit and target.
fn measured_stacks(parts: &Json) -> Result<Vec<Measured<'_>>, toolkit::Refusal> {
    let mut found: Vec<Measured<'_>> = vec![];
    for part in parts.arr() {
        let Some(figure) = part.get("figures").and_then(|f| f.get("stack_bytes")) else {
            continue;
        };
        let (Some(unit), Some(target)) = (text(part, "unit"), text(part, "target")) else {
            return Err(refuse(
                "link: a build answer states a stack and not the unit and target it compiled; link the answers the build gave",
            ));
        };
        let bytes = figure.int().filter(|bytes| *bytes >= 0).ok_or_else(|| {
            refuse(format!(
                "link: the build answer of the unit {unit:?} for the target {target:?} states a stack of {} bytes; a stack is a whole number of bytes, 0 or more",
                figure.to_text()
            ))
        })?;
        if found.iter().any(|m| m.unit == unit && m.target == target) {
            return Err(refuse(format!(
                "link: two build answers state the stack of the unit {unit:?} for the target {target:?}; link one answer per unit and target"
            )));
        }
        found.push(Measured {
            unit,
            target,
            bytes,
        });
    }
    Ok(found)
}

/// The member `key` of the object `j`, to change it.
fn member_mut<'a>(j: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match j {
        Json::Obj(members) => members.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// The merged `answers` of a set (a JSON list) with `host_stack_bytes` written on every host target record of every unit: the
/// `stack_bytes` the build answer of `parts` that compiled that unit for that target measured. A host target record is one that
/// states `host_scratch_bytes`; the facts stay sorted by name. The set's text is written from what this answers, so the fact is
/// inside the library and a stored library read back states it.
///
/// # Errors
/// Refuses answers or parts that are not JSON, a measurement [`measured_stacks`] refuses, a host target record for which no build
/// answer states a stack, and a build answer for a unit or target of which the set holds no host target record.
pub fn with_host_stacks(parts: &str, answers: &str) -> Result<String, toolkit::Refusal> {
    let parts = parse("the parts", parts)?;
    let measured = measured_stacks(&parts)?;
    let mut used = vec![false; measured.len()];
    let mut answers = parse("the answers", answers)?;
    let Json::Arr(list) = &mut answers else {
        return Err(refuse("link: the answers are not a list"));
    };
    for answer in list {
        let Some(Json::Arr(units)) = member_mut(answer, "units") else {
            continue;
        };
        for unit in units {
            let Some(meta) = member_mut(unit, "meta") else {
                continue;
            };
            let name = text(meta, "name").unwrap_or_default().to_string();
            let Some(Json::Arr(records)) = member_mut(meta, "targets") else {
                continue;
            };
            for record in records {
                let key = text(record, "key").unwrap_or_default().to_string();
                let Some(Json::Arr(facts)) = member_mut(record, "facts") else {
                    continue;
                };
                if !facts
                    .iter()
                    .any(|f| text(f, "name") == Some(HOST_SCRATCH_BYTES))
                {
                    continue;
                }
                let Some(at) = measured
                    .iter()
                    .position(|m| m.unit == name && m.target == key)
                else {
                    return Err(refuse(format!(
                        "link: the unit {name:?} has a host target {key:?} and no build answer states its stack; build the unit for that target and link its answer"
                    )));
                };
                used[at] = true;
                let place = facts
                    .partition_point(|f| text(f, "name").unwrap_or_default() < HOST_STACK_BYTES);
                facts.insert(
                    place,
                    Json::Obj(vec![
                        ("name".into(), Json::Str(HOST_STACK_BYTES.into())),
                        ("value".into(), Json::Num(measured[at].bytes.to_string())),
                    ]),
                );
            }
        }
    }
    if let Some(stranger) = measured.iter().zip(&used).find(|(_, used)| !**used) {
        let Measured { unit, target, .. } = stranger.0;
        return Err(refuse(format!(
            "link: a build answer states the stack of the unit {unit:?} for the target {target:?}, which the set holds no host record of; link the answers of this set's units"
        )));
    }
    Ok(answers.to_text())
}

/// Links the library `name` of a set: `parts` are the build answers as given, `set_text` the text of the set. The link is the
/// backend's ([`Backend::link`]).
///
/// # Errors
/// Refuses what the backend's link refuses.
pub fn link<B: Backend>(
    backend: &B,
    parts: &str,
    set_text: &str,
    name: &str,
    root: &Path,
) -> Result<String, toolkit::Refusal> {
    backend.link(parts, set_text, name, root)
}

/// Links the library `name` of a set with the tools of `backend`: `parts` are the build answers as given, `set_text` the text of
/// the set. A part that holds a device image (its `link_recipe` names the `unit` it belongs to) is not linked as an object: the
/// link defines the image under the symbols the unit's meta names, from the embed recipe the part carries. The set is compiled and
/// linked as the first host object's recipe states; a device library links a set with no host object as its first image's recipe
/// states. The answer is the toolkit's `{"library": path, ...}`.
///
/// # Errors
/// Refuses no parts, for a host library no host part, a part without its recipe, and what the tool side refuses.
pub fn link_parts<B: Backend>(
    backend: &B,
    parts: &str,
    set_text: &str,
    name: &str,
    root: &Path,
) -> Result<String, toolkit::Refusal> {
    let parts = parse("the parts", parts)?;
    let (mut listed, mut images, mut embed) = (vec![], vec![], None);
    let (mut host_recipe, mut image_recipe) = (None, None);
    for part in parts.arr() {
        let recipe = part
            .get("link_recipe")
            .ok_or_else(|| refuse("link: a part carries no link_recipe"))?;
        let artifact =
            text(part, "artifact").ok_or_else(|| refuse("link: a part has no artifact"))?;
        let output = part.get("files").and_then(|f| f.get(artifact)).cloned();
        let output = output
            .ok_or_else(|| refuse(format!("link: the part {artifact} lists no such file")))?;
        if let Some(unit) = text(recipe, "unit") {
            let (symbol, size_symbol) = image_symbols(unit);
            images.push(Json::Obj(vec![
                ("image".into(), output),
                ("symbol".into(), Json::Str(symbol)),
                ("size_symbol".into(), Json::Str(size_symbol)),
            ]));
            embed = recipe.get("embed").cloned();
            image_recipe.get_or_insert(recipe);
            continue;
        }
        host_recipe.get_or_insert(recipe);
        let key = part.get("key").cloned().unwrap_or(Json::Null);
        listed.push(Json::Obj(vec![
            ("files".into(), Json::Obj(vec![("output".into(), output)])),
            ("key".into(), key),
        ]));
    }
    // a writer whose every unit is a loadable module of its own links its images alone when no part holds a host object
    let writer = backend.writer().facts().map_err(|why| refuse(why.reason))?;
    let unit_image = writer.get("unit_image") == Some(&Json::Bool(true));
    let images_alone = image_recipe.filter(|_| unit_image);
    let recipe = host_recipe
        .or(images_alone)
        .ok_or_else(|| refuse("link: no part holds a host object"))?;
    let host_compiler = backend
        .host_compiler()
        .ok_or_else(|| refuse("link: this library states no host compiler"))?;
    let machine = text(recipe, "machine").unwrap_or("");
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    let set = Json::Obj(vec![
        ("name".into(), Json::Str(format!("{stem}__set"))),
        ("text".into(), Json::Str(set_text.into())),
        (
            "template".into(),
            recipe.get("compile_set").cloned().unwrap_or(Json::Null),
        ),
        (
            "lists".into(),
            Json::Obj(vec![(
                "{defines}".into(),
                recipe.get("defines").cloned().unwrap_or(Json::Arr(vec![])),
            )]),
        ),
        (
            "key_terms".into(),
            Json::Arr(vec![Json::Str(machine.into())]),
        ),
    ]);
    let request = Json::Obj(vec![
        ("name".into(), Json::Str(name.into())),
        ("parts".into(), Json::Arr(listed)),
        ("images".into(), Json::Arr(images)),
        ("embed".into(), embed.unwrap_or(Json::Null)),
        // a recipe's `{host_compiler}` is the tool this library knows as the machine's host compiler
        (
            "as".into(),
            Json::Obj(vec![(
                "host_compiler".into(),
                Json::Str(host_compiler.into()),
            )]),
        ),
        ("set".into(), set),
        (
            "link".into(),
            recipe.get("link").cloned().unwrap_or(Json::Null),
        ),
        (
            "key_terms".into(),
            Json::Arr(vec![Json::Str(machine.into())]),
        ),
    ]);
    backend.toolkit()?.link(&request.to_text(), root)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(profile: Option<&str>) -> Json {
        Json::Obj(
            profile
                .map(|p| ("profile".to_string(), Json::Str(p.into())))
                .into_iter()
                .collect(),
        )
    }

    fn profile_of(options: &Json) -> Option<String> {
        options.get("profile").and_then(Json::str).map(String::from)
    }

    #[test]
    fn an_option_beats_the_variable_and_the_variable_beats_the_default() {
        let env = |l: &str, p: &str| (Some(l.to_string()), Some(p.to_string()));
        let (env_level, env_profile) = env("O1", "portable");
        // the option wins
        let (level, opts) = effective_ask(
            "O2",
            options(Some("native")),
            env_level.clone(),
            &[("profile", env_profile.clone())],
        );
        assert_eq!(
            (level.as_str(), profile_of(&opts).as_deref()),
            ("O2", Some("native"))
        );
        // the variable decides when the ask states none
        let (level, opts) =
            effective_ask("", options(None), env_level, &[("profile", env_profile)]);
        assert_eq!(
            (level.as_str(), profile_of(&opts).as_deref()),
            ("O1", Some("portable"))
        );
        // with neither, nothing is stated and the card's default stands
        let (level, opts) = effective_ask("", options(None), None, &[("profile", None)]);
        assert_eq!((level.as_str(), profile_of(&opts)), ("", None));
    }

    #[test]
    fn an_option_the_target_does_not_declare_is_refused_by_name() {
        use crate::testing::TestHost;
        let ask = |options: &str| {
            machine(
                &TestHost,
                &format!("{{\"target\":\"host\",\"options\":{options}}}"),
            )
        };
        let why = ask("{\"bogus\":1}").unwrap_err().message;
        assert!(
            why.contains("\"bogus\"") && why.contains("declared by the target host"),
            "{why}"
        );
    }

    #[test]
    fn the_key_terms_of_two_variables_differ() {
        let terms = |level: &str, profile: &str| {
            let (level, opts) = effective_ask(
                "",
                options(None),
                Some(level.into()),
                &[("profile", Some(profile.into()))],
            );
            format!("opt_level:{level}|options:{}", opts.to_text())
        };
        assert_ne!(terms("O1", "native"), terms("O3", "native"));
        assert_ne!(terms("O1", "native"), terms("O1", "portable"));
    }

    /// Oracle: the options of an ask as the key text and the stated record are made from them (`effective_ask`'s result).
    #[test]
    fn the_same_options_in_another_order_are_one_ask_and_a_changed_value_is_another() {
        let ask = |members: &[(&str, &str)]| {
            let options = Json::Obj(
                members
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), Json::Str((*v).into())))
                    .collect(),
            );
            effective_ask("", options, None, &[]).1.to_text()
        };
        let forward = ask(&[("arch", "gen_a"), ("profile", "native")]);
        assert_eq!(forward, ask(&[("profile", "native"), ("arch", "gen_a")]));
        assert_eq!(forward, "{\"arch\":\"gen_a\",\"profile\":\"native\"}");
        assert_ne!(forward, ask(&[("arch", "gen_b"), ("profile", "native")]));
    }
}
