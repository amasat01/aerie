//! The build of one C unit: the unit's text is the document the writer made (source, header, report, the report holding the audit the
//! writer ran on its own text and the digests of the text it read), a text its report did not audit is refused, the machine's C
//! compiler checks the source under strict flags, and the three files are published in the store.
use crate::CBackend;
use aerie_lowering::backend::Backend;
use aerie_lowering::facts::Failed;
use aerie_lowering::tool::{facts_for, parse, refuse, text};
use aether_contract::json::Json;
use codec::json::J;
use codec::sha256;
use std::fs;
use std::path::Path;
use toolkit::store::{Built, Store};
use toolkit::{wire, Refusal};

/// The compiler identity and the stated machine a machine answer stands for: the compiler's identity line and the level of the
/// check compile the ask resolved.
pub(crate) fn stated_machine(machine: &Json) -> Result<(String, String), Failed> {
    let stated = machine
        .get("stated")
        .ok_or_else(|| Failed::Bad("the machine answer states nothing".into()))?;
    let identity = match stated
        .get("tools")
        .and_then(|t| t.get("compiler"))
        .and_then(|c| text(c, "identity"))
    {
        Some(found) => found.replace("||", " || "),
        None => "none || no compiler found || none".to_string(),
    };
    let level = stated
        .get("asked")
        .and_then(|a| text(a, "opt_level"))
        .filter(|l| !l.is_empty());
    let record = Json::Obj(
        level
            .map(|l| ("opt_level".to_string(), Json::Str(l.into())))
            .into_iter()
            .collect(),
    );
    Ok((identity, record.to_text()))
}

/// Builds one C unit: `{"name", "text", "machine"}` in; the answer carries `files` (the three file names with their paths in the
/// store), `artifact` (the source's name), `source` (the header's), `format`, `key`, `hit`, `seconds`, `report` and `figures`.
///
/// # Errors
/// Refuses a text that is not the writer's document, a text its report's audit did not read, a source the compiler refuses, and
/// what the tool side refuses.
pub(crate) fn build_unit(req: &Json, machine: &Json, root: &Path) -> Result<String, Refusal> {
    let facts = parse(
        "the facts answer",
        &facts_for(&CBackend, machine).map_err(|f| refuse(String::from(f)))?,
    )?;
    let recipe = facts
        .get("host_build")
        .and_then(|b| b.get("check"))
        .ok_or_else(|| refuse("the facts answer has no host_build"))?;
    let name = text(req, "name").ok_or_else(|| refuse("build: the request has no name"))?;
    let unit = parse(
        "the unit text",
        text(req, "text").ok_or_else(|| refuse("build: the request has no text"))?,
    )?;
    let (source, header) = (
        text(&unit, "c").ok_or_else(|| refuse("build: the unit text has no c"))?,
        text(&unit, "h").ok_or_else(|| refuse("build: the unit text has no h"))?,
    );
    audited(&unit, source, header, name)?;
    clean(source, header, name)?;
    let profile = Profile::of(machine)?;
    profile.check(&unit, name)?;
    let key = text(machine, "key").unwrap_or("");
    let headers = header_dir(root, name, header)?;
    let argv: Vec<String> = recipe
        .arr()
        .iter()
        .filter_map(|w| w.str())
        .map(str::to_string)
        .collect();
    let mut checked = None;
    let mut checks = vec![];
    for (std, words) in check_argvs(&argv)? {
        let check = wire::obj(vec![
            ("name", wire::s(name)),
            ("text", wire::s(source)),
            ("template", wire::strs(&words)),
            ("source_suffix", wire::s(".c")),
            ("output_suffix", wire::s(".o")),
            (
                "places",
                wire::obj(vec![(
                    "header_dir",
                    wire::s(&headers.display().to_string()),
                )]),
            ),
            ("key_terms", wire::strs(&[key, header])),
        ]);
        let answer = wire::parse(
            "the toolkit's answer",
            &CBackend.toolkit()?.build(&wire::render(&check), root)?,
        )?;
        checks.push(check_row(std, &words, &answer));
        checked = match checked {
            None => Some(answer),
            Some(first) => {
                let both = matches!(first.get("hit"), Some(J::Bool(true)))
                    && matches!(answer.get("hit"), Some(J::Bool(true)));
                Some(if both { first } else { answer })
            }
        };
    }
    let checked = checked.ok_or_else(|| refuse("no check compile ran"))?;
    let report = finished_report(&unit, &profile, checks, source, name)?;
    let (c_name, h_name, r_name) = (
        format!("{name}.c"),
        format!("{name}.h"),
        format!("{name}.embedded.json"),
    );
    let slot =
        sha256::hex(format!("c-documents/1\n{key}\n{source}\n{header}\n{report}").as_bytes());
    let entry = Store::new(root).get_or_build(&slot, |scratch| {
        for (file, body) in [
            (&c_name, source),
            (&h_name, header),
            (&r_name, report.as_str()),
        ] {
            fs::write(scratch.join(file), body)
                .map_err(|why| Refusal::bad(format!("{file}: {why}")))?;
        }
        Ok(Built {
            files: vec![c_name.clone(), h_name.clone(), r_name.clone()],
            meta: J::Null,
        })
    })?;
    let hit = entry.hit && matches!(checked.get("hit"), Some(J::Bool(true)));
    let path = |file: &str| wire::s(&entry.path(file).display().to_string());
    Ok(wire::render(&wire::obj(vec![
        ("artifact", wire::s(&c_name)),
        ("source", wire::s(&h_name)),
        ("format", wire::s(CBackend.format())),
        ("key", wire::s(&slot)),
        ("hit", J::Bool(hit)),
        (
            "seconds",
            checked
                .get("report")
                .and_then(|r| r.get("seconds"))
                .cloned()
                .unwrap_or(J::Null),
        ),
        (
            "files",
            wire::obj(vec![
                (c_name.as_str(), path(&c_name)),
                (h_name.as_str(), path(&h_name)),
                (r_name.as_str(), path(&r_name)),
            ]),
        ),
        (
            "figures",
            checked.get("figures").cloned().unwrap_or(J::Null),
        ),
        ("report", checked.get("report").cloned().unwrap_or(J::Null)),
        ("link_recipe", J::Null),
    ])))
}

/// Refuses a text the report's audit did not read: the writer audits its own source and header and its report states the SHA-256
/// of each as written (`audit.sha256.c`, `audit.sha256.h`), so a report that states none, or the digest of another text, is not the
/// audit of this one and cannot stand for it.
fn audited(unit: &Json, source: &str, header: &str, name: &str) -> Result<(), Refusal> {
    let stated = unit
        .get("report")
        .and_then(|r| r.get("audit"))
        .and_then(|a| a.get("sha256"));
    for (file, text) in [("c", source), ("h", header)] {
        let Some(digest) = stated.and_then(|s| s.get(file)).and_then(Json::str) else {
            return Err(refuse(format!("{name}: the report states no digest of the {file} text its audit read; build the text the C writer wrote, with the report it wrote for it")));
        };
        if digest != sha256::hex(text.as_bytes()) {
            return Err(refuse(format!("{name}: the {file} text is not the {file} text its audit read (the report states another digest); build the text the C writer wrote, unchanged, with the report it wrote for it")));
        }
    }
    Ok(())
}

/// Refuses a text in which the C writer's audit finds a form it bans. The build reads the audit again on the very text it
/// publishes: the digest a report states is the report's own word, and a text changed together with its digest would carry it.
fn clean(source: &str, header: &str, name: &str) -> Result<(), Refusal> {
    let hits = writer_c::audit::audit(source, header, name);
    if hits.is_empty() {
        return Ok(());
    }
    Err(refuse(format!(
        "{name}: the text holds a form the C writer's audit refuses, so it is not the text the C writer wrote; build that text:\n{}",
        hits.join("\n")
    )))
}

/// The argv of the check compile under each dialect, the card's with its `{std}` place filled: a card that states no such place
/// would make the two checks one command, and the report would still list both.
fn check_argvs(card: &[String]) -> Result<Vec<(&'static str, Vec<String>)>, Refusal> {
    if !card.iter().any(|w| w.contains("{std}")) {
        return Err(refuse(
            "the check compile of the card states no {std} place, so the C99 and the C11 checks would be one command",
        ));
    }
    Ok(["c99", "c11"]
        .into_iter()
        .map(|std| (std, card.iter().map(|w| w.replace("{std}", std)).collect()))
        .collect())
}

/// The folder that holds the unit's header for the check compiles: a slot of the store, published whole and checked on every use,
/// so that a second build of the unit never rewrites a file another build is reading.
fn header_dir(root: &Path, name: &str, header: &str) -> Result<std::path::PathBuf, Refusal> {
    let file = format!("{name}.h");
    let slot = Store::new(root).get_or_build(
        &sha256::hex(format!("c-header/1\n{file}\n{header}").as_bytes()),
        |scratch| {
            fs::write(scratch.join(&file), header)
                .map_err(|why| Refusal::bad(format!("{file}: {why}")))?;
            Ok(Built {
                files: vec![file.clone()],
                meta: J::Null,
            })
        },
    )?;
    Ok(slot.dir)
}

/// One check compile's row of the report: the dialect it ran under, its argv (the paths the tool side fills are left as places, so
/// the same unit gives the same bytes) and the diagnostics it left, which a clean check has none of.
fn check_row(std: &str, argv: &[String], answer: &J) -> Json {
    Json::Obj(vec![
        ("std".into(), Json::Str(std.into())),
        (
            "argv".into(),
            Json::Arr(argv.iter().cloned().map(Json::Str).collect()),
        ),
        (
            "diagnostics".into(),
            Json::Num(diagnostics_of(answer).to_string()),
        ),
    ])
}

/// The lines of complaint the check compile's tool wrote while it succeeded, as the toolkit's answer states them.
fn diagnostics_of(answer: &J) -> u64 {
    answer
        .get("report")
        .and_then(|r| r.get("complaint_lines"))
        .map_or(0, |n| u64::try_from(n.int()).unwrap_or(0))
}

/// The keys of the report, in the order the old embedded report wrote them.
const REPORT_KEYS: [&str; 24] = [
    "kernel",
    "generator",
    "hawk_version",
    "walk_digest",
    "source_digest",
    "scalar_mode",
    "profile",
    "interface",
    "budgets",
    "indices",
    "fp_domain",
    "fp_equality_sites",
    "int_division_sites",
    "int_ub_sites",
    "linalg.status_dropped",
    "literal_specials",
    "libm",
    "helpers",
    "core",
    "core_version",
    "deviations",
    "unsupported_checked",
    "audit",
    "checks",
];

/// The report the writer started (it states the deviations and the audit's verdict of its own text), finished with the profile, the
/// digest of the source and the check compiles' rows, in the order of [`REPORT_KEYS`], as the text of the report file.
fn finished_report(
    unit: &Json,
    profile: &Profile,
    checks: Vec<Json>,
    source: &str,
    name: &str,
) -> Result<String, Refusal> {
    let Some(Json::Obj(started)) = unit.get("report") else {
        return Err(refuse(format!("{name}: the unit text has no report")));
    };
    let mut members = started.clone();
    let mut put = |key: &str, value: Json| members.push((key.to_string(), value));
    put("hawk_version", Json::Str(crate::GENERATOR.into()));
    put("source_digest", Json::Str(sha256::hex(source.as_bytes())));
    put("profile", Json::Str(profile.repr()));
    put(
        "checks",
        Json::Obj(vec![
            ("cc".into(), Json::Arr(checks)),
            (
                "cppcheck".into(),
                Json::Obj(vec![(
                    "skipped".into(),
                    Json::Str("cppcheck is not run by this library".into()),
                )]),
            ),
        ]),
    );
    members.sort_by_key(|(k, _)| {
        REPORT_KEYS
            .iter()
            .position(|w| w == k)
            .unwrap_or(usize::MAX)
    });
    Ok(Json::Obj(members).to_text() + "\n")
}

/// The caps and policies one build runs under: the `profile` option of the ask, each member `null` (no cap) or its value.
struct Profile {
    /// Worst-case loop trips per sample; none are written, so the cap holds.
    max_trips: Option<i64>,
    /// Arithmetic and libm operations per sample.
    max_ops: Option<i64>,
    /// Bytes of the body's locals, an upper bound of the stack the unit's frame needs.
    max_stack_bytes: Option<i64>,
    /// `record` or `refuse` a division or libm call whose operand is not proven in its domain.
    fp_domain: String,
    /// `clamp` or `refuse` a runtime index not proven in range; no runtime index is written.
    index_policy: String,
    /// Whether the MISRA pass of cppcheck is required.
    require_cppcheck: bool,
    /// The dialect the consumer compiles under; both are checked.
    c_std: String,
}

impl Profile {
    /// The profile the machine answer was asked for, with the defaults in place of what it does not state.
    ///
    /// # Errors
    /// Refuses a member that is not in the profile, a cap that is not a non-negative integer, or a policy outside its choices.
    fn of(machine: &Json) -> Result<Self, Refusal> {
        let asked = machine
            .get("stated")
            .and_then(|s| s.get("asked"))
            .and_then(|a| a.get("options"))
            .and_then(|o| o.get("profile"));
        let members: &[(String, Json)] = match asked {
            Some(Json::Obj(members)) => members,
            None | Some(Json::Null) => &[],
            Some(_) => {
                return Err(refuse(
                    "the option profile is an object of caps and policies",
                ))
            }
        };
        let mut profile = Profile {
            max_trips: None,
            max_ops: None,
            max_stack_bytes: None,
            fp_domain: "record".into(),
            index_policy: "clamp".into(),
            require_cppcheck: false,
            c_std: "c99".into(),
        };
        let choice = |key: &str, value: &Json, allowed: &[&str]| -> Result<String, Refusal> {
            match value.str() {
                Some(word) if allowed.contains(&word) => Ok(word.to_string()),
                _ => Err(refuse(format!("profile.{key} is one of {allowed:?}"))),
            }
        };
        let cap = |key: &str, value: &Json| -> Result<Option<i64>, Refusal> {
            match value {
                Json::Null => Ok(None),
                Json::Num(n) => n
                    .parse::<i64>()
                    .ok()
                    .filter(|v| *v >= 0)
                    .map(Some)
                    .ok_or_else(|| {
                        refuse(format!(
                            "profile.{key} is null (no cap) or a non-negative integer"
                        ))
                    }),
                _ => Err(refuse(format!(
                    "profile.{key} is null (no cap) or a non-negative integer"
                ))),
            }
        };
        for (key, value) in members {
            match key.as_str() {
                "max_trips" => profile.max_trips = cap(key, value)?,
                "max_ops" => profile.max_ops = cap(key, value)?,
                "max_stack_bytes" => profile.max_stack_bytes = cap(key, value)?,
                "fp_domain" => profile.fp_domain = choice(key, value, &["record", "refuse"])?,
                "index_policy" => profile.index_policy = choice(key, value, &["clamp", "refuse"])?,
                "c_std" => profile.c_std = choice(key, value, &["c99", "c11"])?,
                "require_cppcheck" => {
                    profile.require_cppcheck = matches!(value, Json::Bool(true));
                }
                other => return Err(refuse(format!("the profile has no member {other:?}"))),
            }
        }
        Ok(profile)
    }

    /// The text the report states the profile as, in the old report's spelling.
    fn repr(&self) -> String {
        let cap = |c: Option<i64>| c.map_or("None".to_string(), |v| v.to_string());
        format!(
            "EmbeddedProfile(max_trips={}, max_ops={}, max_stack_bytes={}, fp_domain='{}', index_policy='{}', require_cppcheck={}, c_std='{}')",
            cap(self.max_trips),
            cap(self.max_ops),
            cap(self.max_stack_bytes),
            self.fp_domain,
            self.index_policy,
            if self.require_cppcheck { "True" } else { "False" },
            self.c_std
        )
    }

    /// Refuses the first cap or policy the writer's report breaks, by name, and a cppcheck pass this machine cannot run.
    fn check(&self, unit: &Json, name: &str) -> Result<(), Refusal> {
        let report = unit.get("report");
        let budgets = report.and_then(|r| r.get("budgets"));
        let number = |path: &[&str]| -> i64 {
            path.iter()
                .fold(budgets, |j, k| j.and_then(|j| j.get(k)))
                .and_then(|n| match n {
                    Json::Num(n) => n.parse().ok(),
                    _ => None,
                })
                .unwrap_or(0)
        };
        if let Some(cap) = self.max_ops {
            let ops: i64 = ["arith32", "arith64", "special32", "special64"]
                .iter()
                .map(|k| number(&["ops", k]))
                .sum();
            if ops > cap {
                return Err(refuse(format!("{name}: budget.ops: {ops} arithmetic and libm operations per sample exceed max_ops={cap}; split the kernel or raise the cap")));
            }
        }
        if let Some(cap) = self.max_stack_bytes {
            let used = number(&["static_bytes", "estimate"]);
            if used > cap {
                return Err(refuse(format!("{name}: budget.stack: {used} bytes of locals exceed max_stack_bytes={cap}; split the kernel or raise the cap")));
            }
        }
        if let Some(cap) = self.max_trips {
            let trips = number(&["max_trips"]);
            if trips > cap {
                return Err(refuse(format!(
                    "{name}: budget.trips: {trips} loop trips per sample exceed max_trips={cap}"
                )));
            }
        }
        if self.index_policy == "refuse" {
            if let Some(Json::Arr(sites)) = report.and_then(|r| r.get("indices")) {
                if let Some(site) = sites
                    .iter()
                    .find(|s| s.get("status").and_then(|v| v.str()) == Some("clamped"))
                {
                    let at = match site.get("node") {
                        Some(Json::Num(n)) => n.clone(),
                        _ => "?".into(),
                    };
                    let kind = site.get("kind").and_then(|o| o.str()).unwrap_or("?");
                    return Err(refuse(format!("{name}: index.unproven: node {at} ({kind}) has an index not provably in range; index with a literal or export with index_policy='clamp'")));
                }
            }
        }
        if self.fp_domain == "refuse" {
            if let Some(Json::Arr(sites)) = report.and_then(|r| r.get("fp_domain")) {
                if let Some(site) = sites
                    .iter()
                    .find(|s| s.get("status").and_then(|v| v.str()) == Some("unknown"))
                {
                    let at = match site.get("node") {
                        Some(Json::Num(n)) => n.clone(),
                        _ => "?".into(),
                    };
                    let op = site.get("op").and_then(|o| o.str()).unwrap_or("?");
                    return Err(refuse(format!("{name}: fp.domain: node {at} ({op}) has an operand not proven in its domain; bound it (abs, a positive offset, clip) or build with fp_domain='record'")));
                }
            }
        }
        if self.require_cppcheck {
            let found = std::env::var_os("PATH").is_some_and(|paths| {
                std::env::split_paths(&paths).any(|dir| dir.join("cppcheck").is_file())
            });
            return Err(refuse(if found {
                format!("{name}: require_cppcheck: the MISRA pass is not wired into this library; build with require_cppcheck=False and run cppcheck with its misra addon over the written .c")
            } else {
                format!("{name}: require_cppcheck: cppcheck is not on this machine; install cppcheck (brew install cppcheck or apt install cppcheck) and run its misra addon over the written .c, or build with require_cppcheck=False")
            }));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_checks_are_the_cards_command_under_each_dialect() {
        let card: Vec<String> = ["{compiler}", "-std={std}", "-c", "{source}"]
            .map(String::from)
            .to_vec();
        let checks = check_argvs(&card).unwrap();
        assert_eq!(
            checks[0],
            (
                "c99",
                vec![
                    "{compiler}".into(),
                    "-std=c99".into(),
                    "-c".into(),
                    "{source}".into()
                ]
            )
        );
        assert_eq!(checks[1].1[1], "-std=c11");
        let fixed: Vec<String> = ["{compiler}", "-std=c99"].map(String::from).to_vec();
        assert!(check_argvs(&fixed)
            .unwrap_err()
            .to_string()
            .contains("{std}"));
    }

    #[test]
    fn a_header_is_published_once_and_a_second_build_leaves_the_file_alone() {
        let root = std::env::temp_dir().join(format!("embedded-header-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let first = header_dir(&root, "u", "int a;").unwrap();
        let file = first.join("u.h");
        let before = fs::metadata(&file).unwrap().modified().unwrap();
        let second = header_dir(&root, "u", "int a;").unwrap();
        assert_eq!(first, second);
        assert_eq!(fs::metadata(&file).unwrap().modified().unwrap(), before);
        assert_eq!(fs::read_to_string(&file).unwrap(), "int a;");
        assert_ne!(header_dir(&root, "u", "int b;").unwrap(), first);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_text_stands_only_with_the_report_that_states_the_digests_of_its_two_files() {
        let unit = |audit: &str| {
            parse(
                "a unit",
                &format!(r#"{{"c": "int a;", "h": "int b;", "report": {{"audit": {audit}}}}}"#),
            )
            .unwrap()
        };
        let (c, h) = (sha256::hex(b"int a;"), sha256::hex(b"int b;"));
        let honest = unit(&format!(
            r#"{{"hits": [], "sha256": {{"c": "{c}", "h": "{h}"}}}}"#
        ));
        assert!(audited(&honest, "int a;", "int b;", "u").is_ok());
        let refused = |unit: &Json, source: &str| {
            audited(unit, source, "int b;", "u")
                .unwrap_err()
                .to_string()
        };
        assert!(refused(&honest, "int a; ").contains("u: the c text is not the c text"));
        let swapped = unit(&format!(r#"{{"sha256": {{"c": "{h}", "h": "{c}"}}}}"#));
        assert!(refused(&swapped, "int a;").contains("u: the c text is not"));
        for bare in [
            r#"{"hits": []}"#,
            "null",
            r#"{"sha256": {}}"#,
            &format!(r#"{{"sha256": {{"c": "{c}"}}}}"#),
            r#"{"sha256": {"c": 1, "h": 2}}"#,
        ] {
            assert!(
                refused(&unit(bare), "int a;").contains("states no digest"),
                "{bare}"
            );
        }
        let none = parse("a unit", r#"{"c": "int a;", "h": "int b;"}"#).unwrap();
        assert!(refused(&none, "int a;").contains("u: the report states no digest of the c text"));
    }

    #[test]
    fn diagnostics_are_the_complaint_lines_the_tool_wrote() {
        let answer = wire::obj(vec![(
            "report",
            wire::obj(vec![("complaint_lines", wire::n(3))]),
        )]);
        assert_eq!(diagnostics_of(&answer), 3);
        assert_eq!(diagnostics_of(&wire::obj(vec![])), 0);
    }
}
