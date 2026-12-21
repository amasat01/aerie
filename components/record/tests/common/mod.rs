//! What the record's tests share: a unit description of a two-stage kernel and fresh folders.
#![allow(dead_code, reason = "each test file uses some of these")]
use aerie_record::description::{Built, Description, TargetEntry};
use codec::json::{parse, J};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A fresh, empty folder under the system's temporary folder, removed with everything in it when dropped.
pub struct Scratch(PathBuf);

impl std::ops::Deref for Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A fresh, empty folder named for `tag`, removed when the returned value is dropped.
pub fn fresh(tag: &str) -> Scratch {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "aerie_record_{tag}_{}_{}",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    Scratch(dir)
}

/// The record of one target before a build: its entry, box, steps table and two facts of both kinds.
pub fn target_entry(entry: &str) -> TargetEntry {
    TargetEntry {
        entry: Some(entry.to_string()),
        thread_box: parse(r#"{"axis":0,"T":128,"stride":1}"#).unwrap(),
        steps_reverse: J::Null,
        facts: parse(r#"{"compiler":"cc 1","image_size":4096}"#).unwrap(),
        block: J::Null,
        team: J::Null,
        plan: J::Null,
        built: None,
    }
}

/// What a build adds to a target's record.
pub fn built() -> Built {
    Built {
        format: "object".into(),
        figures: parse(r#"{"seconds":0.5}"#).unwrap(),
        measured: parse(r#"{"registers":32}"#).unwrap(),
        stated: parse(r#"{"cores":14}"#).unwrap(),
        seconds: parse("0.5").unwrap(),
        complaint: J::Str("k.c:1:5: warning: unused".into()),
    }
}

/// The description of unit `name`, loaded by `loads`, for the target ids `targets`, with kept members of several JSON
/// kinds and, when `stage` is given, a stage whose own description nests under `stages[].description`.
pub fn description(
    name: &str,
    loads: &str,
    targets: &[&str],
    stage: Option<Description>,
) -> Description {
    let mut kept = vec![
        ("exec_access".into(), J::Str("map".into())),
        ("scalar_type".into(), J::Str("float64".into())),
        ("kernel".into(), J::Str(name.to_string().into())),
        (
            "arg_dtypes".into(),
            parse(r#"{"x":"float64","n":"int32"}"#).unwrap(),
        ),
        ("terminated_readonly".into(), J::Bool(true)),
        ("buffers".into(), J::Arr(vec![].into())),
        (
            "launch".into(),
            parse(r#"{"group":1,"block":null}"#).unwrap(),
        ),
        ("gradient_of".into(), parse(r#"{"gx":"x"}"#).unwrap()),
        ("slots".into(), parse(r#"["x","gx","n"]"#).unwrap()),
        ("digest".into(), J::Str("ab".repeat(32).into())),
    ];
    if let Some(stage) = stage {
        let stage = parse(&stage.to_json()).unwrap();
        kept.push((
            "stages".into(),
            J::Arr(
                vec![J::Obj(
                    vec![
                        ("kernel".into(), J::Str(format!("{name}_1").into())),
                        ("description".into(), stage),
                    ]
                    .into(),
                )]
                .into(),
            ),
        ));
    }
    Description {
        kept,
        address_bytes: 4,
        reads_first: vec!["n".into()],
        planes: vec!["gx".into(), "n".into(), "x".into()],
        loads: loads.to_string(),
        targets: targets
            .iter()
            .map(|id| ((*id).to_string(), target_entry(&format!("{name}_entry"))))
            .collect(),
    }
}
