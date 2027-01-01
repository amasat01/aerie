//! The constants the core owns equal the values the front end imports. The oracle is `tests/data/constants.json`, written by raptor's
//! `rs/support/tests/tools/gen_data_oracle.py` from `raptor.ir`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

use codec::json::{self, J};
use raptor_ir::consts::names;
use std::fs;

/// A recorded oracle file, parsed.
fn oracle(file: &str) -> J {
    let path = format!("{}/tests/data/{file}", env!("CARGO_MANIFEST_DIR"));
    json::parse(&fs::read_to_string(path).unwrap()).unwrap()
}

/// The constants of the oracle the core no longer owns: the accumulate contracts are the fields of an update now, and the
/// correction plane of a keyed accumulate is declared, not named by a suffix.
const REMOVED: [&str; 3] = ["COMPANION_SUFFIX", "KEYED_AUTO", "SCATTER_CONTRACTS"];

/// The members a list of the core gained after the oracle was recorded, by constant, each at the end of its list: the unsigned
/// 64-bit plane dtype of the integer table.
const ADDED: [(&str, &str); 1] = [("INT_PLANE_DTYPES", "uint64")];

#[test]
fn every_constant_the_front_end_imports_equals_the_old_python_value() {
    let all = oracle("constants.json");
    let rows = all.obj();
    assert_eq!(rows.len(), 16);
    for (name, want) in rows.iter().filter(|(name, _)| !REMOVED.contains(&&**name)) {
        let want: Vec<String> = match want {
            J::Str(text) => vec![text.to_string()],
            list => list.strs(),
        };
        let got = names(name).unwrap_or_else(|| panic!("the core owns no list {name}"));
        let mut want = want;
        want.extend(
            ADDED
                .iter()
                .filter(|(of, _)| *of == &**name)
                .map(|(_, member)| member.to_string()),
        );
        assert_eq!(got, want, "{name}");
    }
}

/// Oracle: the old package's sample-sum companion suffix (`SAMPLE_SUM_COMP` of its cells module). The correction plane of a keyed
/// accumulate has no suffix constant: the kernel declares it.
#[test]
fn the_sample_sum_companion_suffix_is_the_only_companion_suffix() {
    assert_eq!(names("SAMPLE_SUM_COMP_SUFFIX"), Some(vec!["_comp"]));
    assert_eq!(names("COMPANION_SUFFIX"), None);
}
