//! The grammar `gcc_family`, which a tool probe of the table names in its `as`: it tells GCC from the compilers that define its
//! macros too, by the predefined macros of `-dM -E`.
use rcore::json::J;
use toolkit::wire;

/// The grammar as the toolkit registers it: read from the tool's output; no image is read.
pub(crate) fn gcc_family_grammar(macros: &str, _image: &[u8]) -> J {
    gcc_family(macros)
}

/// `{"gcc": bool, "gcc_release": "major.minor" | null}` from the output of `-dM -E`: GCC proper defines `__GNUC__` and not
/// `__clang__`.
fn gcc_family(macros: &str) -> J {
    let value = |name: &str| {
        macros.lines().find_map(|l| {
            let mut w = l.split_whitespace();
            (w.next() == Some("#define") && w.next() == Some(name))
                .then(|| w.next().unwrap_or("").to_string())
        })
    };
    let gcc = value("__GNUC__").is_some() && value("__clang__").is_none();
    let release = value("__GNUC__").filter(|_| gcc).map(|major| {
        format!(
            "{major}.{}",
            value("__GNUC_MINOR__").unwrap_or_else(|| "0".into())
        )
    });
    wire::obj(vec![
        ("gcc", J::Bool(gcc)),
        ("gcc_release", release.map_or(J::Null, |r| wire::s(&r))),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gcc_is_told_from_clang_by_the_predefined_macros() {
        let gcc = gcc_family("#define __GNUC__ 13\n#define __GNUC_MINOR__ 2\n");
        assert_eq!(
            wire::render(&gcc),
            "{\"gcc\":true,\"gcc_release\":\"13.2\"}"
        );
        let clang = gcc_family("#define __GNUC__ 4\n#define __clang__ 1\n");
        assert_eq!(wire::render(&clang), "{\"gcc\":false,\"gcc_release\":null}");
    }

    /// The machine a fake compiler of `name` states: it answers `--version` with `version` and `-dM -E` with `macros`; the answer is the
    /// compiler identity and the stated machine of an `x86_64` host that names the vector math profile, the masked-call witness
    /// having found the flag fixes the compiler.
    fn stated_by(name: &str, version: &str, macros: &str) -> (String, crate::host_state::Stated) {
        let body = format!(
            "#!/bin/sh\ncase \"$1\" in\n--version) printf '%s\\n' '{version}';;\n-dM) printf '%s\\n' '{macros}';;\nesac\n"
        );
        stated_by_script(name, &body)
    }

    /// What the toolkit states for the compiler `name` whose program is the shell text `body`, as `stated_by` states it.
    fn stated_by_script(name: &str, body: &str) -> (String, crate::host_state::Stated) {
        let dir = std::env::temp_dir().join(format!(
            "family-{}-{}",
            std::process::id(),
            name.replace('+', "p")
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let wrote = std::process::Command::new("sh")
            .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
            .arg(&path)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                std::io::Write::write_all(&mut child.stdin.take().unwrap(), body.as_bytes())?;
                child.wait()
            })
            .unwrap();
        assert!(wrote.success());
        let env = toolkit::Env::from_pairs(&[
            ("HAWK_CXX", path.to_str().unwrap()),
            ("PATH", "/bin:/usr/bin"),
        ]);
        let tk = crate::register(toolkit::Toolkit::new(crate::TOOL_TABLE, &[], env).unwrap());
        let answer = tk.machine("{\"key_terms\":[],\"host\":true}").unwrap();
        let found = aether_writers::contract::Contract::parse(&answer)
            .unwrap()
            .0;
        let (identity, record) = crate::unit_build::stated_machine(&found).unwrap();
        let record = aether_writers::contract::Contract::parse(&record)
            .unwrap()
            .0;
        let mut stated = crate::host_state::read_stated(&record).unwrap();
        stated.isa = Some("x86_64".into());
        stated.vector_isa = Some("sse2".into());
        stated.host_profile = Some("native-vector-math".into());
        stated.masked_call_witness = Some("fixed".into());
        std::fs::remove_dir_all(&dir).unwrap();
        (identity, stated)
    }

    /// The host build the cpu card gives for what `stated_by` states, or the reason it refuses.
    fn built_for(name: &str, version: &str, macros: &str) -> Result<String, String> {
        let (identity, stated) = stated_by(name, version, macros);
        built_for_identity(&identity, &stated)
    }

    /// The host build the cpu card gives a machine of the compiler identity `identity` that states `stated`.
    fn built_for_identity(
        identity: &str,
        stated: &crate::host_state::Stated,
    ) -> Result<String, String> {
        let cards = aerie_lowering::facts::CardSet::new(
            &crate::testing::shipped(),
            &[],
            crate::testing::ALL_CARDS,
        );
        let probe = crate::host_state::Probe {
            isa: "x86_64".into(),
            vector_isa: "sse2".into(),
            caches: None,
        };
        crate::host_facts::host_machine(&cards, identity, &probe, stated)
            .map(|machine| machine.to_text())
            .map_err(|why| why.refusal().reason)
    }

    /// Oracle: a machine that finds no compiler is described (the identity the machine states for none) and a compiler whose
    /// macros could not be read is still refused by name.
    #[test]
    fn a_machine_without_a_compiler_is_described_and_one_with_unreadable_macros_is_refused() {
        let (_, found) = stated_by("unreadable-macros", "cc 1.0", "");
        let stated = crate::host_state::Stated {
            gcc: None,
            gcc_release: None,
            host_profile: None,
            masked_call_witness: None,
            ..found
        };
        assert!(built_for_identity(crate::unit_build::NO_COMPILER, &stated).is_ok());
        let refused = built_for_identity("c++ || c++ 1.0 || 0", &stated).unwrap_err();
        assert!(refused.contains("compiler family"), "{refused}");
    }

    /// Oracle: the failing compiler's own words. A compiler whose macros cannot be read is refused with the command of the probe,
    /// what the compiler said and the tool's way out, before the family the machine therefore cannot state.
    #[test]
    fn a_compiler_whose_macros_cannot_be_read_is_refused_with_its_own_complaint_first() {
        let body = "#!/bin/sh\ncase \"$1\" in\n--version) echo 'cc 1.0';;\n*) echo 'error: boom' >&2; exit 1;;\nesac\n";
        let (identity, stated) = stated_by_script("failing-cc", body);
        let refused = built_for_identity(&identity, &stated).unwrap_err();
        let at = |words: &str| {
            refused
                .find(words)
                .unwrap_or_else(|| panic!("{words}: {refused}"))
        };
        let family = at("compiler family");
        for words in [
            "failing-cc -dM -E -x c++ /dev/null",
            "error: boom",
            "set HAWK_CXX",
        ] {
            assert!(at(words) < family, "{words}: {refused}");
        }
    }

    /// Oracle: the predefined macros each compiler states, as the compilers print them: GCC defines `__GNUC__` and not `__clang__`,
    /// clang and Apple's clang (which calls itself `gcc` or `c++` on a path) define both; the card of `x86_64` builds the vector math
    /// profile with GCC alone, and lists GCC 13.0 to 13.3 for the masked-call flag.
    #[test]
    fn the_family_and_release_are_the_macros_of_the_compiler_not_the_words_of_its_version_line() {
        let flag = "-DAETHER_HVM_MASKED=1";
        let debian = built_for(
            "c++",
            "c++ (Debian 12.2.0-14) 12.2.0",
            "#define __GNUC__ 12\n#define __GNUC_MINOR__ 2",
        );
        assert!(
            debian.is_ok_and(|b| !b.contains(flag)),
            "Debian's c++ is GCC 12.2"
        );
        let gcc13 = built_for(
            "g++",
            "g++ (GCC) 13.2.1 20230801",
            "#define __GNUC__ 13\n#define __GNUC_MINOR__ 2",
        );
        assert!(
            gcc13.is_ok_and(|b| b.contains(flag)),
            "GCC 13.2 needs the flag"
        );
        let apple = built_for(
            "gcc",
            "Apple clang version 21.0.0 (clang-2100.0.1)",
            "#define __GNUC__ 4\n#define __clang__ 1",
        );
        assert!(apple.is_err_and(|why| why.contains("needs a GCC compiler")));
        let clang = built_for(
            "clang++",
            "clang version 17.0.6",
            "#define __GNUC__ 4\n#define __clang__ 1",
        );
        assert!(clang.is_err_and(|why| why.contains("needs a GCC compiler")));
    }
}
