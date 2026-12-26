//! The key of a stored build: it moves with every byte of every input it names, and it does not move with the order the
//! members of its inputs were written in.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use aerie_record::json::emit;
use aerie_record::key::{key, BuildInputs, Step};
use aerie_record::refusal::Kind;
use codec::json::J;

/// Inputs of two steps, two requests and a dump, each text distinct.
fn inputs() -> BuildInputs {
    BuildInputs {
        steps: vec![
            Step {
                identity: "a1".repeat(32),
                machine_key: "m-one".into(),
            },
            Step {
                identity: "b2".repeat(32),
                machine_key: "m-two".into(),
            },
        ],
        requests: vec![
            r#"{"name":"k","build":{"defines":["-DX=1"]}}"#.into(),
            r#"{"name":"k2"}"#.into(),
        ],
        dumps: vec!["(module k (op add))".into()],
    }
}

/// The key of `inputs`.
fn key_of(inputs: &BuildInputs) -> String {
    key(&inputs.to_json()).unwrap()
}

/// Every text of `inputs` the key names: each step's identity and machine key, the requests, the dumps.
fn texts(inputs: &mut BuildInputs) -> Vec<&mut String> {
    let mut all = vec![];
    for step in &mut inputs.steps {
        all.push(&mut step.identity);
        all.push(&mut step.machine_key);
    }
    all.extend(inputs.requests.iter_mut());
    all.extend(inputs.dumps.iter_mut());
    all
}

/// `text` with the byte at `at` (an ASCII byte) changed to another ASCII byte.
fn moved(text: &str, at: usize) -> String {
    let mut bytes = text.as_bytes().to_vec();
    bytes[at] = if bytes[at] == b'x' { b'y' } else { b'x' };
    String::from_utf8(bytes).unwrap()
}

#[test]
fn the_key_moves_with_any_byte_of_a_request_a_dump_an_identity_or_a_machine_key() {
    let base = inputs();
    let reference = key_of(&base);
    assert_eq!(reference.len(), 64);
    assert!(reference
        .bytes()
        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    let mut seen = std::collections::HashSet::from([reference.clone()]);
    let mut count = 0;
    let n_texts = texts(&mut base.clone()).len();
    for text in 0..n_texts {
        let len = texts(&mut base.clone())[text].len();
        for at in 0..len {
            let mut changed = base.clone();
            let mut slots = texts(&mut changed);
            let new = moved(slots[text], at);
            *slots[text] = new;
            let other = key_of(&changed);
            assert_ne!(other, reference, "text {text} byte {at}");
            seen.insert(other);
            count += 1;
        }
    }
    assert_eq!(
        seen.len(),
        count + 1,
        "every one-byte change gives its own key"
    );
}

#[test]
fn the_key_moves_when_a_text_moves_between_its_lists_or_a_step_is_dropped() {
    let base = inputs();
    let reference = key_of(&base);
    let mut shifted = base.clone();
    let last = shifted.requests.pop().unwrap();
    shifted.dumps.insert(0, last);
    assert_ne!(key_of(&shifted), reference);
    let mut fewer = base.clone();
    fewer.steps.pop();
    assert_ne!(key_of(&fewer), reference);
    let mut split = base.clone();
    split.requests = vec![format!("{}{}", base.requests[0], base.requests[1])];
    assert_ne!(key_of(&split), reference);
    let mut swapped = base;
    swapped.requests.reverse();
    assert_ne!(key_of(&swapped), reference);
}

#[test]
fn equal_inputs_written_in_another_member_order_give_one_key() {
    let base = inputs();
    let text = base.to_json();
    let strs = |items: &[String]| J::Arr(items.iter().map(|t| J::Str(t.clone().into())).collect());
    let steps = base
        .steps
        .iter()
        .map(|s| {
            J::Obj(
                vec![
                    ("machine_key".into(), J::Str(s.machine_key.clone().into())),
                    ("identity".into(), J::Str(s.identity.clone().into())),
                ]
                .into(),
            )
        })
        .collect();
    let members = vec![
        ("dumps".into(), strs(&base.dumps)),
        ("requests".into(), strs(&base.requests)),
        ("steps".into(), J::Arr(steps)),
    ];
    let reordered = emit(&J::Obj(members.into()));
    assert_ne!(reordered, text);
    assert!(reordered.starts_with(r#"{"dumps":"#), "{reordered}");
    assert!(
        reordered.contains(r#"{"machine_key":"m-one","identity":"#),
        "{reordered}"
    );
    assert_eq!(key(&reordered).unwrap(), key_of(&base));
}

#[test]
fn the_inputs_read_back_what_they_write() {
    let text = inputs().to_json();
    assert_eq!(BuildInputs::from_json(&text).unwrap().to_json(), text);
}

#[test]
fn inputs_outside_the_rule_are_refused_by_name() {
    let refusal = |text: &str| {
        let why = key(text).expect_err("refused");
        assert_eq!(why.kind, Kind::BadRequest);
        why.message
    };
    let text = inputs().to_json();
    assert_eq!(
        refusal(&text.replacen(r#""dumps":"#, r#""seed":1,"dumps":"#, 1)),
        "'seed' is not a member of the build key's inputs"
    );
    assert_eq!(
        refusal(&text.replacen(r#","machine_key":"m-one""#, "", 1)),
        "step 0 of the build key's inputs states no machine_key"
    );
    assert_eq!(
        refusal(r#"{"steps":[],"requests":[]}"#),
        "the build key's inputs state no dumps"
    );
    assert_eq!(
        refusal(r#"{"steps":[],"requests":["a\u0000b"],"dumps":[]}"#),
        "request 0 of the build key's inputs holds a NUL byte, which separates the key's terms"
    );
    assert_eq!(
        refusal(r#"{"steps":[],"requests":[1],"dumps":[]}"#),
        "request 0 of the build key's inputs is not a text"
    );
}

#[test]
fn a_text_equal_to_a_list_name_or_split_elsewhere_gives_another_key() {
    let with = |requests: &[&str], dumps: &[&str]| BuildInputs {
        steps: vec![],
        requests: requests.iter().map(|t| (*t).to_string()).collect(),
        dumps: dumps.iter().map(|t| (*t).to_string()).collect(),
    };
    assert_ne!(
        key_of(&with(&["x", "dumps", "y"], &[])),
        key_of(&with(&["x"], &["y"]))
    );
    assert_ne!(
        key_of(&with(&["ab", "c"], &[])),
        key_of(&with(&["a", "bc"], &[]))
    );
    assert_ne!(
        key_of(&with(&[], &["ab", "c"])),
        key_of(&with(&[], &["a", "bc"]))
    );
}

#[test]
fn the_key_of_known_inputs_is_the_independently_computed_digest() {
    // python3: hashlib.sha256("aerie-build/1\0steps\0" "1\0i\0m\0requests\0" "1\0r\0dumps\0" "1\0d\0".encode()).hexdigest()
    let inputs = r#"{"steps":[{"identity":"i","machine_key":"m"}],"requests":["r"],"dumps":["d"]}"#;
    assert_eq!(
        key(inputs).unwrap(),
        "e9242aef23f18826e57f40c5f2d1e02acf05fd965f1e7873ab7daaacb55481b9"
    );
}

#[test]
fn a_member_stated_twice_in_the_inputs_is_refused_by_name() {
    let twice = r#"{"steps":[],"requests":["a"],"dumps":[],"requests":["b"]}"#;
    assert_eq!(
        key(twice).unwrap_err().message,
        "the member 'requests' is stated twice in the build key's inputs"
    );
    let inner =
        r#"{"steps":[{"identity":"i","machine_key":"m","identity":"j"}],"requests":[],"dumps":[]}"#;
    assert_eq!(
        key(inner).unwrap_err().message,
        "the member 'identity' is stated twice in the build key's inputs"
    );
}
