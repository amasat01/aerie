//! What each library's list states of its environment: the sanitizer variable is a word of the cpu library alone, and the names
//! that find the device compiler are a line of the cuda library alone.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use toolkit::inputs::{env_words, parse, Input};

/// The list of backend `id` as the repository states it.
fn list_of(id: &str) -> Vec<Input> {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../backends/{id}/inputs.txt"));
    parse(&std::fs::read_to_string(file).unwrap()).unwrap()
}

#[test]
fn the_sanitizer_variable_moves_the_cpu_words_alone() {
    let words = |id: &str, value: Option<&str>| {
        env_words(&list_of(id), |name| {
            (name == "AERIE_SANITIZE")
                .then(|| value.map(str::to_string))
                .flatten()
        })
    };
    let (off, on) = (words("cpu", None), words("cpu", Some("thread")));
    assert_eq!(off, [("AERIE_SANITIZE".to_string(), String::new())]);
    assert_eq!(on, [("AERIE_SANITIZE".to_string(), "thread".to_string())]);
    for other in ["cuda", "embedded_c"] {
        assert!(words(other, Some("thread")).is_empty(), "{other}");
    }
}

#[test]
fn the_names_that_find_the_device_compiler_are_a_line_of_the_cuda_list_alone() {
    assert!(list_of("cuda").contains(&Input::Env {
        names: ["HAWK_NVCC", "HAWK_DEVICE_COMPILER", "PATH"]
            .map(String::from)
            .to_vec(),
        finds: Some("compiler".into())
    }));
    for other in ["cpu", "embedded_c"] {
        assert!(
            !list_of(other)
                .iter()
                .any(|line| matches!(line, Input::Env { finds: Some(_), .. })),
            "{other}"
        );
    }
}
