//! The raise of the library: C++ kernel bodies are raised into the IR with the compiler, the trace headers and the recording
//! archive the library itself holds. The caller states only what the author's build states (the entry file, the kernels, the roots,
//! the include folders, the definitions, the language standard, response files and the output folder). The raised IR names no
//! target, so this one library raises for every backend.
use aerie_lowering::tool::{parse, refuse, text};
use aether_contract::json::Json;
use aether_raise::pipeline::{run, Document};
use aether_raise::request::{from_build, Author, Library};
use aether_raise::RaiseError;
use codec::json::J;
use std::path::{Path, PathBuf};
use toolkit::{wire, Kind, Toolkit};

/// The members of the request, by what each states.
const MEMBERS: [&str; 8] = [
    "entry",
    "kernels",
    "roots",
    "include",
    "define",
    "std",
    "response_files",
    "out",
];
/// The link arguments the recording archive needs beyond the C++ runtime on a system that does not fold them into it.
#[cfg(not(target_os = "macos"))]
const ARCHIVE_LINK: [&str; 3] = ["-lpthread", "-ldl", "-lm"];
/// The recording archive needs nothing beyond the C++ runtime here.
#[cfg(target_os = "macos")]
const ARCHIVE_LINK: [&str; 0] = [];

/// The refusal of a step of the raise, as the driver words it: a request it cannot read is a bad request, a later step failed.
fn failed(error: &RaiseError) -> toolkit::Refusal {
    let kind = if error.step == "request" {
        Kind::BadRequest
    } else {
        Kind::ToolFailed
    };
    toolkit::Refusal::new(kind, format!("{}: {}", error.step, error.message))
}

/// The strings of the array member `key` of `record`; a member that is not an array of strings is refused by name.
fn strings(record: &Json, key: &str) -> Result<Vec<String>, toolkit::Refusal> {
    let Some(member) = record.get(key) else {
        return Ok(vec![]);
    };
    let Json::Arr(items) = member else {
        return Err(refuse(format!("{key} must be a list of texts")));
    };
    items
        .iter()
        .map(|item| {
            item.str()
                .map(str::to_string)
                .ok_or_else(|| refuse(format!("{key} must be a list of texts")))
        })
        .collect()
}

/// The paths of the array member `key` of `record`.
fn paths(record: &Json, key: &str) -> Result<Vec<PathBuf>, toolkit::Refusal> {
    Ok(strings(record, key)?
        .into_iter()
        .map(PathBuf::from)
        .collect())
}

/// The author's build `request` states, after refusing a member that is not one of [`MEMBERS`].
fn author(request: &Json) -> Result<Author, toolkit::Refusal> {
    let Json::Obj(members) = request else {
        return Err(refuse("the request must be a JSON object"));
    };
    if let Some((key, _)) = members
        .iter()
        .find(|(key, _)| !MEMBERS.contains(&key.as_str()))
    {
        return Err(refuse(format!(
            "the member {key:?} is not one of: {}",
            MEMBERS.join(", ")
        )));
    }
    Ok(Author {
        entry: text(request, "entry").map(PathBuf::from),
        roots: paths(request, "roots")?,
        includes: paths(request, "include")?,
        defines: strings(request, "define")?,
        std: text(request, "std").map(str::to_string),
    })
}

/// The answer: per kernel, in the order asked, its name, its IR document and its plane report, and the project files the
/// translation unit read.
fn answer(documents: &[Document], project: &[PathBuf]) -> String {
    let kernels = documents
        .iter()
        .map(|document| {
            wire::obj(vec![
                ("name", wire::s(&document.kernel)),
                ("ir", wire::s(&document.ir)),
                ("planes", wire::s(&document.planes)),
            ])
        })
        .collect();
    let files = project
        .iter()
        .map(|file| wire::s(&file.display().to_string()))
        .collect();
    wire::render(&wire::obj(vec![
        ("kernels", J::Arr(kernels)),
        ("project", J::Arr(files)),
    ]))
}

/// Raises the kernels `request` names (JSON with the members of [`MEMBERS`]; `out` is required and is where the raise works and
/// where the embedded trees are written) with the compiler the tool table of `toolkit` calls `compiler` (its name in the table), and answers
/// `{"kernels": [{"name", "ir", "planes"}, ...], "project": [files]}`: `project` lists the files under the roots and the include
/// folders that the translation unit read, absolute and sorted.
///
/// # Errors
/// Refuses a request that is not JSON, names a member outside the author's, or states a response file that names what the library
/// supplies; a machine without the compiler; and the first step of the raise that fails.
pub fn raise(toolkit: &Toolkit, compiler: &str, request: &str) -> Result<String, toolkit::Refusal> {
    let asked = parse("the raise request", request)?;
    let author = author(&asked)?;
    let out = text(&asked, "out")
        .ok_or_else(|| refuse("the request needs out: the folder the raise works in"))?;
    let out = Path::new(out);
    std::fs::create_dir_all(out).map_err(|why| toolkit::Refusal::io("cannot create", out, &why))?;
    let library = Library {
        kernels: strings(&asked, "kernels")?,
        cxx: toolkit.tool_path(compiler)?,
        trace_include: toolkit.serve_tree("aether", out)?,
        ir: toolkit.serve_tree("ir", out)?,
        link: ARCHIVE_LINK.map(String::from).to_vec(),
        depfile: None,
        out: out.into(),
        keep: false,
    };
    let raised = from_build(&paths(&asked, "response_files")?, &author, library)
        .and_then(|request| run(&request))
        .map_err(|error| failed(&error))?;
    Ok(answer(&raised.documents, &raised.project_files))
}

#[cfg(test)]
mod tests {
    //! The parts of the raise that need no compiler.
    use super::*;

    /// Oracle: the member order and quoting of the reply as the contract states them.
    #[test]
    fn the_answer_lists_the_project_files_after_the_kernels() {
        let document = Document {
            kernel: "a::k".into(),
            ir: "ir".into(),
            planes: "planes".into(),
        };
        let files = [PathBuf::from("/p/a.h"), PathBuf::from("/p/b.h")];
        let text = answer(&[document], &files);
        assert!(
            text.ends_with(r#""project":["/p/a.h","/p/b.h"]}"#),
            "{text}"
        );
    }
}
