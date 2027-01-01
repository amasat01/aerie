//! The fakes the tool-side tests share: a store root of their own and an
//! executable script standing for a tool.

use std::path::PathBuf;

/// A fresh store root for one test.
pub fn store(test: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("aerie_tool_side_{}_{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    root
}

/// Writes the executable script `body` at `path`, through a child process.
pub fn script(path: &std::path::Path, body: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // A child writes the file: this process, whose sibling test threads fork tools, never holds a write handle to an
    // executable. A fork made while such a handle is open keeps it until its own exec, and running the script meanwhile
    // fails with "text file busy" on Linux.
    let mut writer = std::process::Command::new("sh")
        .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
        .arg(path)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    std::io::Write::write_all(&mut writer.stdin.take().unwrap(), body.as_bytes()).unwrap();
    assert!(
        writer.wait().unwrap().success(),
        "writing {} failed",
        path.display()
    );
}
