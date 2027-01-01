//! Running one tool under the machine guards: an address-space cap and a wall-clock timeout, its output captured.
use crate::refusal::{Done, Kind, Refusal};
use std::collections::HashMap;
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// The wall-clock limit of a version or fact probe, in seconds. It must tolerate a cold filesystem (the first start of a
/// compiler binary is pure I/O), not a slow compiler; an answer is memoised, so it is paid once.
pub const PROBE_SECONDS: u64 = 180;

/// The resource number of the address-space limit: `RLIMIT_AS` of the system.
#[cfg(target_os = "linux")]
const RLIMIT_AS: i32 = 9;
/// The resource number of the address-space limit: `RLIMIT_AS` of the system.
#[cfg(not(target_os = "linux"))]
const RLIMIT_AS: i32 = 5;

/// The `struct rlimit` of POSIX: a soft and a hard limit.
#[repr(C)]
struct Rlimit {
    /// The limit in force.
    soft: u64,
    /// The ceiling the soft limit may be raised to.
    hard: u64,
}

extern "C" {
    /// POSIX `kill(2)`: a negative pid signals the whole process group.
    fn kill(pid: i32, sig: i32) -> i32;
    /// POSIX `getrlimit(2)`.
    fn getrlimit(resource: i32, limit: *mut Rlimit) -> i32;
    /// POSIX `setrlimit(2)`.
    fn setrlimit(resource: i32, limit: *const Rlimit) -> i32;
}

/// What a finished tool left.
#[derive(Debug)]
pub struct Output {
    /// The exit code; `None` when a signal ended it.
    pub code: Option<i32>,
    /// The signal that ended it, when one did.
    pub signal: Option<i32>,
    /// Whether the address-space cap was in force while it ran: a cap that was asked for and could not be set (a system that
    /// cannot cap the address space, a cap above the hard limit) is not one, and nothing may be said to have passed it.
    pub capped: bool,
    /// What it wrote to standard output.
    pub stdout: String,
    /// What it wrote to standard error.
    pub stderr: String,
}

/// Reads `pipe` to its end on its own thread, so a full pipe never stalls the tool.
fn drain<R: Read + Send + 'static>(mut pipe: R) -> thread::JoinHandle<String> {
    thread::spawn(move || {
        let mut bytes = vec![];
        let _ = pipe.read_to_end(&mut bytes);
        String::from_utf8_lossy(&bytes).into_owned()
    })
}

/// The command of `argv` as it starts under `cap_bytes` of address space (0: none): the soft limit is set in the child before it
/// starts, so a failure to set it is the start's own error and is seen here.
fn command_of(
    argv: &[String],
    env: &HashMap<String, String, impl std::hash::BuildHasher>,
    cap_bytes: u64,
) -> Done<Command> {
    let mut command = Command::new(
        argv.first()
            .ok_or_else(|| Refusal::bad("an empty command line"))?,
    );
    command
        .args(&argv[1..])
        .env_clear()
        .envs(env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    if cap_bytes > 0 {
        // SAFETY: the closure runs between fork and exec and calls only `getrlimit` and `setrlimit`, which are async-signal-safe
        // and touch no memory but the two structures on its own stack.
        unsafe {
            command.pre_exec(move || {
                let mut now = Rlimit { soft: 0, hard: 0 };
                if getrlimit(RLIMIT_AS, &raw mut now) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                let cap = Rlimit {
                    soft: cap_bytes,
                    hard: now.hard,
                };
                if setrlimit(RLIMIT_AS, &raw const cap) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    Ok(command)
}

/// Runs `argv` with exactly the variables of `env`, under `cap_bytes` of address space (0: none) and `timeout_seconds` (0: none).
/// The answer's `capped` says whether the cap was in force: where it cannot be set the tool runs without it. A program that cannot
/// be started answers exit code 127, as a shell would. A timeout kills the tool's whole process group (a driver program starts its
/// own stage programs) and refuses by name.
///
/// # Errors
/// Refuses with a [`Refusal`](crate::refusal::Refusal) that names what is wrong with the request or the tool.
pub fn run<S: std::hash::BuildHasher>(
    argv: &[String],
    env: &HashMap<String, String, S>,
    cap_bytes: u64,
    timeout_seconds: u64,
) -> Done<Output> {
    let mut capped = cap_bytes > 0;
    let spawned = match command_of(argv, env, cap_bytes)?.spawn() {
        Err(_) if capped => {
            capped = false;
            command_of(argv, env, 0)?.spawn()
        }
        other => other,
    };
    let mut child = match spawned {
        Ok(child) => child,
        Err(e) => {
            return Ok(Output {
                code: Some(127),
                signal: None,
                capped: false,
                stdout: String::new(),
                stderr: format!("{}: {e}", argv[0]),
            })
        }
    };
    let (out, err) = match (child.stdout.take(), child.stderr.take()) {
        (Some(o), Some(e)) => (drain(o), drain(e)),
        _ => {
            return Err(Refusal::new(
                Kind::Io,
                "a child process has no output pipes",
            ))
        }
    };
    let deadline =
        (timeout_seconds > 0).then(|| Instant::now() + Duration::from_secs(timeout_seconds));
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if deadline.is_some_and(|d| Instant::now() >= d) => {
                stop_group(&mut child);
                return Err(Refusal::new(
                    Kind::TimedOut,
                    format!("{} did not finish within {timeout_seconds} s", argv[0]),
                ));
            }
            Ok(None) => thread::sleep(Duration::from_millis(2)),
            Err(e) => {
                return Err(Refusal::new(
                    Kind::Io,
                    format!("waiting for {}: {e}", argv[0]),
                ))
            }
        }
    };
    let join = |h: thread::JoinHandle<String>| h.join().unwrap_or_default();
    Ok(Output {
        code: status.code(),
        signal: std::os::unix::process::ExitStatusExt::signal(&status),
        capped,
        stdout: join(out),
        stderr: join(err),
    })
}

/// Kills the process group of `child` and reaps it.
fn stop_group(child: &mut std::process::Child) {
    if let Ok(pid) = i32::try_from(child.id()) {
        // SAFETY: `kill` takes two integers and touches no memory; the group was made by `process_group(0)` for this child.
        unsafe {
            kill(-pid, 9);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> HashMap<String, String> {
        HashMap::from([("PATH".to_string(), "/bin:/usr/bin".to_string())])
    }

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|p| (*p).to_string()).collect()
    }

    #[test]
    fn output_and_exit_code_are_captured() {
        let done = run(
            &argv(&["/bin/sh", "-c", "echo out; echo err >&2; exit 3"]),
            &env(),
            0,
            0,
        )
        .unwrap();
        assert_eq!(
            (done.code, done.stdout.trim(), done.stderr.trim()),
            (Some(3), "out", "err")
        );
    }

    #[test]
    fn a_program_that_does_not_exist_answers_127() {
        let done = run(&argv(&["/no/such/tool"]), &env(), 0, 0).unwrap();
        assert_eq!(done.code, Some(127));
    }

    #[test]
    fn a_tool_over_its_time_is_refused_by_name() {
        let refused = run(&argv(&["/bin/sh", "-c", "sleep 30"]), &env(), 0, 1).unwrap_err();
        assert_eq!(refused.kind, Kind::TimedOut);
    }

    /// Oracle: the shell's own report of the limit it runs under, `ulimit -v` (a number of KiB, or `unlimited`).
    #[test]
    fn a_run_says_it_was_capped_exactly_when_the_tool_ran_under_the_cap() {
        let done = run(&argv(&["/bin/sh", "-c", "ulimit -v"]), &env(), 1 << 40, 0).unwrap();
        let limit = done.stdout.trim();
        assert_eq!(done.capped, limit != "unlimited", "ulimit -v said {limit}");
        let free = run(&argv(&["/bin/sh", "-c", "ulimit -v"]), &env(), 0, 0).unwrap();
        assert!(!free.capped);
    }

    #[test]
    fn a_tool_ended_by_a_signal_states_the_signal() {
        let done = run(
            &argv(&["/bin/sh", "-c", "kill -SEGV $$"]),
            &env(),
            1 << 40,
            0,
        )
        .unwrap();
        assert_eq!((done.code, done.signal), (None, Some(11)));
    }
}
