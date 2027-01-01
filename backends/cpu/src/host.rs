//! The facts of the processor the tools run on, read from the system: architecture, the vector instruction set, the sizes of the
//! first two data caches and the digest naming the CPU. [`probe`] is what the library registers under the ask's `host` member.
use crate::identity::{cpuinfo, machine_identity};
use codec::json::J;
use toolkit::refusal::Done;
use toolkit::{wire, ProbeAnswer, ProbeInput};

/// The name the host probe is registered under: the ask's member that calls for it and the member of the machine answer it states.
pub(crate) const SECTION: &str = "host";

/// The host record of the machine answer; it blocks nothing.
///
/// # Errors
/// Never refuses; the type is the probe's.
pub(crate) fn probe(_input: &ProbeInput<'_>) -> Done<ProbeAnswer> {
    Ok(ProbeAnswer {
        facts: facts(),
        blocked: None,
    })
}

/// The stated host record: `os`, `arch`, `target_identity`, `vector_isa` and, when the system tells them,
/// `l1d_cache_bytes`, `l2_cache_bytes` (the share of the second level cache one core owns) and `cache_source`.
fn facts() -> J {
    let mut pairs = vec![
        ("os", wire::s(std::env::consts::OS)),
        ("arch", wire::s(std::env::consts::ARCH)),
        ("target_identity", wire::s(&machine_identity())),
        ("vector_isa", wire::s(vector_isa())),
    ];
    if let Some((l1d, l2, source)) = caches() {
        pairs.extend([
            ("l1d_cache_bytes", wire::n(l1d)),
            ("l2_cache_bytes", wire::n(l2)),
            ("cache_source", wire::s(&source)),
        ]);
    }
    wire::obj(pairs)
}

/// The vector instruction set of the host, the key a card of host flags is read by.
fn vector_isa() -> &'static str {
    if matches!(std::env::consts::ARCH, "aarch64" | "arm64") {
        return "neon";
    }
    let flags = cpuinfo()
        .and_then(|block| {
            block
                .lines()
                .find(|l| l.starts_with("flags"))
                .map(str::to_string)
        })
        .unwrap_or_default();
    let words: Vec<&str> = flags.split_whitespace().collect();
    if words.contains(&"avx512f") {
        "avx512"
    } else if words.contains(&"avx2") {
        "avx2"
    } else {
        "sse2"
    }
}

/// CPU 0's `(l1 data, l2, source)` in bytes, as the host's one cache probe reads them: the second level is the share one core owns.
fn caches() -> Option<(u64, u64, String)> {
    let (caches, source) = crate::host_state::probe_caches()?;
    let bytes = |n: i64| u64::try_from(n).ok();
    Some((bytes(caches.l1d_bytes)?, bytes(caches.l2_bytes)?, source))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: the build's own probe of the machine. The host record of the machine answer states the cache sizes that probe reads.
    #[test]
    fn the_host_record_states_the_caches_the_build_probes() {
        let j = facts();
        let stated = |key: &str| j.get(key).map(J::int);
        let probed = crate::host_state::probe().caches;
        let sizes = stated("l1d_cache_bytes").zip(stated("l2_cache_bytes"));
        assert_eq!(sizes, probed.map(|c| (c.l1d_bytes, c.l2_bytes)));
    }

    #[test]
    fn the_host_record_names_the_machine() {
        let j = facts();
        assert_eq!(j.get("arch").and_then(J::str), Some(std::env::consts::ARCH));
        assert_eq!(
            j.get("target_identity").and_then(J::str).map(str::len),
            Some(16)
        );
    }
}
