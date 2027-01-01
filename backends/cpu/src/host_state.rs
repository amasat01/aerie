//! What the host's facts start from: the machine the caller states for a build that is not for the machine running, the record
//! the running machine reports (its instruction set and cache sizes) and the probe that asks it.
use aerie_lowering::facts::{stated_closed, stated_size, stated_text, Failed};
use aether_contract::json::Json;
use aether_contract::types::Caches;

/// What the running machine reports: its instruction set (as the arm and x86 cards name it) and its cache sizes.
pub struct Probe {
    /// The instruction set name: `arm64`, `x86_64`, or the platform's own name for any other.
    pub isa: String,
    /// The vector instruction set: `neon`, `sse2`, `avx2` or `avx512`; empty where the probe cannot tell.
    pub vector_isa: String,
    /// The first level data cache and the share of the second level cache one core owns (its size over the cores that share
    /// it), in bytes, when the machine reports both.
    pub caches: Option<Caches>,
}

/// A machine the caller states, for a build that is not for the machine running: every field absent means the probed machine's
/// value (or the card's default). `headers` is required by a host answer.
#[derive(Default)]
pub struct Stated {
    /// The instruction set name.
    pub isa: Option<String>,
    /// The vector instruction set.
    pub vector_isa: Option<String>,
    /// The first and second level data cache sizes.
    pub caches: Option<Caches>,
    /// The host profile asked for, in place of the compiler's default.
    pub host_profile: Option<String>,
    /// Where the headers of a build are: `roots` or `served`.
    pub headers: Option<String>,
    /// The optimisation level of a build (`O0` to `O3`), in place of the default.
    pub opt_level: Option<String>,
    /// Whether the compiler is GCC proper, as its predefined macros say (`__GNUC__` and not `__clang__`); a host build needs it.
    pub gcc: Option<bool>,
    /// The release of a GCC compiler as `major.minor`, as its predefined macros say.
    pub gcc_release: Option<String>,
    /// What the compiler said when its predefined macros could not be read: the command, its complaint and the way out.
    pub family_failed: Option<String>,
    /// What the masked-call witness did on the compiler: `fixed`, `miscompile` or `unrun`; none counts as `unrun`.
    pub masked_call_witness: Option<String>,
}

/// The stated host machine of its JSON record (`isa`, `vector_isa`, `l1d_bytes`, `l2_bytes`, `cache_source`, `host_profile`,
/// `headers`, `opt_level`, `gcc`, `gcc_release`, `family_failed`, `masked_call_witness`, each optional); a key outside these, a value of the wrong kind and a
/// cache record with a part missing are refused by name.
pub fn read_stated(record: &Json) -> Result<Stated, Failed> {
    stated_closed(
        record,
        &[
            "isa",
            "vector_isa",
            "l1d_bytes",
            "l2_bytes",
            "cache_source",
            "host_profile",
            "headers",
            "opt_level",
            "gcc",
            "gcc_release",
            "family_failed",
            "masked_call_witness",
        ],
    )?;
    let caches = match (
        stated_size(record, "l1d_bytes")?,
        stated_size(record, "l2_bytes")?,
        stated_text(record, "cache_source")?,
    ) {
        (None, None, None) => None,
        // the source is the stated record's own word: the writers decide from the sizes and are told nothing of where they came from
        (Some(l1d_bytes), Some(l2_bytes), Some(_)) => Some(Caches {
            l1d_bytes,
            l2_bytes,
        }),
        _ => {
            return Err(Failed::Bad(
                "stated machine: caches need l1d_bytes, l2_bytes and cache_source".into(),
            ))
        }
    };
    Ok(Stated {
        isa: stated_text(record, "isa")?,
        vector_isa: stated_text(record, "vector_isa")?,
        caches,
        host_profile: stated_text(record, "host_profile")?,
        headers: stated_text(record, "headers")?,
        opt_level: stated_text(record, "opt_level")?,
        gcc: match record.get("gcc") {
            None => None,
            Some(Json::Bool(gcc)) => Some(*gcc),
            Some(_) => {
                return Err(Failed::Bad(
                    "stated machine: gcc is not true or false".into(),
                ))
            }
        },
        gcc_release: stated_text(record, "gcc_release")?,
        family_failed: stated_text(record, "family_failed")?,
        masked_call_witness: stated_text(record, "masked_call_witness")?,
    })
}

/// The value of a macOS system setting (a number of one to eight bytes), when it reads.
#[cfg(target_os = "macos")]
fn sysctl_number(name: &str) -> Option<i64> {
    use std::ffi::{c_char, c_int, c_void};
    extern "C" {
        /// The system call that reads a named setting.
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    let name = std::ffi::CString::new(name).ok()?;
    let mut bytes = [0u8; 8];
    let mut len = bytes.len();
    // SAFETY: `bytes` holds `len` bytes, and the name is a NUL-terminated string.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            bytes.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && len > 0).then(|| i64::from_le_bytes(bytes))
}

/// The bytes of a cache one core owns: `bytes` over the count of cores that share it. A count the system does not tell (absent,
/// or not positive) means one core has the cache alone.
#[cfg(any(target_os = "macos", target_os = "linux", test))]
fn per_core(bytes: i64, sharing: Option<i64>) -> i64 {
    bytes / sharing.filter(|cores| *cores > 0).unwrap_or(1)
}

/// The cache sizes of a macOS machine and where they were read: the performance cores' where it has two kinds of core, else the
/// plain ones. The second level is the share one core owns: `l2cachesize` over `cpusperl2`, the cores that share it.
#[cfg(target_os = "macos")]
pub(crate) fn probe_caches() -> Option<(Caches, String)> {
    ["hw.perflevel0.", "hw."].iter().find_map(|prefix| {
        let l1d_bytes = sysctl_number(&format!("{prefix}l1dcachesize"))?;
        let l2_bytes = per_core(
            sysctl_number(&format!("{prefix}l2cachesize"))?,
            sysctl_number(&format!("{prefix}cpusperl2")),
        );
        let source = format!("sysctl {prefix}l1dcachesize, {prefix}l2cachesize/{prefix}cpusperl2");
        (l1d_bytes > 0 && l2_bytes > 0).then_some((
            Caches {
                l1d_bytes,
                l2_bytes,
            },
            source,
        ))
    })
}

/// A Linux cache size field (`32K`, `1024K`, `2M`) in bytes.
#[cfg(any(target_os = "linux", test))]
fn cache_bytes(text: &str) -> Option<i64> {
    let text = text.trim().to_uppercase();
    let scale = match text.chars().last()? {
        'K' => 1024,
        'M' => 1024 * 1024,
        'G' => 1024 * 1024 * 1024,
        _ => 1,
    };
    Some(text.trim_end_matches(['K', 'M', 'G']).parse::<i64>().ok()? * scale)
}

/// The count of processors a sysfs `shared_cpu_list` names (`0-4`, `0,6`, `3`); none for an empty list or one that does not
/// read as ascending ranges and numbers.
#[cfg(any(target_os = "linux", test))]
fn listed_cpus(text: &str) -> Option<i64> {
    let mut count = 0;
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let span = last.trim().parse::<i64>().ok()? - first.trim().parse::<i64>().ok()? + 1;
        count += (span > 0).then_some(span)?;
    }
    (count > 0).then_some(count)
}

/// The sysfs folder of the first processor's caches (Linux).
#[cfg(target_os = "linux")]
const SYSFS_CACHES: &str = "/sys/devices/system/cpu/cpu0/cache";

/// The cache sizes of a Linux machine and where they were read, from the first processor's cache directories: the level 1 data
/// cache and the share of the level 2 cache one core owns (its size over the processors its `shared_cpu_list` names). Written
/// from the kernel's file layout and not run on a Linux machine.
#[cfg(target_os = "linux")]
pub(crate) fn probe_caches() -> Option<(Caches, String)> {
    use std::path::{Path, PathBuf};
    let field = |entry: &Path, name: &str| {
        std::fs::read_to_string(entry.join(name))
            .ok()
            .map(|text| text.trim().to_string())
    };
    let mut entries: Vec<PathBuf> = std::fs::read_dir(SYSFS_CACHES)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("index"))
        })
        .collect();
    entries.sort();
    let mut sizes = [None, None];
    for entry in &entries {
        let level = field(entry, "level")?.parse::<usize>().ok()?;
        let kind = field(entry, "type")?;
        let data = if level == 1 {
            kind == "Data"
        } else {
            kind != "Instruction"
        };
        if (level == 1 || level == 2) && data && sizes[level - 1].is_none() {
            let bytes = cache_bytes(&field(entry, "size")?);
            let sharing = || field(entry, "shared_cpu_list").and_then(|list| listed_cpus(&list));
            sizes[level - 1] = match level {
                2 => bytes.map(|bytes| per_core(bytes, sharing())),
                _ => bytes,
            };
        }
    }
    let [Some(l1d_bytes), Some(l2_bytes)] = sizes else {
        return None;
    };
    (l1d_bytes > 0 && l2_bytes > 0).then_some((
        Caches {
            l1d_bytes,
            l2_bytes,
        },
        SYSFS_CACHES.to_string(),
    ))
}

/// No cache sizes are probed on any other platform.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) fn probe_caches() -> Option<(Caches, String)> {
    None
}

/// Asks the running machine for its instruction set and cache sizes.
#[must_use]
pub fn probe() -> Probe {
    let isa = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        other => other,
    };
    Probe {
        isa: isa.into(),
        vector_isa: probe_vector_isa().into(),
        caches: probe_caches().map(|(caches, _)| caches),
    }
}

/// The widest vector instruction set the running machine has. The x86 branch is written from the feature names and not run on an
/// x86 machine.
fn probe_vector_isa() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    return "neon";
    #[cfg(target_arch = "x86_64")]
    return if is_x86_feature_detected!("avx512f") {
        "avx512"
    } else if is_x86_feature_detected!("avx2") {
        "avx2"
    } else {
        "sse2"
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    return "";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_sizes_read_in_their_units() {
        assert_eq!(
            (cache_bytes("32K"), cache_bytes("2M"), cache_bytes("512")),
            (Some(32768), Some(2 << 20), Some(512))
        );
        assert_eq!(cache_bytes("x"), None);
    }

    /// Oracle: the lists counted by hand. A range counts both ends, a comma list its members, and an empty or descending list
    /// names no count.
    #[test]
    fn a_shared_cpu_list_counts_the_processors_it_names() {
        assert_eq!(listed_cpus("0-4\n"), Some(5));
        assert_eq!(listed_cpus("0,6"), Some(2));
        assert_eq!(listed_cpus("3"), Some(1));
        assert_eq!(listed_cpus(""), None);
        assert_eq!(listed_cpus("4-0"), None);
        assert_eq!(listed_cpus("0-x"), None);
    }

    /// Oracle: the division by hand. A cache five cores share gives each a fifth; a count the system does not tell, or tells as
    /// zero, gives the one core the whole cache.
    #[test]
    fn a_shared_cache_is_divided_by_the_cores_that_share_it() {
        assert_eq!(per_core(16_777_216, Some(5)), 3_355_443);
        assert_eq!(per_core(16_777_216, None), 16_777_216);
        assert_eq!(per_core(16_777_216, Some(0)), 16_777_216);
    }

    /// Oracle: the `sysctl` command's own reading of the performance cores' second-level cache and of the cores that share it. The
    /// probe states the share one core owns.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_probed_second_level_cache_is_the_share_one_core_owns() {
        let read = |key: &str| {
            crate::identity::sysctl(&format!("hw.perflevel0.{key}"))
                .and_then(|text| text.parse::<i64>().ok())
        };
        let Some(bytes) = read("l2cachesize") else {
            return;
        };
        let share = bytes / read("cpusperl2").unwrap_or(1);
        let caches = probe().caches.expect("a macOS machine states its caches");
        assert_eq!(caches.l2_bytes, share);
    }
}
