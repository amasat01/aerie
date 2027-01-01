//! The code-generation flags of the device compiler for the served architectures: read by the build script; its tests run in
//! the crate's test target.

/// The `-gencode` flags for the architectures `archs` (compute capabilities as numbers, oldest first): device code for each, and
/// the intermediate code of the newest so a later GPU can still load the library.
#[must_use]
pub fn gencode(archs: &[u32]) -> Vec<String> {
    let each = archs.iter().flat_map(|arch| {
        [
            "-gencode".to_string(),
            format!("arch=compute_{arch},code=sm_{arch}"),
        ]
    });
    let newest = archs.last().into_iter().flat_map(|arch| {
        [
            "-gencode".to_string(),
            format!("arch=compute_{arch},code=compute_{arch}"),
        ]
    });
    each.chain(newest).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: the flags the door owner's own device build line spells for the archs 61 and 90.
    #[test]
    fn gencode_builds_each_arch_and_the_intermediate_code_of_the_newest() {
        assert_eq!(
            gencode(&[61, 90]).join(" "),
            "-gencode arch=compute_61,code=sm_61 -gencode arch=compute_90,code=sm_90 \
             -gencode arch=compute_90,code=compute_90"
        );
        assert_eq!(gencode(&[]), [] as [std::string::String; 0]);
    }
}
