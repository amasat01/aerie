//! The input of `merge`: the plan of a build over the targets in `order` (the first leads), and the answers as the libraries
//! returned them.
#![allow(dead_code, reason = "each test file uses some of these")]

/// The merge input over the plan of `order` and the JSON texts of `answers`.
pub fn input(order: &[&str], answers: &[&str]) -> String {
    format!(
        "{{\"plan\":{},\"answers\":[{}]}}",
        plan_of(order),
        answers.join(",")
    )
}

/// The plan of a build over the targets in `order`, as JSON text.
pub fn plan_of(order: &[&str]) -> String {
    let step = |target: &&str| {
        let companions: Vec<String> = order
            .iter()
            .filter(|other| *other != target)
            .map(|other| format!("{other:?}"))
            .collect();
        let follows = if *target == order[0] {
            "null".to_string()
        } else {
            format!("{:?}", order[0])
        };
        format!(
            "{{\"target\":{target:?},\"aerie\":\"lib_{target}\",\"backend\":\"lib-{target}\",\"companions\":[{}],\"follows\":{follows}}}",
            companions.join(",")
        )
    };
    let steps: Vec<String> = order.iter().map(step).collect();
    format!(
        "{{\"steps\":[{}],\"linker\":\"lib_{}\",\"linker_backend\":\"lib-{}\",\"loads\":null,\"loads_backend\":null,\"alone\":[],\"stored\":true}}",
        steps.join(","),
        order[0],
        order[0]
    )
}
