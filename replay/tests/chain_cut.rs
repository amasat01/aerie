//! A chain is cut by the fusion row of the library that lowers it, whatever other libraries share the build: the pieces a host library
//! writes beside a device leader are the pieces it writes alone, and the device's pieces are its own.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_replay::Target;
use aether_contract::json::Contract;

/// The architecture the device is stated to have, so its fusion row is the card's row for it.
const ARCH: &str = "sm_75";

/// The constant `base` plus `by` for each of the `count` steps taken.
fn stepped(base: f64, by: f64, count: usize) -> f64 {
    base + by * f64::from(u32::try_from(count).unwrap())
}

/// The nodes under construction: the text of each node, and the index the next one takes.
struct Nodes(Vec<String>);

impl Nodes {
    /// Adds a node of `class` with the shape `shape` (`""` for a scalar), operands `ops` and the fields `fields`; returns its index.
    fn add(&mut self, class: &str, shape: &str, ops: &[usize], fields: &str) -> usize {
        let ops: Vec<String> = ops.iter().map(|o| format!("#{o}")).collect();
        let tuple = match ops.len() {
            0 => "()".to_string(),
            1 => format!("({},)", ops[0]),
            _ => format!("({})", ops.join(", ")),
        };
        self.0
            .push(format!("n|{class}|f64|{shape}|None|{tuple}|{fields}"));
        self.0.len() - 1
    }

    /// An operation `kind` over `ops`.
    fn op(&mut self, kind: &str, shape: &str, ops: &[usize]) -> usize {
        self.add(
            "Op",
            shape,
            ops,
            &format!("(('kind', '{kind}'), ('literal', None))"),
        )
    }

    /// A read of the plane `name` the caller binds.
    fn read(&mut self, name: &str, shape: &str) -> usize {
        self.add(
            "Leaf",
            shape,
            &[],
            &format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))"),
        )
    }

    /// A literal.
    fn constant(&mut self, value: f64) -> usize {
        self.add("Const", "()", &[], &format!("(('literal', {value:?}),)"))
    }

    /// A store of `value` into the plane `name`.
    fn store(&mut self, name: &str, shape: &str, value: usize) -> usize {
        self.add(
            "Assign",
            shape,
            &[value],
            &format!("(('kind', 'assign'), ('role', 'mutable'), ('name', '{name}'), ('axes', ()))"),
        )
    }

    /// The vector of `width` copies of the scalar `x`, scaled to zero: the start of every member's accumulator.
    fn zeros(&mut self, x: usize, shape: &str, width: usize) -> usize {
        let vector = self.op("vec", shape, &vec![x; width]);
        let zero = self.constant(0.0);
        self.op("mul", shape, &[vector, zero])
    }
}

/// The nodes of a chain of `members` kernels over vectors of `width` elements, as a front end states a fan-in: member `j` reads `x` and
/// the vector `r{j-1}` and stores `r{j}`, and the last member reads every `r` and stores `out`. Returns the dump text and the sink
/// of each member.
fn fan_in_dump(members: usize, width: usize) -> (String, Vec<usize>) {
    let shape = format!("({width},)");
    let (mut nodes, mut sinks) = (Nodes(vec![]), vec![]);
    for j in 1..members {
        let x = nodes.read("x", "()");
        let start = nodes.zeros(x, &shape, width);
        let (from, from_shape) = match j {
            1 => (x, "()"),
            _ => (nodes.read(&format!("r{}", j - 1), &shape), shape.as_str()),
        };
        let scaled = nodes.op("mul", from_shape, &[from, x]);
        let shift = nodes.constant(stepped(0.25, 0.01, j));
        let moved = nodes.op("add", from_shape, &[scaled, shift]);
        let wave = nodes.op("sin", from_shape, &[moved]);
        let square = nodes.op("mul", "()", &[x, x]);
        let negated = nodes.op("neg", "()", &[square]);
        let rate = nodes.constant(stepped(0.01, 0.001, j));
        let decay = nodes.op("mul", "()", &[negated, rate]);
        let envelope = nodes.op("exp", "()", &[decay]);
        let product = nodes.op("mul", &shape, &[wave, envelope]);
        let total = nodes.op("add", &shape, &[start, product]);
        sinks.push(nodes.store(&format!("r{j}"), &shape, total));
    }
    let x = nodes.read("x", "()");
    let mut acc = nodes.zeros(x, &shape, width);
    for (i, j) in (1..members).rev().enumerate() {
        let read = nodes.read(&format!("r{j}"), &shape);
        let weight = nodes.constant(stepped(0.25, 0.001, i));
        let weighted = nodes.op("mul", &shape, &[read, weight]);
        let sum = nodes.op("add", &shape, &[acc, weighted]);
        acc = nodes.op("sin", &shape, &[sum]);
    }
    sinks.push(nodes.store("out", &shape, acc));
    let roots: Vec<String> = sinks.iter().map(|s| format!("root|#{s}")).collect();
    let dump = format!(
        "raptor.ir.dump/3\n{}\n{}\n",
        nodes.0.join("\n"),
        roots.join("\n")
    );
    (dump, sinks)
}

/// The call of a fan-in chain of `members` kernels over vectors of `width` elements.
fn fan_in(members: usize, width: usize) -> typed::Call {
    let (dump, sinks) = fan_in_dump(members, width);
    let bodies: Vec<String> = sinks
        .iter()
        .enumerate()
        .map(|(i, sink)| {
            format!(r#"{{"declared": [], "exempt": ["fused_steps"], "name": "m{i}", "sinks": [{sink}]}}"#)
        })
        .collect();
    let request = format!(
        r#"{{"body": {{"Chain": [{}]}}, "exports_block": false, "kind": {{"active_set": false, "guard": "Default", "samples": null, "sink": "Plain"}}, "sample_space": [{{}}], "name": "fan", "planes": ["x", "out"], "precision": "Float64", "steps": 1, "target": "host"}}"#,
        bodies.join(", ")
    );
    typed::stated("fan", Contract::parse(&request).unwrap().0, dump)
}

/// The names of the units an answer holds, in order.
fn names(answer: &KernelAnswer) -> Vec<String> {
    answer.units.iter().map(|u| u.meta.name.clone()).collect()
}

/// The texts of the units an answer holds, in order.
fn texts(answer: &KernelAnswer) -> Vec<String> {
    answer
        .units
        .iter()
        .flat_map(|u| u.texts.iter().map(|t| t.text.clone()))
        .collect()
}

/// What the device library answers to the call, what the host library answers alone, and what it answers beside the device as its
/// leader.
fn answers(call: &typed::Call) -> (KernelAnswer, KernelAnswer, KernelAnswer) {
    let device = typed::request_for(call, Target::Device, false);
    let device = typed::run_on(call, &device, Some(ARCH)).unwrap();
    let host = typed::request_for(call, Target::Host, false);
    let alone = typed::run(call, &host).unwrap();
    let mut beside = typed::request_for(call, Target::Host, false);
    beside.peer = device
        .peer
        .clone()
        .map(|record| ("cuda".to_string(), record));
    let beside = typed::run(call, &beside).unwrap();
    (device, alone, beside)
}

#[test]
fn the_chain_pieces_of_a_following_library_are_its_pieces_built_alone() {
    for (members, width) in [(10, 8), (10, 16), (24, 8), (24, 16)] {
        let (_, alone, beside) = answers(&fan_in(members, width));
        let what = format!("{members} members of {width} elements");
        assert!(
            names(&alone).contains(&"fan_2".to_string()),
            "{what}: the host cuts the chain alone: {:?}",
            names(&alone)
        );
        assert_eq!(names(&beside), names(&alone), "{what}");
        assert_eq!(texts(&beside), texts(&alone), "{what}");
    }
}

#[test]
fn the_chain_pieces_of_the_leading_device_library_are_its_own() {
    for (members, width) in [(10, 8), (10, 16), (24, 8), (24, 16)] {
        let (device, _, _) = answers(&fan_in(members, width));
        assert_eq!(
            names(&device),
            ["fan"],
            "{members} members of {width} elements"
        );
    }
}
