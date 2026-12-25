//! The entries a library file registers for a set of units.
//!
//! A file that several targets load holds each unit once per distinct plan: one complete entry (its meta, stages and team, with the
//! records of the targets that share that plan) under the digest that plan states, or the unit's own meta for a target that states
//! none. A door finds its entry by name and digest, so no door reads another target's plan. A set of one target, or of targets whose
//! plans agree, holds one entry per unit. A derived unit names the entry of its primal for the same targets, so two targets share a
//! derived entry only when they share the primal's entry.
use super::request::UnitSet;
use super::unit_meta::{TargetRecord, UnitMeta};
use aether_contract::refuse::{bad, Refusal};

/// The targets that share one view of a unit, and the unit's meta as their library states it.
#[derive(Clone)]
struct Entry {
    /// The targets that share this view of the unit.
    keys: Vec<String>,
    /// The unit's meta as those targets' library states it, with their records.
    meta: UnitMeta,
}

/// Whether a record states nothing but the plan of its target: the record a unit that writes no text has to carry that plan. A
/// library's own entry holds records of what its text states, so this one is not part of it.
fn only_a_plan(record: &TargetRecord) -> bool {
    let bare = TargetRecord {
        key: record.key.clone(),
        plan: record.plan.clone(),
        ..TargetRecord::default()
    };
    record.plan.is_some() && *record == bare
}

/// The meta of a unit without its launch block, which the target's own text decides and the unit's digest does not cover. Two
/// entries under one digest must agree in the rest.
fn the_digest_covers(meta: &UnitMeta) -> UnitMeta {
    let mut covered = meta.clone();
    covered.targets.clear();
    covered.launch.block = 0;
    covered
}

/// The entries of every unit of a set, found one unit at a time with its primal's entries first.
struct Table<'a> {
    /// The set the entries are of.
    set: &'a UnitSet,
    /// The place in the set of the first unit of the answer each unit belongs to.
    starts: Vec<usize>,
    /// The entries of each unit already found; a unit being found holds none, so a primal chain that loops ends.
    found: Vec<Option<Vec<Entry>>>,
}

impl Table<'_> {
    /// The place in the set of the primal a derived unit names, when the set holds it.
    fn primal_of(&self, at: usize) -> Option<usize> {
        let derived = self.set.units[at].derived.as_ref()?;
        let primal = self.starts[at] + derived.of_unit;
        (primal != at && primal < self.set.units.len()).then_some(primal)
    }

    /// The entries of the `at`th unit: one per distinct view of it, and for a derived unit one per distinct view and primal entry.
    fn entries(&mut self, at: usize) -> Vec<Entry> {
        if let Some(done) = &self.found[at] {
            return done.clone();
        }
        self.found[at] = Some(vec![]);
        let held = self.set.units[at].clone();
        let primal = self.primal_of(at).map(|primal| self.entries(primal));
        let mut seen: Vec<(Option<usize>, Entry)> = vec![];
        for record in &held.targets {
            let mut view = held.for_target(&record.key);
            view.targets.clear();
            let under = primal.as_ref().and_then(|entries| {
                entries
                    .iter()
                    .position(|entry| entry.keys.contains(&record.key))
            });
            match seen
                .iter_mut()
                .find(|(of, entry)| *of == under && entry.meta == view)
            {
                Some((_, entry)) => entry.keys.push(record.key.clone()),
                None => seen.push((
                    under,
                    Entry {
                        keys: vec![record.key.clone()],
                        meta: view,
                    },
                )),
            }
        }
        let mut entries: Vec<Entry> = seen.into_iter().map(|(_, entry)| entry).collect();
        if entries.is_empty() {
            entries.push(Entry {
                keys: vec![],
                meta: held.clone(),
            });
        }
        for entry in &mut entries {
            entry.meta.targets = held
                .targets
                .iter()
                .filter(|record| entry.keys.contains(&record.key) && !only_a_plan(record))
                .cloned()
                .collect();
        }
        self.found[at] = Some(entries.clone());
        entries
    }
}

/// The entries of `set` in the library's table order, each derived record naming the table place of its primal's entry for the same
/// targets (an answer states it within its own units, and the table lists the answers one after another).
///
/// # Errors
/// Two units of one name, or two entries of one unit under one digest.
pub(super) fn of_set(set: &UnitSet) -> Result<Vec<UnitMeta>, Refusal> {
    for (at, held) in set.units.iter().enumerate() {
        if let Some(first) = set.units[..at].iter().position(|u| u.name == held.name) {
            return Err(bad(format!(
                "units {first} and {at} of the set are both named {}",
                held.name
            )));
        }
    }
    let mut starts = vec![];
    let mut start = 0;
    for count in &set.answers {
        starts.extend(std::iter::repeat_n(start, *count));
        start += count;
    }
    let mut table = Table {
        set,
        starts,
        found: vec![None; set.units.len()],
    };
    let per_unit: Vec<Vec<Entry>> = (0..set.units.len()).map(|at| table.entries(at)).collect();
    let mut places = vec![];
    let mut next = 0;
    for entries in &per_unit {
        places.push(next);
        next += entries.len();
    }
    let mut out = vec![];
    for (at, entries) in per_unit.iter().enumerate() {
        for (place, entry) in entries.iter().enumerate() {
            if let Some(first) = entries[..place]
                .iter()
                .position(|other| other.meta.digest == entry.meta.digest)
            {
                let (held, shared) = (&entries[first], &entry.meta);
                // two targets that differ only in what their own text decides (the launch block) are two entries each
                // with its own block, which their records tell apart
                let alike = held.meta.name == shared.name
                    && UnitMeta {
                        targets: vec![],
                        ..held.meta.clone()
                    } == UnitMeta {
                        targets: vec![],
                        ..shared.clone()
                    };
                // a derived unit under two primal entries that differ only so is one unit to the digest, as the primal is
                let primals = table.primal_of(at).map(|primal| {
                    let entry_of = |keys: &[String]| {
                        per_unit[primal]
                            .iter()
                            .find(|other| keys.iter().any(|key| other.keys.contains(key)))
                    };
                    (entry_of(&held.keys), entry_of(&entry.keys))
                });
                let split_by_primal = match &primals {
                    Some((Some(a), Some(b))) => {
                        the_digest_covers(&a.meta) != the_digest_covers(&b.meta)
                    }
                    _ => alike,
                };
                let differs = !alike && the_digest_covers(&held.meta) != the_digest_covers(shared);
                if differs || (alike && split_by_primal) {
                    let alike = alike && split_by_primal;
                    let why = if alike {
                        "its primal has an entry for each and the unit states one digest for both"
                    } else {
                        "it lowers differently for each and states one digest for both"
                    };
                    return Err(bad(format!(
                        "the unit {} for {} and for {}: {why} ({})",
                        shared.name,
                        held.keys.join(", "),
                        entry.keys.join(", "),
                        shared.digest
                    )));
                }
            }
            let mut meta = entry.meta.clone();
            if let (Some(derived), Some(primal)) = (meta.derived.as_mut(), table.primal_of(at)) {
                let theirs = &per_unit[primal];
                let under = theirs
                    .iter()
                    .position(|other| entry.keys.iter().any(|key| other.keys.contains(key)));
                derived.of_unit = places[primal] + under.unwrap_or(0);
            } else if let Some(derived) = meta.derived.as_mut() {
                derived.of_unit += table.starts[at];
            }
            out.push(meta);
        }
    }
    Ok(out)
}
