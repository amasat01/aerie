//! The record that lets several libraries lower one build to the same cut: what a library states of its own decisions
//! (`record`), how a library that lowers beside it takes them over (`lay_over`, `fusion_row`) and the check that its units are the
//! units the leader named (`check_cut`).
use super::card::BuildNumbers;
use super::request::KernelRequest;
use super::unit_meta::{PeerFusion, PeerNumbers, PeerRecord, UnitMeta};
use crate::facts::FusionRow;
use aether_contract::refuse::{bad, Refusal};

/// The numbers the steps of a lowering decide on, as a card states them.
fn numbers_of(card: &BuildNumbers) -> PeerNumbers {
    PeerNumbers {
        rolled_fold_min: card.rolled_fold_min,
        linalg_max_dim: card.linalg_max_dim,
        linalg_team_max_dim: card.linalg_team_max_dim,
        copy_threads: card.copy_threads,
        team_threads: card.team_threads,
        team_threads_large: card.team_threads_large,
        scatter_max_chunks: card.scatter_max_chunks,
        scatter_threads: card.scatter_threads,
        cells_row: card.cells_row,
    }
}

/// The card a library decides on when it lowers beside a leader: its own card with the leader's numbers over it. The rows of
/// `steps_reverse` stay the library's own: each states the rows of its target.
pub(super) fn lay_over(card: BuildNumbers, peer: &PeerNumbers) -> BuildNumbers {
    BuildNumbers {
        rolled_fold_min: peer.rolled_fold_min,
        linalg_max_dim: peer.linalg_max_dim,
        linalg_team_max_dim: peer.linalg_team_max_dim,
        copy_threads: peer.copy_threads,
        team_threads: peer.team_threads,
        team_threads_large: peer.team_threads_large,
        scatter_max_chunks: peer.scatter_max_chunks,
        scatter_threads: peer.scatter_threads,
        cells_row: peer.cells_row,
        ..card
    }
}

/// The fusion row a leader stated, as the chain step reads it.
pub(super) fn fusion_row(row: &PeerFusion) -> FusionRow {
    FusionRow {
        regs_base: row.regs_base,
        regs_file: row.regs_file,
        launch_us: row.launch_us,
        plane_us_per_byte: row.plane_us_per_byte,
        local_over_plane: row.local_over_plane,
    }
}

/// The record a library states of a lowering it has done: the numbers it decided on, the fusion row of a chain (none for another
/// body), whether its contraction runs directly, the setting keys its target declares, and the names of its units.
pub(super) fn record(
    deciding: &BuildNumbers,
    fusion: Option<&FusionRow>,
    (direct_contraction, settings): (bool, &[String]),
    units: &[&UnitMeta],
) -> PeerRecord {
    PeerRecord {
        numbers: numbers_of(deciding),
        fusion: fusion.map(|row| PeerFusion {
            regs_base: row.regs_base,
            regs_file: row.regs_file,
            launch_us: row.launch_us,
            plane_us_per_byte: row.plane_us_per_byte,
            local_over_plane: row.local_over_plane,
        }),
        direct_contraction,
        settings: settings.to_vec(),
        units: units.iter().map(|u| u.name.clone()).collect(),
    }
}

/// Whether `name` is a unit the stage split of the kernel `entry` makes: its source unit or a numbered stage.
pub(super) fn is_stage_of(entry: &str, name: &str) -> bool {
    name.strip_prefix(entry)
        .and_then(|rest| rest.strip_prefix('_'))
        .is_some_and(|rest| {
            rest == "source" || (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// Refuses a lowering whose cut is not the leader's: this library cannot meet it. The cut is the entry unit and the units every
/// library lists alike; the stage units a library's own split adds (its source unit and its numbered stages, which only its target's
/// writer decides) are its own and are not compared.
pub(super) fn check_cut(request: &KernelRequest, units: &[&UnitMeta]) -> Result<(), Refusal> {
    let Some((leader, peer)) = &request.peer else {
        return Ok(());
    };
    let ours: Vec<&str> = units.iter().map(|u| u.name.as_str()).collect();
    let shared = |names: &[&str]| -> Vec<String> {
        names
            .iter()
            .filter(|name| !is_stage_of(&request.name, name))
            .map(|name| (*name).to_string())
            .collect()
    };
    let theirs: Vec<&str> = peer.units.iter().map(String::as_str).collect();
    let alike = ours == theirs
        || (ours.contains(&request.name.as_str())
            && theirs.contains(&request.name.as_str())
            && shared(&ours) == shared(&theirs));
    match alike {
        true => Ok(()),
        false => Err(bad(format!(
            "{:?}: the cut of the {leader:?} library is the units {:?}; this library lowers the units {ours:?}",
            request.name, peer.units
        ))),
    }
}
