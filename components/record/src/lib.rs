//! The records of a build, written by compiled code: what one unit is for a binder ([`description`]), who lowers, leads,
//! follows, links and loads ([`plan`]), the name of a stored build ([`key`]) and the folders a build is published into, read
//! back from and reset ([`store`]). Every record is JSON text with one Rust type that writes it and reads it back.
//!
//! The four functions of [`abi`] are what the binding's loader answers its record entries with; the other modules hold the
//! rules and are tested without the C layer.
pub mod abi;
pub mod description;
pub mod json;
pub mod key;
pub mod plan;
pub mod refusal;
pub mod store;
