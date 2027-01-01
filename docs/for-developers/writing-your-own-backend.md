# Writing your own backend

This guide is planned. It is not written for release 0.8.0, and this page only marks its place.

## What exists today

A backend is a compiled library that implements the C header `contract/aerie.h` and ships with a manifest,
`aerie.json`. The three backends in this repository, under `backends/`, are working examples of that shape. They are
found by their manifests, and a backend folder depends on `contract/`, `components/` and the sibling repositories
`raptor`, `aether` and `eagle`. The three are written in Rust against the trait `Backend` of
`components/lowering/src/backend.rs`, and the C table of `contract/aerie.h` is generated from that trait by
`components/lowering/src/door.rs`.

[Add a target to a backend](add-a-target-to-a-backend.md) walks through a backend of your own, from the manifest to the
first kernel it runs, and [The C contract](the-c-contract.md) lists every entry of `contract/aerie.h`.
