# Writing your own backend

This guide is planned. It is not written for release 0.8.0, and this page only marks its place.

## What exists today

A backend is a compiled library that implements the C header `contract/aerie.h` and ships with a manifest,
`aerie.json`. The three backends in this repository, under `backends/`, are working examples of that shape. They are
found by their manifests, and a backend folder depends only on `contract/` and `components/`.

The planned guide will walk through writing a backend of your own, from the manifest to the first kernel it runs. Until
it lands, read `contract/aerie.h` and the manifests under `backends/`.
