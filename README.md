# chws

Hardware selector for local models: probes the machine, picks a back end and a device, and keeps the model files in one store.

One workspace, four crates:

- `chws`: the selector. Hardware probing, the back-end interface, device selection with fallback, the model store, conformance tests for back ends.
- `cnnx`: the ONNX back end.
- `cggf`: the GGUF back end.
- `cmlx`: the MLX back end.

Licensed under `LGPL-3.0-only WITH LGPL-3.0-linking-exception`; see `LICENSE.md`.

## What it is for

The libraries `cmbd` (embeddings), `ctts` (speech synthesis) and `cstt` (speech
recognition) each need the same things below the model: one setting
(`auto | gpu | npu | cpu | <name>`), a look at the hardware, a canary on every
accelerator before it is trusted, a step-by-step fallback to the CPU with a
readable reason, a choice between model file formats, and a verified model
directory. chws does that once. It does not choose models and knows no model
family.

```text
cuda: not available in this build: cnnx was built without the `cuda` feature
webgpu: chosen (2 cases, cosine 1.00000, largest difference 4.77e-7)
cnnx (onnx), request auto: running on webgpu
```

(`cargo run -p cnnx --example report --features webgpu`, Radeon RX 6800.)

## Crates

| crate | state | build needs |
|---|---|---|
| `chws` | complete; builds for `wasm32-unknown-unknown` | Rust. `download` feature: ureq + rustls |
| `cnnx` | working: ONNX Runtime with cmbd's execution providers; CPU measured, WebGPU measured on the RX 6800 | Rust; the prebuilt static ONNX Runtime is fetched at build time (default) |
| `cggf` | working for embedding models and for scores of answer tokens of language models, behind `--features llama`; CPU measured | cmake, a C++ compiler, libclang |
| `cmlx` | interface, the Apple-silicon rule and a clear "not available on this platform"; no MLX call | Rust |

Read `docs/DESIGN.md` (the interface, how a library uses it, the porting note
for cmbd, ctts and cstt) and `docs/BACKENDS.md` (what running GGUF and MLX from
Rust takes today, with licences).

## Try it

```sh
cargo test --workspace                                   # no hardware, no model, no network
cargo run -p cnnx --example report                       # this machine, this build
cargo run -p cnnx --example report --features webgpu     # with the GPU provider
cargo run -p cnnx --example library                      # how a library uses chws
cargo test -p cggf --features llama                      # fetches 340 MB of public models once into models/
```

Model files and measurements stay in the git-ignored `models/` and `out/`.
Nothing is downloaded unless a test or an application calls `Store::fetch`.
