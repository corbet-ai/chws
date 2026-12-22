# chws: design

chws is the layer below libraries that run a model on the user's own machine
(`cmbd` embeddings, `ctts` speech synthesis, `cstt` speech recognition). It
solves hardware, formats and model files once. It does not choose models and
knows no model family; the libraries own tokenisation, framing, decoding loops
and product behaviour.

## The interface in one page

```
chws
  device       DeviceRequest  auto | gpu | npu | cpu | <name>, parsed from a label
               Accelerator    cpu cuda tensorrt directml directml-npu coreml webgpu
                              openvino-{npu,gpu,cpu} migraphx qnn vulkan rocm metal
               plan(request, platform) -> the accelerators to try, best first
  probe        presence(accelerator, platform) -> Present | Absent | Unknown
               scan(platform) -> Hardware { cpu {threads, ram}, gpus {vendor, driver,
                                  vram}, npus }       (sysfs and device nodes, no root)
  tensor       Tensor { shape, Data::{F32,F16,I64,I32,U8,Bool} }, TensorInfo
  backend      trait Backend  { id, format, accelerators, available(a) -> Result<(), why>,
                                presence, open(model_file, a, OpenOptions) -> Box<dyn Session> }
               trait Session  { inputs, outputs, run(&[(name, &Tensor)], &[wanted]) -> Vec<(name, Tensor)> }
  select       select(request, platform, &backend, model_file, opts, verify)
                 -> (Box<dyn Session>, Selection) | Selection
               select_with(.., &SelectOptions { auto: AutoPolicy }, verify)   what `auto` means for this model
               select_set(request, platform, &backend, &[(part, file)], opts, &select_opts,
                          verify: |&ModelSet, Accelerator|) -> (ModelSet, Selection) | Selection
               Selection.why(): one line per accelerator tried, then the verdict
  format       Format {Onnx, Gguf, Mlx}   Precision {Fp32, Fp16, Q8, Q4, Q4F16}
               Offer { id, format, precision, size }   Machine::detect(platform, hardware, &backends)
               choose(&offers, &machine, rules) -> Ranking { choices best first, rejected + why }
               open_best(&ranking, &backends, platform, request, opts, resolve, verify) -> Opened
               Rule: plain data (format, precision, os, apple_silicon, best device kind, score, reason)
  store        Pack { id, base_url, files: [FileSpec { name, url_path, sha256, size }], licence }
               Store::at(dir) / Store::for_app(app, env names)   is_cached, locate, verify, fetch
               Pack::{dir_in, is_cached_in, locate_in, verify_in, fetch_in}(cache_dir)
               pack id "." = the files lie directly in the store root; fetch creates the root
  conformance  Case { inputs, outputs, expected }   Tolerance { min_cosine, max_abs }
               verifier(cases, tol)  (the canary select runs)    agree_across_devices(...)
               run_suite(backend, platform, model, opts, cases, tol) -> SuiteReport
               Spec { inputs, expect: [(output, Expect)], relations }  the general form of a Case:
                 Expect::{Recorded, RecordedRows(batch, worst row counts), IntWithin{want, max_abs},
                          NotSilent{min_peak}, Check(fn)}   compare_rows(got, want, tol)
                 spec_verifier, check_specs, agree_across_devices_specs, run_suite_specs
```

Rules that carry over from cmbd and are kept:

* A named accelerator is never replaced: if it cannot be used, opening fails
  with the reason. `auto`, `gpu` and `npu` fall back step by step and always end
  at the CPU.
* Every accelerator is opened and **checked on known input** (the canary)
  before it is chosen; an accelerator that gives wrong numbers is refused and
  the next one is tried. A GPU never silently gives other numbers than the CPU.
* A panicking driver is a recorded attempt, never a crash of the application.
* `Absent` hardware (from a cheap look) only makes `auto` skip an accelerator;
  a named accelerator is always tried, because the look can be wrong.
* Methods that compile per input shape (TensorRT, MIGraphX, QNN) or run most
  operators on the CPU anyway (Core ML) are used only when named
  (`Accelerator::auto_eligible`).
* Nothing is fetched except by an explicit `Store::fetch`; afterwards
  everything is offline. A transfer is hashed as it is written and moved into
  place only when it matches; a failed one leaves nothing.

What chws adds: the back-end interface (so ONNX, GGUF and MLX are
interchangeable below a library), format selection with reasons, the store as
one implementation (three copies existed), and a conformance kit that tests a
back end rather than one model.

### Format selection

`choose` removes offers whose format has no back end that reaches anything on
this machine (`Machine::detect` asks each back end), removes those that do not
fit in memory (three quarters of the best device's memory; a GPU offer that
does not fit video memory falls to the CPU; if nothing fits, the smallest is
kept with a note), scores the rest with the rules and sorts best first. Ties go
to the smaller file. The default rules (`DEFAULT_RULES`, each with its
reason): ONNX is the base everywhere and wins where only it reaches the NPU;
MLX wins on Apple silicon, then GGUF, then ONNX; a GPU prefers fp16, a CPU
q8/q4 and not fp16. The numbers only order; the rule names and reasons are the
answer. A library may pass its own rule list.

### What `auto` means for a model: `AutoPolicy`

`auto` normally lists the accelerators before the CPU. A small model can be
slower on a GPU than on the CPU (measured by ctts and cstt on the RX 6800: 2 to
5 times), and the canary checks correctness, not speed. The library says so
once per model:

* `AutoPolicy::AcceleratorsFirst` (default), `CpuFirst` (`[cpu, accelerators...]`,
  so a CPU that fails or gives wrong numbers still falls back) and `CpuOnly`.
* Passed as `SelectOptions { auto }` to `select_with`, `select_set` and
  `open_best_with`. `plan_with(request, platform, policy)` is the plan alone.
* It changes only `auto`. `gpu`, `npu` and a named accelerator are honoured as
  asked. The record keeps `request = auto` and says why:
  `cnnx (onnx), request auto (policy: cpu only): running on cpu`. A CPU-only
  run lists the CPU only: accelerators that were never tried are not listed as
  attempts.

### Models of several files: `select_set`

A model of several files (an encoder, a decoder; Moonshine is six) is selected
as one unit. For each accelerator in the plan, **all** files are opened on it
and the verifier then runs over the whole `ModelSet` (a canary through the
chain) and is told which accelerator is being tried. A file that fails to open
on that accelerator, or a chain that gives wrong numbers, refuses the
accelerator for the whole set (the record names the part:
`cuda: failed to open: decoder: ...`) and the next one is tried; the parts
never end up on different devices. `ModelSet::get(part)`, `run(part, ..)`,
`names()`, `into_parts()`.

### Canaries that are not recordings: `Spec` and `Expect`

A `Case` compares outputs with a recording. A model with a noise or sampling
output, or an integer output that another device rounds differently, needs a
bound. A `Spec` has, per named output, an `Expect`: `Recorded` (as a `Case`),
`IntWithin { want, max_abs }`, `NotSilent { min_peak }`, or `Check(fn)`; and
named `relations` over all outputs of a run (`Outputs::require`), for example
"samples = sum of durations times the hop within two frames". Across devices a
`Spec` compares only what it declares (`Across::Declared`): a bound stays a
bound, a noisy output is only sanity-checked on the device, a relation is
checked on the device's own outputs. A `Case` converts (`Spec::from`) and keeps
its meaning (`Across::AllOutputs`). `compare_int` is the integer comparison on
its own.

### Batches and the environment name

`Expect::RecordedRows` (and `compare_rows`) judge a batch row by row along the
first dimension, so one wrong text among right ones is not hidden by the cosine
of the flattened batch; the error names the row. `cnnx::set_environment_name(
"cmbd")` names the process-wide ONNX Runtime environment (logs and profiles
only; default `chws`); it must come before the first open and is an `Err` after.

### `Session::run_owned`

Same as `run` but the tensors are given by value; cnnx moves their buffers
into ONNX Runtime instead of cloning them, and every other back end gets the
default that calls `run`. Measured with `cargo run --release -p cnnx --example
owned` (identity model, input buffer cloned by `run`, output copied by both):
nothing demonstrable up to 4 MiB, about 27 to 30 % less time at 64 MiB (36 to
41 ms against 26 to 30 ms). Use it for inputs of tens of MiB; the key/value
caches of the current speech models (hundreds of KiB) gain nothing.

### Multi-file models, by hand

Without `select_set` (a back end other than the selecting one): `select` on the
first file, then `backend.open(other_file, selection.chosen, opts)` for the
rest. `select_set` is the form that also checks the chain.

## How a library uses it

This is the body of `crates/cnnx/examples/library.rs`; it runs
(`cargo run -p cnnx --example library`).

```rust
let platform = Platform::current();
let backends: [&dyn Backend; 3] = [&cnnx::Cnnx::new(), &cggf::Cggf::new(), &cmlx::Cmlx::new()];
let machine = Machine::detect(platform, chws::probe::scan(platform), &backends);
let offers = [
    Offer { id: "tiny-embedder/onnx".into(), format: Format::Onnx, precision: Precision::Fp32, size_bytes: Some(1024) },
    Offer { id: "tiny-embedder/gguf".into(), format: Format::Gguf, precision: Precision::Q8, size_bytes: Some(1024) },
    Offer { id: "tiny-embedder/mlx".into(), format: Format::Mlx, precision: Precision::Q4, size_bytes: Some(1024) },
];
let ranking = choose(&offers, &machine, DEFAULT_RULES).map_err(|e| e.to_string())?;
println!("{}", ranking.why());                       // which file, and why

let canary = verifier(&cases, Tolerance::SAME_WEIGHTS);   // known input, known output
let opened = open_best(&ranking, &backends, platform, DeviceRequest::Auto, &OpenOptions::default(),
    &|choice| Ok(store.path(pack_of(choice), "model.onnx")),   // the library's store lookup
    &canary)?;
println!("{}", opened.selection.why());               // which device, and why not the others

let out = opened.session.run(&named_refs(&inputs), &["embedding"])?;
```

Output of the example on this machine (CPU build of cnnx, no cggf/llama):

```
1. tiny-embedder/onnx (onnx fp32, score 10, on cpu): onnx-reach: ONNX Runtime reaches the most hardware ... (+10)
rejected tiny-embedder/gguf: no cggf back end is built in
rejected tiny-embedder/mlx: no cmlx back end is built in

cuda: not available in this build: cnnx was built without the `cuda` feature
webgpu: not available in this build: cnnx was built without the `webgpu` feature
cpu: chosen (2 cases, cosine 1.00000, largest difference 0.00e0)
cnnx (onnx), request auto: running on cpu
```

## Back-end contract

`cnnx`, `cggf` and `cmlx` implement `Backend`/`Session`. A session takes named
tensors and returns named tensors; unknown names and wrong types are an `Err`,
never a panic or an abort. `Session` is `Send + Sync`; a back end serialises
calls on one session if its runtime needs it. Run `chws::conformance::run_suite`
in the back end's own tests (cnnx does) and in every library's tests with the
library's cases. Back-end specifics are in `docs/BACKENDS.md`.

Known limits of the interface:

* `run` copies tensors in and out. The decoder loops of speech models pass
  key/value caches back in on every step; today they keep them as runtime
  values and pay no copy. Through `Session` the copy is paid. The cost for
  Whisper-class decoders is **not measured**; if it matters the answer is an
  opaque-state variant of `run`, not a different interface.
* Streaming (stateful) models carry their state as ordinary inputs and outputs.
* GGUF serves embedding models and answer-token scores (see BACKENDS.md); MLX is
  not implemented.

## Porting note: cmbd, ctts, cstt

All three copied the same code from one another (`device.rs`, `probe.rs`,
`select.rs`, the provider table, a pack/cache module), each with small drifts:
cmbd's `Runner` takes token ids, ctts's takes an `Utterance`, cstt made
`Backend` generic over its runner type (`Backend<R>`) and has its own
`cache.rs`, ctts a `PackFile` in `fetch.rs`. chws takes the common part.

### cmbd (`crates/cmbd-local/src`)

| file | becomes |
|---|---|
| `device.rs` | deleted; `chws::device`. `pub use chws::{Accelerator, DeviceRequest, Kind, Platform}` keeps the public API |
| `probe.rs` | deleted; `chws::probe` (adds `scan`, Vulkan/ROCm/Metal) |
| `select.rs` | deleted; `chws::select`. `Backend` + `Runner` become `chws::Backend` + `chws::Session`; `compiled(a) -> bool` becomes `available(a) -> Result<(), why>`; `open(a)` gets the model path |
| `ort_backend.rs` | the provider table, `env()`, `runtime_has`, session builder, `error_on_failure`: moved to `cnnx` unchanged. **Stays**: `OrtRunner::run`'s packing: pad with `pad_id`, `attention_mask`, the three empty `*_features` inputs, output `sentence_embedding`; about 40 lines that build `Tensor`s and call `Session::run` |
| `canary.rs` | texts and vectors stay; `check` becomes `chws::conformance::check_session` over `Case`s with tokenised ids; `bar(Variant)` becomes `Tolerance::for_precision(variant.precision())` |
| `lib.rs` | `Variant::files()` + `fetch()` become `Pack`/`Store` (`Store::for_app("cmbd", &["CMBD_MODEL_CACHE"])`); `LocalEmbedder::open` builds one `Offer` per variant and calls `choose` + `open_best`; `Options.device` stays; `Options.threads` goes to `OpenOptions`; the tokenizer stays. Cargo features `webgpu`, `cuda`, ... forward to `cnnx/*`; `ort` and `ureq` leave the dependencies |
| `crates/cmbd-conformance` | the per-device agreement loop becomes `chws::conformance::agree_across_devices`; fixtures and the cosine bars per variant stay |

### ctts (`crates/ctts-local/src`)

| file | becomes |
|---|---|
| `device.rs`, `probe.rs`, `select.rs` | deleted; `chws` |
| `ort_backend.rs` | provider table, `env`, `cpu_session`: `cnnx`. **Stays**: the `Utterance` to tensors mapping (`tokens`, `stress`, `voice`, `speed` in; samples and frame durations out) as `Session::run` calls; `Utterance` and `Rendered` stay ctts types |
| `fetch.rs` | `PackFile`, `EN_FILES`, `DE_FILES` become `Pack`s (same fields plus `licence`); `present` is `Store::is_cached`; `fetch` is `Store::fetch` |
| `canary.rs` | stays: the frame-duration check becomes a `Case` with `expected` and `chws::conformance::verifier` |
| `frontend/` (phonemizers, npz), `lib.rs` vocab handling | stay: product code |

### cstt (`crates/cstt-local/src`)

| file | becomes |
|---|---|
| `device.rs`, `probe.rs`, `select.rs` | deleted; `chws`. The generic `Backend<R>` is not needed: all runners are `Session` |
| `ort_env.rs` | `cnnx` (`Loader::load` is `Backend::open`) |
| `cache.rs` | deleted; `chws::store`: `FileSpec` and `Pack` have the same fields, `Pack::download(cache)` becomes `pack.fetch_in(cache)` (or `Store::fetch(&pack)`), `locate`, `verify` and `is_cached` are `pack.locate_in(cache)` etc. (the `PackExt` workaround goes); `default_cache_dir` is `Store::for_app("cstt", &["CSTT_CACHE"])` |
| `tensors.rs` | the `ort` conversions live in `cnnx`; cstt builds `chws::Tensor` |
| `whisper.rs`, `moonshine.rs`, `silero.rs` | stay (they are the model graphs' drivers); `Session::run(&[("name", &tensor)], &[...])` replaces direct `ort` calls. Moonshine's six sessions: `select` on the first (the canary), `backend.open(file, chosen, opts)` for the other five. Whisper's key/value cache: see the copy limit above |
| `logmel.rs`, `canary.rs` | stay: DSP and the canary audio |

### What stays theirs

Tokenisers and vocabularies, phonemisers, DSP (log-mel, VAD), the decoding
loops and sampling, chunking, the canary inputs and expected outputs, the
choice of which models to offer and their pinned URLs and checksums, and
everything product specific.

### Order of work

1. cmbd first: it is the origin, its conformance suite is the strictest.
2. cstt next: it has the most sessions and will show whether the copy cost
   matters.
3. ctts last.

None of the three was changed by this work.
Since then `cmbd` (pinned to `30d19ee`) and `ctts` (pinned to `3e5443b`) have
moved onto `chws` and `cnnx`; the file tables above describe their code as it
was before the move.
