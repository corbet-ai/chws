# Back ends: what running GGUF and MLX from Rust takes today

Survey of 2026-12-03, from the crates' own manifests, sources and READMEs and
from the upstream repositories. "Measured" means it ran on this machine (Linux
x86_64, Radeon RX 6800, no Apple hardware); "read" means taken from sources and
not run.

## What the three formats are, and what that means for one interface

| format | holds | so a generic "tensors in, tensors out" back end is |
|---|---|---|
| ONNX | the compute graph and the weights | natural: the file says what to compute (`cnnx`) |
| GGUF | weights, a vocabulary and an architecture *name* | possible only for architectures the runtime knows: ggml implements them, so `cggf` serves the one task that is the same for all of them: an embedding model, or the scores of answer tokens of a language model |
| MLX | arrays (safetensors) in the MLX ecosystem, no graph | not possible from weights alone: the compute is Python (`mlx-lm`) or Rust code per architecture. MLX can *export a function graph to a file* and import it again (`mlx_export_function`, `mlx_imported_function_apply` in mlx-c), which is the ONNX-like route and the one `cmlx` should take |

## GGUF

| route | licence | reaches | what a build needs | verdict |
|---|---|---|---|---|
| **`llama-cpp-2`** (utilityai; git commit fb453e2, 0.1.162 in the making, taken through `[patch.crates-io]` in the workspace root: a workspace that depends on `cggf` repeats that patch, and chws has no release while it stands) over `llama-cpp-sys-2`, which vendors llama.cpp | MIT OR Apache-2.0 (llama.cpp and ggml: MIT, "The ggml authors") | CPU, CUDA, ROCm/HIP, Vulkan, Metal, OpenCL, WebGPU, MKL, by cargo feature; `dynamic-backends` loads them at run time | cmake, a C++ compiler, libclang (bindgen), the `cmake`/`cc`/`bindgen` build-dependency crates; a GPU feature also its SDK (CUDA toolkit, ROCm, **Vulkan headers**, Xcode) | **used by `cggf`** |
| `candle-core` 0.11.1 + `candle-transformers` 0.11.1 (Hugging Face) | MIT OR Apache-2.0 | pure-Rust CPU; CUDA and Metal by feature | Rust only for the CPU | reads GGUF (`quantized::gguf_file`), but every architecture is its own Rust module (`quantized_llama`, `quantized_qwen3`, `quantized_gemma3`, ... about twenty); there is no "run any GGUF". Not generic, so not a chws back end. Good for a library that wants one fixed family without C++ |
| `mistralrs` 0.8.1 | MIT | via candle | heavy | an inference engine (server, chat), not a session library |
| `gguf` 0.1.2 | MIT | parsing only | Rust only | no runtime; last release 2023 |
| `llama_cpp` 0.3.2, `ggml-sys-bleedingedge`, `llama-cpp-rs` 0.3.0 | MIT OR Apache-2.0, MIT, "non-standard" | CPU/GPU | C++ | last releases 2023 to April 2024; superseded by `llama-cpp-2` |
| `rllama` 0.3.0 | AGPL-3.0 | CPU | Rust | unusable here by licence, and last released 2023 |

### What `cggf` does with the chosen route

* Builds with `--features llama` (not default: the default build has no C++
  toolchain requirement and answers "not available in this build"). Measured:
  the first build of llama.cpp took 75 s with 8 jobs on this machine; ggml is
  linked statically; the binary needs libstdc++ and libgomp (OpenMP, the
  default `openmp` feature) at run time.
* An embedder names the space of its vectors (`Session::space`: model file
  SHA-256 and engine build). Another name means rebuild, never mix: between
  llama-cpp-2 0.1.161 and the patched commit the vectors of four embedding
  files changed (cosine to the old ones down to 0.9995). Only the pinned
  llama.cpp gets a name: a build from source without its git history gets an
  error.
* Serves **embedding models**: `input_ids` (+ optional `attention_mask`) in,
  pooled `embedding` out.
* Scores **answer tokens** of language models: `input_ids` (one prompt) and
  `answer_ids` in, `answer_logprobs` out, the log-softmax over the whole
  vocabulary after the last prompt token. The prompt goes through in one
  micro-batch with a new context per call, which also serves models with
  non-causal attention. Checked against `llama-server` of llama.cpp b13558 on
  the CPU (SmolLM2-135M f16, within 0.01; quantised files differ by up to 0.2 with
  the processor's kernels, in the server too). `GgufVocab` reads the vocabulary
  without the weights.
* Text generation (a decoding loop) and GGUF speech models are not covered:
  they need an autoregressive loop that does not fit one `run`.
* Measured with all-MiniLM-L6-v2 (Apache-2.0, `second-state` GGUF conversion at
  a pinned revision) on the CPU: q8 against f16 cosine 0.9996 to 0.9997 on four
  sentences; a batch of two sentences equals the two sentences one by one
  (cosine above 0.9999) with padding removed by the mask; related sentences
  0.60 cosine apart, unrelated ones about 0.0.
* Maps an accelerator to the ggml backend of the same name (CUDA, ROCm, Vulkan,
  Metal), puts the model on exactly that ggml device, and refuses when ggml
  lists no such device. The CPU request puts no layer on a GPU.
* **Findings that cost time and are guarded in `cggf`:**
  * ggml *aborts the process* (`GGML_ASSERT`, signal 6, not a Rust panic) when
    one batch holds sequences of different lengths for a pooled embedding
    model. `cggf` decodes rows in groups of equal length.
  * The same for a row longer than the model's trained context. `cggf` checks.
  * A context borrows its model, so `cggf` creates the context for each call.
* **Not verified here:** every GPU path of ggml. The Vulkan build stops in
  cmake (`Could NOT find Vulkan (missing: Vulkan_INCLUDE_DIR)`): the loader and
  `glslc` are installed, the Vulkan headers (a system package) are not, and no
  system packages are to be installed. CUDA, ROCm and Metal were not tried.
  ggml's device list, which `cggf` uses, also reports memory per device
  (including NVIDIA, which sysfs does not); that is unexercised without a GPU
  build.

## MLX

| route | licence | reaches | what a build needs | verdict |
|---|---|---|---|---|
| **`mlx-rs` 0.34.0** over `mlx-sys` 0.7.0 over **mlx-c** over **MLX v0.32.2** (pinned by mlx-sys) | `mlx-rs`, `mlx-sys`: MIT OR Apache-2.0; mlx-c: MIT; MLX: MIT (Apple) | Apple GPU through Metal (default feature `metal`), Accelerate on the CPU (default feature `accelerate`); docs.rs targets are Apple only | cmake builds mlx-c and MLX; `metal` needs Apple's Metal toolchain (Xcode) and puts `mlx.metallib` in `~/.mlx/lib/<key>/` | **read, not built**: this is the route for `cmlx` on a Mac |
| MLX itself on Linux | MIT | upstream ships CPU and CUDA builds for Linux (`pip install mlx[cpu]`, `mlx[cuda]`) | | read from the MLX README; whether `mlx-sys` builds MLX for Linux (`default-features = false`) was **not tried** and is not claimed |
| `candle` with its Metal backend | MIT OR Apache-2.0 | Apple GPU | Xcode | not MLX; same per-architecture limitation as for GGUF |

What the sources show about the Rust side: `mlx-sys` generates bindings for the
whole of mlx-c, including `export.h`, so `mlx_imported_function_new` and
`mlx_imported_function_apply[_kwargs]` can be called; `mlx-rs` (the safe API)
has no wrapper for them (searched `src/`), it offers arrays, ops, `nn`,
quantisation, safetensors loading (`load_safetensors`) and `metal.rs`.

### What `cmlx` is today

The interface (`id`, `format`, accelerators `metal` and `cpu`), the rule for
where MLX applies (`cmlx::applies`: macOS on aarch64, which is
`Platform::apple_silicon`), `Cmlx::platform_reason` (a readable "not available
on this platform"), and `available`/`open` that answer with that reason. It
type-checks for `aarch64-apple-darwin` and `x86_64-pc-windows-msvc`
(`cargo check -p cmlx --target ...`, measured). Nothing in it runs MLX.

### What remains for someone on a Mac

1. Add a `mlx` feature and a target-gated dependency on `mlx-sys` (or
   `mlx-rs` plus its own wrapper for the export API) under
   `cfg(all(target_os = "macos", target_arch = "aarch64"))`.
2. `Cmlx::available`: `Ok(())` for `Metal` when a Metal device exists and for
   `Cpu` always, with the build error text as the reason otherwise.
3. `Cmlx::open`: `mlx_imported_function_new(file)` on a `.mlxfn` file; wrap
   `mlx_imported_function_apply_kwargs` as `Session::run` (named inputs map to
   the kwargs variant), converting `chws::Tensor` to `mlx_array` and back;
   `Session::inputs/outputs` from the exported function's signature.
4. Decide the file convention: one `.mlxfn` per exported function, produced
   once from Python (`mx.export_function`) by the library that offers the
   model. Without it MLX offers only weights, and the library must carry the
   architecture in Rust.
5. Run `chws::conformance::run_suite` with the library's cases on `Metal`
   against `Cpu`, and record the numbers here.
6. Add the accelerator-to-stream mapping (`mx.set_default_device`: the GPU
   stream or the CPU stream) in `open`, and the memory budget: Apple silicon
   shares memory, so `Hardware::gpu_memory_budget` already answers with the
   RAM.

## Not in scope of the survey

`ort` (ONNX Runtime) is cnnx's route and is described in cmbd's
`docs/accelerators.md`, which is the measured source for the execution
providers; cnnx lifts its table unchanged. `burn`, `tract`, `wonnx` and other
Rust runtimes were not surveyed.
