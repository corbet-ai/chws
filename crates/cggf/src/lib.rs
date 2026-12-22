// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cggf: the GGUF back end of chws.
//!
//! GGUF files are run by ggml (llama.cpp) through the `llama-cpp-2` crate,
//! behind the `llama` feature: ggml is compiled from source by cmake, so the
//! feature needs cmake, a C++ compiler and libclang (for bindgen). Without the
//! feature this crate builds anywhere, every accelerator answers "not
//! available in this build", and the format rules skip GGUF.
//!
//! What a session is here. A GGUF file holds weights and a vocabulary, not a
//! graph; ggml knows the architectures itself. So this back end serves the two
//! tasks that fit "tensors in, tensors out" for every architecture alike.
//!
//! An **embedding model** (its file says how it pools):
//!
//! | input | type | shape |
//! |---|---|---|
//! | `input_ids` | i64 | `[batch, length]` token ids of the file's own vocabulary |
//! | `attention_mask` (optional) | i64 | `[batch, length]`, tokens with 0 are left out |
//!
//! | output | type | shape |
//! |---|---|---|
//! | `embedding` | f32 | `[batch, n_embd]`, pooled as the model says (mean, CLS, last) |
//!
//! An embedding session names the space of its vectors
//! ([`Session::space`](chws::Session::space)): the SHA-256 of the model file
//! and the engine build. Vectors of another name are not comparable; llama.cpp
//! builds do differ. A llama.cpp that does not say it is the pinned commit (built
//! without its git history, or changed) gives an error instead of a name.
//!
//! A **language model**, asked which token it would write next:
//!
//! | input | type | shape |
//! |---|---|---|
//! | `input_ids` | i64 | `[1, length]`, one prompt per call |
//! | `attention_mask` (optional) | i64 | `[1, length]` |
//! | `answer_ids` | i64 | `[answers]`, the tokens to score |
//!
//! | output | type | shape |
//! |---|---|---|
//! | `answer_logprobs` | f32 | `[1, answers]`, log-softmax over the whole vocabulary after the last prompt token |
//!
//! The vocabulary is the file's: [`GgufSession::tokenize`] gets ids, and
//! [`GgufVocab`] reads it without the weights. No text is generated, and
//! speech models in GGUF are not covered; see `docs/BACKENDS.md`.
//!
//! Which accelerator runs: ggml reports its devices; an accelerator maps to
//! the ggml backend of the same name (CUDA, ROCm, Vulkan, Metal), the model is
//! put on exactly that device, and the CPU request puts nothing on any GPU.

#[cfg(feature = "llama")]
mod llama;

#[cfg(feature = "llama")]
pub use llama::{Cggf, GgufSession, GgufVocab, devices};

#[cfg(not(feature = "llama"))]
mod stub {
    use chws::{Accelerator, Backend, Format, OpenOptions, Session};
    use std::path::Path;

    /// The GGUF back end, built without ggml: it opens nothing.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Cggf;

    impl Cggf {
        pub fn new() -> Cggf {
            Cggf
        }
    }

    impl Backend for Cggf {
        fn id(&self) -> &'static str {
            "cggf"
        }
        fn format(&self) -> Format {
            Format::Gguf
        }
        fn accelerators(&self) -> &'static [Accelerator] {
            crate::ACCELERATORS
        }
        fn available(&self, _a: Accelerator) -> Result<(), String> {
            Err("cggf was built without the `llama` feature (ggml is not compiled in)".into())
        }
        fn open(
            &self,
            _model: &Path,
            a: Accelerator,
            _opts: &OpenOptions,
        ) -> Result<Box<dyn Session>, String> {
            Err(format!("{a}: cggf was built without the `llama` feature"))
        }
    }
}

#[cfg(not(feature = "llama"))]
pub use stub::Cggf;

use chws::Accelerator;

/// What ggml can drive, by the backends it has.
pub(crate) const ACCELERATORS: &[Accelerator] = &[
    Accelerator::Cpu,
    Accelerator::Cuda,
    Accelerator::Rocm,
    Accelerator::Vulkan,
    Accelerator::Metal,
];

/// The name ggml gives the backend that drives `a`; `None` for the CPU.
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(crate) fn ggml_backend_names(a: Accelerator) -> &'static [&'static str] {
    match a {
        Accelerator::Cuda => &["CUDA"],
        Accelerator::Rocm => &["ROCm", "HIP"],
        Accelerator::Vulkan => &["Vulkan"],
        Accelerator::Metal => &["Metal", "MTL"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chws::Backend;

    #[test]
    fn the_back_end_says_what_it_is() {
        let b = Cggf::new();
        assert_eq!(b.id(), "cggf");
        assert_eq!(b.format(), chws::Format::Gguf);
        assert!(b.accelerators().contains(&Accelerator::Cpu));
        assert!(!b.accelerators().contains(&Accelerator::WebGpu));
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn without_ggml_nothing_is_available_and_the_reason_is_readable() {
        let b = Cggf::new();
        for a in b.accelerators() {
            assert!(b.available(*a).unwrap_err().contains("`llama` feature"));
        }
        let e = b
            .open(
                std::path::Path::new("x.gguf"),
                Accelerator::Cpu,
                &chws::OpenOptions::default(),
            )
            .err()
            .unwrap();
        assert!(e.contains("llama"), "{e}");
    }

    #[test]
    fn ggml_names_are_mapped() {
        assert_eq!(ggml_backend_names(Accelerator::Vulkan), ["Vulkan"]);
        assert!(ggml_backend_names(Accelerator::Cpu).is_empty());
    }
}
