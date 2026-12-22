// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The back-end interface.
//!
//! A [`Backend`] is one way of running one model file format (ONNX, GGUF, MLX).
//! It says which accelerators it can drive and whether this build and runtime
//! can drive them now, and it opens a model file on one accelerator as a
//! [`Session`]. A session takes named tensors in and gives named tensors out;
//! it knows nothing about what the model is for. An embedder, a speech
//! recogniser and a speech synthesiser are all this: token ids or audio in,
//! vectors, text ids or audio out, and the library on top owns the
//! tokenisation, framing and decoding loops.
//!
//! Choosing between accelerators is [`crate::select`]; choosing between formats
//! is [`crate::format`].

use crate::device::{Accelerator, Platform};
use crate::format::Format;
use crate::probe::Presence;
use crate::tensor::{Tensor, TensorInfo};
use std::path::{Path, PathBuf};

/// An opened model on one accelerator.
pub trait Session: Send + Sync {
    /// The model's inputs, as far as the file says.
    fn inputs(&self) -> Vec<TensorInfo>;
    /// The model's outputs.
    fn outputs(&self) -> Vec<TensorInfo>;
    /// Run once. `outputs` names the outputs wanted; empty means all of them.
    /// Unknown or missing names are an `Err`, never a panic.
    fn run(
        &self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String>;

    /// [`Session::run`] that takes the tensors by value, so a back end may move
    /// their buffers into its runtime instead of copying them. The default
    /// borrows and calls `run`. Same results either way.
    fn run_owned(
        &self,
        inputs: Vec<(String, Tensor)>,
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String> {
        self.run(&crate::tensor::named_refs(&inputs), outputs)
    }

    /// The name of the space this session's vectors live in, where the back
    /// end says it (an embedder): the model file and the engine build. Vectors
    /// of two names are never compared or stored together; a store that holds
    /// another name is rebuilt. It is not the device: devices agree within a
    /// [`Tolerance`](crate::conformance::Tolerance). `Ok(None)` where the back
    /// end names none. The first call may read the whole model file.
    fn space(&self) -> Result<Option<String>, String> {
        Ok(None)
    }

    /// Finish and return the runtime's profile of every run so far (JSON), when
    /// profiling was asked for in [`OpenOptions::profile`].
    fn end_profile(&self) -> Option<String> {
        None
    }
}

/// How to open a model.
#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
    /// CPU threads of the runtime (0 lets it decide).
    pub threads: usize,
    /// Write a runtime profile with this file name prefix, where supported.
    pub profile: Option<PathBuf>,
}

/// One way of running one model format. Implemented by `cnnx`, `cggf`, `cmlx`.
pub trait Backend: Send + Sync {
    /// Short stable name (`cnnx`).
    fn id(&self) -> &'static str;

    /// The model file format this back end runs.
    fn format(&self) -> Format;

    /// Every accelerator this back end has code for. A request for another one
    /// is skipped by `auto` and refused when named.
    fn accelerators(&self) -> &'static [Accelerator];

    /// Whether this build and runtime can drive `a` right now (feature compiled
    /// in, provider present in the loaded runtime). `Err` carries the reason in
    /// words. Must not panic when a runtime library is missing; that is
    /// "not available".
    fn available(&self, a: Accelerator) -> Result<(), String>;

    /// A cheap look for the hardware, without opening anything.
    fn presence(&self, a: Accelerator, platform: Platform) -> Presence {
        crate::probe::presence(a, platform)
    }

    /// Open the model file at `model` on `a`.
    fn open(
        &self,
        model: &Path,
        a: Accelerator,
        opts: &OpenOptions,
    ) -> Result<Box<dyn Session>, String>;
}
