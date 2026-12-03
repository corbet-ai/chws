// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! chws: the hardware selector for local models.
//!
//! The common layer below libraries that run a model on the user's own
//! machine. It probes the hardware, picks the model file format and the device
//! with a readable reason, falls back step by step to the CPU, and keeps the
//! model files in one verified store. It does not select models or know what a
//! model is for; the libraries on top (an embedder, a speech recogniser, a
//! speech synthesiser) own that.
//!
//! - [`device`]: the device request (`auto | gpu | npu | cpu | <name>`) and the
//!   order of accelerators to try.
//! - [`probe`]: what the machine has, without root and without opening a driver.
//! - [`backend`]: the interface a back end (`cnnx`, `cggf`, `cmlx`) implements.
//! - [`select`]: choose and open an accelerator, with a canary and a record.
//! - [`format`]: choose among ONNX, GGUF and MLX files and their precisions.
//! - [`store`]: the model directory, explicit fetch, checksums, offline use.
//! - [`conformance`]: the tests a back end runs to show its devices agree.
//!
//! The crate has no heavy dependency and builds for `wasm32-unknown-unknown`.
//! Fetching over HTTPS is behind the `download` feature.

pub mod backend;
pub mod conformance;
pub mod device;
pub mod format;
pub mod probe;
pub mod select;
pub mod store;
pub mod tensor;

pub use backend::{Backend, OpenOptions, Session};
pub use device::{
    Accelerator, AutoPolicy, DeviceRequest, Kind, Os, Platform, UnknownDevice, plan, plan_with,
};
pub use format::{
    Choice, DEFAULT_RULES, Format, Machine, NoOffer, Offer, Opened, Precision, Ranking, Rule,
    choose, open_best, open_best_with,
};
pub use probe::{Hardware, Presence, Vendor};
pub use select::{
    Attempt, ModelSet, Outcome, SelectOptions, Selection, select, select_set, select_with,
};
pub use store::{FileSpec, Pack, Source, Store, StoreError};
pub use tensor::{DType, Data, Tensor, TensorInfo, named_refs};
