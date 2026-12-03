// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The one place that decides which accelerator runs a model.
//!
//! [`select`] walks the [`plan`] for a request. For every accelerator the
//! [`Backend`] can drive it asks whether the build has it and whether the
//! machine has the hardware, opens the model, and runs the caller's `verify`
//! function on the opened [`Session`] (the canary: an input whose output is
//! known). The first one that opens and verifies is chosen; everything before
//! it is recorded in the [`Selection`] with the reason. A failing or panicking
//! accelerator is a recorded attempt, never an error, unless the request was
//! strict and nothing was left to try.
//!
//! Nothing here knows about a runtime: tests drive it with fake back ends.

use crate::backend::{Backend, OpenOptions, Session};
use crate::device::{Accelerator, DeviceRequest, Platform, plan};
use crate::format::Format;
use crate::probe::Presence;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::Duration;

/// What became of one accelerator the plan tried.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Opened and verified: this one runs the model. Holds the verification
    /// detail (for example the canary agreement).
    Chosen(String),
    /// The back end has no code for it (only recorded for a named accelerator).
    Unsupported,
    /// This build has no code or no runtime support for it; holds the reason.
    NotCompiled(String),
    /// The machine has no such hardware (skipped without opening).
    NoHardware,
    /// Opening failed or panicked.
    OpenFailed(String),
    /// It opened but its output was wrong; it is refused.
    Refused(String),
    /// Not tried because an earlier accelerator was chosen.
    NotNeeded,
}

#[derive(Clone, Debug)]
pub struct Attempt {
    pub accelerator: Accelerator,
    pub outcome: Outcome,
    /// Time spent opening and verifying (zero when skipped).
    pub elapsed: Duration,
}

/// The record of a selection: what was asked, what was chosen, and why every
/// accelerator before it was not.
#[derive(Clone, Debug)]
pub struct Selection {
    pub backend: &'static str,
    pub format: Format,
    pub request: DeviceRequest,
    /// `None` only in the record of a failed selection.
    pub chosen: Option<Accelerator>,
    pub attempts: Vec<Attempt>,
}

impl Selection {
    /// True when the chosen accelerator is not the first the plan wanted.
    pub fn fell_back(&self) -> bool {
        self.attempts
            .first()
            .is_some_and(|a| Some(a.accelerator) != self.chosen)
    }

    /// One line per attempt, ending in the verdict.
    pub fn why(&self) -> String {
        let mut s = String::new();
        for a in &self.attempts {
            let line = match &a.outcome {
                Outcome::Chosen(d) => format!("{}: chosen ({d})", a.accelerator),
                Outcome::Unsupported => {
                    format!("{}: {} cannot drive this", a.accelerator, self.backend)
                }
                Outcome::NotCompiled(r) => {
                    format!("{}: not available in this build: {r}", a.accelerator)
                }
                Outcome::NoHardware => format!("{}: no such hardware found", a.accelerator),
                Outcome::OpenFailed(e) => format!("{}: failed to open: {e}", a.accelerator),
                Outcome::Refused(e) => format!("{}: refused, wrong output: {e}", a.accelerator),
                Outcome::NotNeeded => continue,
            };
            s.push_str(&line);
            s.push('\n');
        }
        match self.chosen {
            Some(c) => s.push_str(&format!(
                "{} ({}), request {}: running on {c}",
                self.backend, self.format, self.request
            )),
            None => s.push_str(&format!(
                "{} ({}), request {}: nothing could run",
                self.backend, self.format, self.request
            )),
        }
        s
    }
}

impl fmt::Display for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.why())
    }
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".into())
}

/// `Instant` panics at run time on wasm32-unknown-unknown; time is simply not
/// measured there.
struct Stopwatch(#[cfg(not(target_arch = "wasm32"))] std::time::Instant);

impl Stopwatch {
    fn start() -> Stopwatch {
        #[cfg(not(target_arch = "wasm32"))]
        return Stopwatch(std::time::Instant::now());
        #[cfg(target_arch = "wasm32")]
        Stopwatch()
    }

    fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        return self.0.elapsed();
        #[cfg(target_arch = "wasm32")]
        Duration::ZERO
    }
}

/// Choose and open an accelerator for `request`.
///
/// `verify` receives the opened session and returns `Ok(detail)` when its
/// output is right and `Err(why)` when it is not. A library that opens several
/// model files (an encoder and a decoder) selects on the first and opens the
/// others on [`Selection::chosen`] with [`Backend::open`].
///
/// The error value carries the full [`Selection`] (with `chosen == None`); it
/// happens only for a strict request, or on a platform where even the CPU
/// failed.
pub fn select(
    request: DeviceRequest,
    platform: Platform,
    backend: &dyn Backend,
    model: &Path,
    opts: &OpenOptions,
    verify: &dyn Fn(&dyn Session) -> Result<String, String>,
) -> Result<(Box<dyn Session>, Selection), Selection> {
    let strict = request.strict();
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut found: Option<Box<dyn Session>> = None;
    let supported = backend.accelerators();
    for acc in plan(request, platform) {
        let record = |outcome, elapsed| Attempt {
            accelerator: acc,
            outcome,
            elapsed,
        };
        if found.is_some() {
            attempts.push(record(Outcome::NotNeeded, Duration::ZERO));
            continue;
        }
        if !supported.contains(&acc) {
            // The plan is for every back end; only a named accelerator is
            // worth a line when this one cannot drive it.
            if strict {
                attempts.push(record(Outcome::Unsupported, Duration::ZERO));
            }
            continue;
        }
        let avail = catch_unwind(AssertUnwindSafe(|| backend.available(acc)))
            .unwrap_or_else(|p| Err(format!("panic: {}", panic_text(p))));
        if let Err(reason) = avail {
            attempts.push(record(Outcome::NotCompiled(reason), Duration::ZERO));
            continue;
        }
        // A named accelerator is tried even when the cheap look finds no
        // hardware: the look can be wrong (containers, remote adapters).
        // The CPU is always tried.
        if !strict && acc != Accelerator::Cpu && backend.presence(acc, platform) == Presence::Absent
        {
            attempts.push(record(Outcome::NoHardware, Duration::ZERO));
            continue;
        }
        let t0 = Stopwatch::start();
        let tried = catch_unwind(AssertUnwindSafe(|| {
            let session = backend
                .open(model, acc, opts)
                .map_err(Outcome::OpenFailed)?;
            match verify(session.as_ref()) {
                Ok(detail) => Ok((session, detail)),
                Err(why) => Err(Outcome::Refused(why)),
            }
        }));
        let elapsed = t0.elapsed();
        match tried {
            Ok(Ok((session, detail))) => {
                attempts.push(record(Outcome::Chosen(detail), elapsed));
                found = Some(session);
            }
            Ok(Err(outcome)) => attempts.push(record(outcome, elapsed)),
            Err(p) => attempts.push(record(
                Outcome::OpenFailed(format!("panic: {}", panic_text(p))),
                elapsed,
            )),
        }
    }
    let chosen = attempts
        .iter()
        .find(|a| matches!(a.outcome, Outcome::Chosen(_)))
        .map(|a| a.accelerator);
    let selection = Selection {
        backend: backend.id(),
        format: backend.format(),
        request,
        chosen,
        attempts,
    };
    match found {
        Some(r) => Ok((r, selection)),
        None => Err(selection),
    }
}

/// A fake back end for tests of this crate and of libraries on top of it:
/// scripted availability, presence and behaviour per accelerator, no runtime.
pub mod fake {
    use super::*;
    use crate::tensor::{Tensor, TensorInfo};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// What opening an accelerator does.
    #[derive(Clone, Debug)]
    pub enum Behaviour {
        /// Opens; every run returns `[value]` as output `y`, shape `[1]`.
        Works(f32),
        Fails(&'static str),
        Panics,
    }

    /// A session that answers every run with one fixed value.
    pub struct Fixed(pub f32);

    impl Session for Fixed {
        fn inputs(&self) -> Vec<TensorInfo> {
            vec![]
        }
        fn outputs(&self) -> Vec<TensorInfo> {
            vec![]
        }
        fn run(
            &self,
            _inputs: &[(&str, &Tensor)],
            _outputs: &[&str],
        ) -> Result<Vec<(String, Tensor)>, String> {
            Ok(vec![(
                "y".to_string(),
                Tensor::f32(vec![1], vec![self.0]).map_err(|e| e.to_string())?,
            )])
        }
    }

    pub struct FakeBackend {
        pub format: Format,
        pub supported: &'static [Accelerator],
        pub compiled: Vec<Accelerator>,
        pub present: HashMap<Accelerator, Presence>,
        pub behaviour: HashMap<Accelerator, Behaviour>,
        pub opened: Mutex<Vec<Accelerator>>,
    }

    impl FakeBackend {
        /// An ONNX-shaped fake that drives every accelerator listed in `items`.
        pub fn new(items: &[(Accelerator, Presence, Behaviour)]) -> Self {
            FakeBackend {
                format: Format::Onnx,
                supported: &Accelerator::ALL,
                compiled: items.iter().map(|i| i.0).collect(),
                present: items.iter().map(|i| (i.0, i.1)).collect(),
                behaviour: items.iter().map(|i| (i.0, i.2.clone())).collect(),
                opened: Default::default(),
            }
        }

        pub fn opened(&self) -> Vec<Accelerator> {
            self.opened.lock().unwrap().clone()
        }
    }

    impl Backend for FakeBackend {
        fn id(&self) -> &'static str {
            "fake"
        }
        fn format(&self) -> Format {
            self.format
        }
        fn accelerators(&self) -> &'static [Accelerator] {
            self.supported
        }
        fn available(&self, a: Accelerator) -> Result<(), String> {
            if self.compiled.contains(&a) {
                Ok(())
            } else {
                Err("not built".into())
            }
        }
        fn presence(&self, a: Accelerator, _p: Platform) -> Presence {
            self.present.get(&a).copied().unwrap_or(Presence::Unknown)
        }
        fn open(
            &self,
            _model: &Path,
            a: Accelerator,
            _opts: &OpenOptions,
        ) -> Result<Box<dyn Session>, String> {
            self.opened.lock().unwrap().push(a);
            match &self.behaviour[&a] {
                Behaviour::Works(v) => Ok(Box::new(Fixed(*v))),
                Behaviour::Fails(why) => Err(why.to_string()),
                Behaviour::Panics => panic!("driver exploded"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::*;
    use super::*;
    use crate::device::Os;

    const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };

    /// Accepts output equal to 1.0 only.
    fn verify(s: &dyn Session) -> Result<String, String> {
        let out = s.run(&[], &[])?;
        let v = out[0].1.as_f32().unwrap()[0];
        if (v - 1.0).abs() < 1e-6 {
            Ok("canary ok".into())
        } else {
            Err(format!("got {v}"))
        }
    }

    fn go(req: DeviceRequest, b: &FakeBackend) -> Result<(Box<dyn Session>, Selection), Selection> {
        select(
            req,
            LINUX,
            b,
            Path::new("m"),
            &OpenOptions::default(),
            &verify,
        )
    }

    use Accelerator::*;
    use Behaviour::*;
    use Presence::*;

    #[test]
    fn auto_takes_the_best_that_works() {
        let b = FakeBackend::new(&[
            (Cuda, Present, Works(1.0)),
            (WebGpu, Present, Works(1.0)),
            (Cpu, Present, Works(1.0)),
        ]);
        let (_, s) = go(DeviceRequest::Auto, &b).unwrap();
        assert_eq!(s.chosen, Some(Cuda));
        assert!(!s.fell_back());
        assert_eq!(b.opened(), vec![Cuda], "nothing after the winner is opened");
    }

    #[test]
    fn falls_back_step_by_step_to_the_cpu() {
        let b = FakeBackend::new(&[
            (Cuda, Present, Fails("libcudart.so.13 not found")),
            (WebGpu, Present, Panics),
            (OpenVinoNpu, Unknown, Works(0.5)), // wrong output
            (Cpu, Present, Works(1.0)),
        ]);
        let (_, s) = go(DeviceRequest::Auto, &b).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert!(s.fell_back());
        let by = |a: Accelerator| {
            s.attempts
                .iter()
                .find(|x| x.accelerator == a)
                .unwrap()
                .outcome
                .clone()
        };
        assert!(matches!(by(Cuda), Outcome::OpenFailed(e) if e.contains("libcudart")));
        assert!(matches!(by(WebGpu), Outcome::OpenFailed(e) if e.contains("driver exploded")));
        assert!(matches!(by(OpenVinoNpu), Outcome::Refused(e) if e.contains("0.5")));
        // OpenVinoGpu is not built in this fake.
        assert!(matches!(by(OpenVinoGpu), Outcome::NotCompiled(_)));
        assert!(matches!(by(Cpu), Outcome::Chosen(_)));
        let why = s.why();
        assert!(why.contains("cuda: failed to open"));
        assert!(why.contains("openvino-npu: refused"));
        assert!(
            why.ends_with("fake (onnx), request auto: running on cpu"),
            "{why}"
        );
    }

    #[test]
    fn missing_hardware_is_skipped_without_opening() {
        let b = FakeBackend::new(&[
            (Cuda, Absent, Works(1.0)),
            (WebGpu, Absent, Works(1.0)),
            (Cpu, Present, Works(1.0)),
        ]);
        let (_, s) = go(DeviceRequest::Auto, &b).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(b.opened(), vec![Cpu]);
        assert_eq!(s.attempts[0].outcome, Outcome::NoHardware);
    }

    #[test]
    fn an_absent_accelerator_never_fails_the_call() {
        let b = FakeBackend::new(&[(Cpu, Present, Works(1.0))]);
        for req in [DeviceRequest::Auto, DeviceRequest::Gpu, DeviceRequest::Npu] {
            let (_, s) = go(req, &b).unwrap();
            assert_eq!(s.chosen, Some(Cpu), "{req}");
        }
    }

    #[test]
    fn gpu_request_tries_gpus_only_then_the_cpu() {
        let b = FakeBackend::new(&[
            (OpenVinoNpu, Present, Works(1.0)),
            (Cpu, Present, Works(1.0)),
        ]);
        let (_, s) = go(DeviceRequest::Gpu, &b).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert!(!b.opened().contains(&OpenVinoNpu));
    }

    #[test]
    fn npu_request_finds_the_npu() {
        let b = FakeBackend::new(&[
            (WebGpu, Present, Works(1.0)),
            (OpenVinoNpu, Unknown, Works(1.0)),
            (Cpu, Present, Works(1.0)),
        ]);
        let (_, s) = go(DeviceRequest::Npu, &b).unwrap();
        assert_eq!(s.chosen, Some(OpenVinoNpu));
    }

    #[test]
    fn forcing_a_device_uses_only_that_device() {
        let b = FakeBackend::new(&[
            (Cuda, Present, Works(1.0)),
            (WebGpu, Present, Works(1.0)),
            (Cpu, Present, Works(1.0)),
        ]);
        let (_, s) = go(DeviceRequest::Only(WebGpu), &b).unwrap();
        assert_eq!(s.chosen, Some(WebGpu));
        assert_eq!(b.opened(), vec![WebGpu]);
        assert_eq!(s.attempts.len(), 1);
    }

    #[test]
    fn a_forced_device_that_fails_is_an_error_not_a_fallback() {
        let b = FakeBackend::new(&[
            (WebGpu, Present, Fails("no adapter")),
            (Cpu, Present, Works(1.0)),
        ]);
        let s = go(DeviceRequest::Only(WebGpu), &b)
            .err()
            .expect("strict request fails");
        assert_eq!(s.chosen, None);
        assert!(s.why().contains("no adapter"));
        assert!(!b.opened().contains(&Cpu));
    }

    #[test]
    fn a_forced_device_is_tried_even_when_the_look_finds_no_hardware() {
        let b = FakeBackend::new(&[(Cuda, Absent, Works(1.0))]);
        let (_, s) = go(DeviceRequest::Only(Cuda), &b).unwrap();
        assert_eq!(s.chosen, Some(Cuda));
    }

    #[test]
    fn a_forced_device_not_in_the_build_says_so() {
        let b = FakeBackend::new(&[(Cpu, Present, Works(1.0))]);
        let s = go(DeviceRequest::Only(Cuda), &b).err().unwrap();
        assert!(matches!(s.attempts[0].outcome, Outcome::NotCompiled(_)));
        assert!(s.why().contains("not available in this build: not built"));
    }

    #[test]
    fn a_forced_device_the_backend_cannot_drive_says_so() {
        let mut b = FakeBackend::new(&[(Cpu, Present, Works(1.0))]);
        b.supported = &[Cpu];
        let s = go(DeviceRequest::Only(Metal), &b).err().unwrap();
        assert_eq!(s.attempts[0].outcome, Outcome::Unsupported);
        assert!(s.why().contains("metal: fake cannot drive this"));
        // The same plan without a strict request skips it silently.
        let (_, s) = go(DeviceRequest::Auto, &b).unwrap();
        assert!(!s.why().contains("cannot drive"));
    }

    #[test]
    fn forcing_the_cpu_never_touches_an_accelerator() {
        let b = FakeBackend::new(&[(Cuda, Present, Panics), (Cpu, Present, Works(1.0))]);
        let (_, s) = go(DeviceRequest::Only(Cpu), &b).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(b.opened(), vec![Cpu]);
    }

    #[test]
    fn refused_output_is_never_used() {
        // A GPU that returns garbage must lose to a slower correct CPU.
        let b = FakeBackend::new(&[(WebGpu, Present, Works(0.0)), (Cpu, Present, Works(1.0))]);
        let (r, s) = go(DeviceRequest::Auto, &b).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(r.run(&[], &[]).unwrap()[0].1.as_f32().unwrap()[0], 1.0);
    }
}
