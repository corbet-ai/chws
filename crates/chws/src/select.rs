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
use crate::device::{Accelerator, AutoPolicy, DeviceRequest, Platform, plan_with};
use crate::format::Format;
use crate::probe::Presence;
use crate::tensor::Tensor;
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
    /// What `auto` meant for this model. Only matters when `request` is `auto`.
    pub policy: AutoPolicy,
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
        let request = if self.request == DeviceRequest::Auto
            && self.policy != AutoPolicy::AcceleratorsFirst
        {
            format!("auto (policy: {})", self.policy.describe())
        } else {
            self.request.to_string()
        };
        match self.chosen {
            Some(c) => s.push_str(&format!(
                "{} ({}), request {request}: running on {c}",
                self.backend, self.format
            )),
            None => s.push_str(&format!(
                "{} ({}), request {request}: nothing could run",
                self.backend, self.format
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

/// Options of a selection beyond the request.
#[derive(Clone, Copy, Debug, Default)]
pub struct SelectOptions {
    /// What `auto` means for this model.
    pub auto: AutoPolicy,
}

/// Choose and open an accelerator for `request`.
///
/// `verify` receives the opened session and returns `Ok(detail)` when its
/// output is right and `Err(why)` when it is not. For a model of several files
/// use [`select_set`], which opens and checks them all on one accelerator.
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
    select_with(
        request,
        platform,
        backend,
        model,
        opts,
        &SelectOptions::default(),
        verify,
    )
}

/// [`select`] with the model's own `auto` policy. The record still says what
/// the caller asked (`auto`) and names the policy that shaped the plan.
pub fn select_with(
    request: DeviceRequest,
    platform: Platform,
    backend: &dyn Backend,
    model: &Path,
    opts: &OpenOptions,
    so: &SelectOptions,
    verify: &dyn Fn(&dyn Session) -> Result<String, String>,
) -> Result<(Box<dyn Session>, Selection), Selection> {
    walk(request, platform, backend, so, &|a| {
        let session = backend.open(model, a, opts).map_err(Outcome::OpenFailed)?;
        match verify(session.as_ref()) {
            Ok(detail) => Ok((session, detail)),
            Err(why) => Err(Outcome::Refused(why)),
        }
    })
}

/// Several model files opened on one accelerator, by part name.
pub struct ModelSet {
    parts: Vec<(String, Box<dyn Session>)>,
}

impl ModelSet {
    /// The session of one part.
    pub fn get(&self, part: &str) -> Option<&dyn Session> {
        self.parts
            .iter()
            .find(|(n, _)| n == part)
            .map(|(_, s)| s.as_ref())
    }

    /// The part names, in the order they were given.
    pub fn names(&self) -> Vec<&str> {
        self.parts.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// Run one part; an unknown part is an `Err`.
    pub fn run(
        &self,
        part: &str,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String> {
        self.get(part)
            .ok_or_else(|| {
                format!(
                    "the model set has no part {part:?}; its parts are {:?}",
                    self.names()
                )
            })?
            .run(inputs, outputs)
    }

    /// Take the sessions apart, in order.
    pub fn into_parts(self) -> Vec<(String, Box<dyn Session>)> {
        self.parts
    }
}

/// Select an accelerator for a model of several files (an encoder and a
/// decoder, six ONNX files of a speech model) as one unit.
///
/// For every accelerator the plan tries, **all** files are opened on it, and
/// `verify` then runs over the whole set (a canary through the chain) and
/// learns which accelerator is being tried. A file that fails to open, or a
/// chain that gives wrong numbers, refuses that accelerator for the whole set
/// and the next one is tried; the files never end up on different devices.
/// The failing part is named in the record.
pub fn select_set(
    request: DeviceRequest,
    platform: Platform,
    backend: &dyn Backend,
    files: &[(&str, &Path)],
    opts: &OpenOptions,
    so: &SelectOptions,
    verify: &dyn Fn(&ModelSet, Accelerator) -> Result<String, String>,
) -> Result<(ModelSet, Selection), Selection> {
    walk(request, platform, backend, so, &|a| {
        let mut parts = Vec::with_capacity(files.len());
        for (name, path) in files {
            let s = backend
                .open(path, a, opts)
                .map_err(|e| Outcome::OpenFailed(format!("{name}: {e}")))?;
            parts.push((name.to_string(), s));
        }
        let set = ModelSet { parts };
        match verify(&set, a) {
            Ok(detail) => Ok((set, detail)),
            Err(why) => Err(Outcome::Refused(why)),
        }
    })
}

/// The walk over the plan, shared by every form of selection. `try_one` opens
/// and verifies whatever is being selected on one accelerator.
fn walk<T>(
    request: DeviceRequest,
    platform: Platform,
    backend: &dyn Backend,
    so: &SelectOptions,
    try_one: &dyn Fn(Accelerator) -> Result<(T, String), Outcome>,
) -> Result<(T, Selection), Selection> {
    let strict = request.strict();
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut found: Option<T> = None;
    let supported = backend.accelerators();
    for acc in plan_with(request, platform, so.auto) {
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
        let tried = catch_unwind(AssertUnwindSafe(|| try_one(acc)));
        let elapsed = t0.elapsed();
        match tried {
            Ok(Ok((value, detail))) => {
                attempts.push(record(Outcome::Chosen(detail), elapsed));
                found = Some(value);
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
        policy: so.auto,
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
        /// Opening the file with this name fails on this accelerator.
        pub fail_files: Vec<(Accelerator, &'static str)>,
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
                fail_files: Vec::new(),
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
            model: &Path,
            a: Accelerator,
            _opts: &OpenOptions,
        ) -> Result<Box<dyn Session>, String> {
            self.opened.lock().unwrap().push(a);
            if self
                .fail_files
                .iter()
                .any(|(fa, f)| *fa == a && model.file_name().is_some_and(|n| n.to_str() == Some(f)))
            {
                return Err(format!("{} does not run on {a}", model.display()));
            }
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

    #[test]
    fn cpu_first_tries_the_cpu_and_keeps_the_accelerators_as_fallback() {
        let b = FakeBackend::new(&[(Cuda, Present, Works(1.0)), (Cpu, Present, Works(1.0))]);
        let so = SelectOptions {
            auto: AutoPolicy::CpuFirst,
        };
        let (_, s) = select_with(
            DeviceRequest::Auto,
            LINUX,
            &b,
            Path::new("m"),
            &OpenOptions::default(),
            &so,
            &verify,
        )
        .unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(b.opened(), vec![Cpu], "the GPU was never opened");
        assert_eq!(s.request, DeviceRequest::Auto);
        assert!(
            s.why()
                .ends_with("fake (onnx), request auto (policy: cpu first): running on cpu"),
            "{}",
            s.why()
        );

        // A CPU that gives wrong numbers still falls back to an accelerator.
        let b = FakeBackend::new(&[(Cuda, Present, Works(1.0)), (Cpu, Present, Works(0.0))]);
        let (_, s) = select_with(
            DeviceRequest::Auto,
            LINUX,
            &b,
            Path::new("m"),
            &OpenOptions::default(),
            &so,
            &verify,
        )
        .unwrap();
        assert_eq!(s.chosen, Some(Cuda));
        assert!(s.why().contains("cpu: refused"));
    }

    #[test]
    fn cpu_only_never_touches_an_accelerator_but_named_requests_are_honoured() {
        let b = FakeBackend::new(&[(Cuda, Present, Works(1.0)), (Cpu, Present, Works(1.0))]);
        let so = SelectOptions {
            auto: AutoPolicy::CpuOnly,
        };
        let go = |r| {
            select_with(
                r,
                LINUX,
                &b,
                Path::new("m"),
                &OpenOptions::default(),
                &so,
                &verify,
            )
        };
        let (_, s) = go(DeviceRequest::Auto).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(s.attempts.len(), 1);
        assert!(s.why().contains("request auto (policy: cpu only)"));
        // gpu, and a named accelerator, ignore the policy.
        let (_, s) = go(DeviceRequest::Gpu).unwrap();
        assert_eq!(s.chosen, Some(Cuda));
        assert!(s.why().contains("request gpu:"), "{}", s.why());
        let (_, s) = go(DeviceRequest::Only(Cuda)).unwrap();
        assert_eq!(s.chosen, Some(Cuda));
    }

    #[test]
    fn the_default_policy_leaves_the_record_as_it_was() {
        let b = FakeBackend::new(&[(Cpu, Present, Works(1.0))]);
        let (_, s) = go(DeviceRequest::Auto, &b).unwrap();
        assert_eq!(s.policy, AutoPolicy::AcceleratorsFirst);
        assert!(s.why().ends_with("request auto: running on cpu"));
    }

    fn files() -> [(&'static str, &'static Path); 3] {
        [
            ("frontend", Path::new("d/frontend.onnx")),
            ("encoder", Path::new("d/encoder.onnx")),
            ("decoder", Path::new("d/decoder.onnx")),
        ]
    }

    fn set_verify(set: &ModelSet, a: Accelerator) -> Result<String, String> {
        // The canary runs through the chain and learns the accelerator.
        let mut sum = 0.0;
        for n in set.names() {
            sum += set.run(n, &[], &[])?[0].1.as_f32().unwrap()[0];
        }
        if (sum - 3.0).abs() < 1e-6 {
            Ok(format!("chain ok on {a}"))
        } else {
            Err(format!("chain gave {sum} on {a}"))
        }
    }

    #[test]
    fn a_set_is_opened_whole_on_one_accelerator_and_the_verifier_learns_which() {
        let b = FakeBackend::new(&[(Cuda, Present, Works(1.0)), (Cpu, Present, Works(1.0))]);
        let (set, s) = select_set(
            DeviceRequest::Auto,
            LINUX,
            &b,
            &files(),
            &OpenOptions::default(),
            &SelectOptions::default(),
            &set_verify,
        )
        .unwrap();
        assert_eq!(s.chosen, Some(Cuda));
        assert_eq!(set.names(), ["frontend", "encoder", "decoder"]);
        assert!(set.get("encoder").is_some() && set.get("nope").is_none());
        assert!(set.run("nope", &[], &[]).unwrap_err().contains("no part"));
        assert_eq!(b.opened(), vec![Cuda; 3]);
        assert!(s.why().contains("chain ok on cuda"));
    }

    #[test]
    fn a_later_file_that_fails_refuses_the_accelerator_for_the_whole_set() {
        let mut b = FakeBackend::new(&[(Cuda, Present, Works(1.0)), (Cpu, Present, Works(1.0))]);
        b.fail_files = vec![(Cuda, "decoder.onnx")];
        let (_, s) = select_set(
            DeviceRequest::Auto,
            LINUX,
            &b,
            &files(),
            &OpenOptions::default(),
            &SelectOptions::default(),
            &set_verify,
        )
        .unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        let why = s.why();
        assert!(
            why.contains("cuda: failed to open: decoder: d/decoder.onnx does not run on cuda"),
            "{why}"
        );
        // Cuda took the first two files before failing; the CPU got all three.
        assert_eq!(b.opened(), vec![Cuda, Cuda, Cuda, Cpu, Cpu, Cpu]);
    }

    #[test]
    fn a_chain_that_gives_wrong_numbers_is_refused_and_a_strict_set_fails() {
        let b = FakeBackend::new(&[(WebGpu, Present, Works(0.5)), (Cpu, Present, Works(1.0))]);
        let (_, s) = select_set(
            DeviceRequest::Auto,
            LINUX,
            &b,
            &files(),
            &OpenOptions::default(),
            &SelectOptions::default(),
            &set_verify,
        )
        .unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert!(
            s.why()
                .contains("webgpu: refused, wrong output: chain gave 1.5 on webgpu"),
            "{}",
            s.why()
        );
        let e = select_set(
            DeviceRequest::Only(WebGpu),
            LINUX,
            &b,
            &files(),
            &OpenOptions::default(),
            &SelectOptions::default(),
            &set_verify,
        )
        .err()
        .unwrap();
        assert_eq!(e.chosen, None);
    }

    #[test]
    fn a_set_follows_the_auto_policy_too() {
        let b = FakeBackend::new(&[(Cuda, Present, Works(1.0)), (Cpu, Present, Works(1.0))]);
        let so = SelectOptions {
            auto: AutoPolicy::CpuOnly,
        };
        let (_, s) = select_set(
            DeviceRequest::Auto,
            LINUX,
            &b,
            &files(),
            &OpenOptions::default(),
            &so,
            &set_verify,
        )
        .unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(b.opened(), vec![Cpu; 3]);
    }

    #[test]
    fn run_owned_defaults_to_run() {
        let t = Tensor::f32(vec![1], vec![1.0]).unwrap();
        let s = Fixed(4.0);
        let a = s.run(&[("x", &t)], &[]).unwrap();
        let b = s.run_owned(vec![("x".to_string(), t)], &[]).unwrap();
        assert_eq!(a, b);
    }
}
