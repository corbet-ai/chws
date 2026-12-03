// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The conformance kit: what a back end runs to show that it gives the same
//! numbers on every device it claims.
//!
//! A library that uses chws supplies [`Case`]s: inputs, and optionally the
//! outputs a reference run produced. The kit then checks
//!
//! 1. the model opens on the CPU and the interface behaves (named inputs and
//!    outputs, errors instead of panics for bad calls, the same answer twice,
//!    the same answer from several threads),
//! 2. the CPU agrees with the recorded outputs, where there are any,
//! 3. every other accelerator the back end claims and the machine has agrees
//!    with the CPU within a [`Tolerance`].
//!
//! [`verifier`] turns the same cases into the canary [`crate::select`] runs on
//! every accelerator before it is chosen, so what the tests prove and what
//! production checks are one function.

use crate::backend::{Backend, OpenOptions, Session};
use crate::device::{Accelerator, Platform};
use crate::format::Precision;
use crate::probe::Presence;
use crate::tensor::{Data, Tensor, named_refs};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

/// One input and, when known, the outputs it must give.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: String,
    pub inputs: Vec<(String, Tensor)>,
    /// Output names to request; empty means all.
    pub outputs: Vec<String>,
    /// Recorded reference outputs (name, tensor). Without them the case only
    /// checks that the output is finite and the same on every device.
    pub expected: Vec<(String, Tensor)>,
}

/// How close two outputs must be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// Least cosine similarity of the flattened tensors.
    pub min_cosine: f32,
    /// Largest absolute difference of any value. Cosine does not see a scale
    /// error (a vector times three has cosine 1), so a model whose output
    /// magnitude matters (audio samples, unnormalised scores) sets this.
    pub max_abs: Option<f32>,
}

impl Tolerance {
    /// Bars by weight precision, from cmbd's measurements of the worst text
    /// against full precision: fp32/fp16 1.0000, q8 0.9999, q4 0.9795. They sit
    /// below the measurements and far above what a broken device returns.
    pub fn for_precision(p: Precision) -> Tolerance {
        Tolerance {
            min_cosine: match p {
                Precision::Fp32 | Precision::Fp16 => 0.999,
                Precision::Q8 => 0.99,
                Precision::Q4 | Precision::Q4F16 => 0.95,
            },
            max_abs: None,
        }
    }

    /// Tight: the same arithmetic on another device (a GPU against the CPU
    /// with the same weights).
    pub const SAME_WEIGHTS: Tolerance = Tolerance {
        min_cosine: 0.999,
        max_abs: None,
    };
}

/// How well two tensors agree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Agreement {
    pub cosine: f32,
    pub max_abs: f32,
}

fn floats(t: &Tensor) -> Option<Vec<f32>> {
    match &t.data {
        Data::F32(v) => Some(v.clone()),
        Data::F16(v) => Some(v.iter().map(|&b| f16_to_f32(b)).collect()),
        _ => None,
    }
}

fn f16_to_f32(b: u16) -> f32 {
    let sign = if b >> 15 == 1 { -1.0f32 } else { 1.0 };
    let exp = ((b >> 10) & 0x1f) as i32;
    let man = (b & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => sign * (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Compare `got` with `want`. Floating-point tensors by cosine and largest
/// difference; every other element type must be equal. The shapes must match.
pub fn compare(got: &Tensor, want: &Tensor, tol: Tolerance) -> Result<Agreement, String> {
    if got.shape != want.shape {
        return Err(format!("shape {:?} instead of {:?}", got.shape, want.shape));
    }
    if got.dtype() != want.dtype() {
        return Err(format!("type {} instead of {}", got.dtype(), want.dtype()));
    }
    let (Some(a), Some(b)) = (floats(got), floats(want)) else {
        return if got.data == want.data {
            Ok(Agreement {
                cosine: 1.0,
                max_abs: 0.0,
            })
        } else {
            Err("values differ".into())
        };
    };
    if a.iter().any(|x| !x.is_finite()) {
        return Err("not finite".into());
    }
    let (mut dot, mut na, mut nb, mut max_abs) = (0f64, 0f64, 0f64, 0f32);
    for (x, y) in a.iter().zip(&b) {
        dot += f64::from(*x) * f64::from(*y);
        na += f64::from(*x) * f64::from(*x);
        nb += f64::from(*y) * f64::from(*y);
        max_abs = max_abs.max((x - y).abs());
    }
    let cosine = if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        return Err("zero tensor against a non-zero one".into());
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    };
    if cosine < tol.min_cosine {
        return Err(format!("cosine {cosine:.5} below bar {}", tol.min_cosine));
    }
    if tol.max_abs.is_some_and(|m| max_abs > m) {
        return Err(format!(
            "largest difference {max_abs} above {}",
            tol.max_abs.unwrap()
        ));
    }
    Ok(Agreement { cosine, max_abs })
}

/// Compare along the first dimension: every row of `got` against the same row
/// of `want`, each by [`compare`]. The answer holds the least cosine and the
/// largest difference over the rows, and an error names the first bad row. A
/// batch judged as one flattened tensor hides one wrong row among right ones.
/// A tensor with no dimension (a scalar) is compared as one row.
pub fn compare_rows(got: &Tensor, want: &Tensor, tol: Tolerance) -> Result<Agreement, String> {
    if got.shape != want.shape {
        return Err(format!("shape {:?} instead of {:?}", got.shape, want.shape));
    }
    let rows = got.shape.first().copied().unwrap_or(1);
    if rows <= 1 {
        return compare(got, want, tol);
    }
    let row = |t: &Tensor, i: usize| -> Tensor {
        let n = t.data.len() / rows;
        let data = match &t.data {
            Data::F32(v) => Data::F32(v[i * n..(i + 1) * n].to_vec()),
            Data::F16(v) => Data::F16(v[i * n..(i + 1) * n].to_vec()),
            Data::I64(v) => Data::I64(v[i * n..(i + 1) * n].to_vec()),
            Data::I32(v) => Data::I32(v[i * n..(i + 1) * n].to_vec()),
            Data::U8(v) => Data::U8(v[i * n..(i + 1) * n].to_vec()),
            Data::Bool(v) => Data::Bool(v[i * n..(i + 1) * n].to_vec()),
        };
        Tensor {
            shape: t.shape[1..].to_vec(),
            data,
        }
    };
    if got.dtype() != want.dtype() {
        return Err(format!("type {} instead of {}", got.dtype(), want.dtype()));
    }
    let mut agg = Agreement {
        cosine: 1.0,
        max_abs: 0.0,
    };
    for i in 0..rows {
        let a = compare(&row(got, i), &row(want, i), tol).map_err(|e| format!("row {i}: {e}"))?;
        agg.cosine = agg.cosine.min(a.cosine);
        agg.max_abs = agg.max_abs.max(a.max_abs);
    }
    Ok(agg)
}

fn run_case(s: &dyn Session, c: &Spec) -> Result<Vec<(String, Tensor)>, String> {
    let inputs = named_refs(&c.inputs);
    let want: Vec<&str> = c.outputs.iter().map(String::as_str).collect();
    s.run(&inputs, &want)
}

fn find<'a>(outs: &'a [(String, Tensor)], name: &str) -> Option<&'a Tensor> {
    outs.iter().find(|(n, _)| n == name).map(|(_, t)| t)
}

/// Run every case on `s` and compare with the recorded outputs. `Ok` carries a
/// one-line summary, `Err` the reason for refusal.
pub fn check_session(s: &dyn Session, cases: &[Case], tol: Tolerance) -> Result<String, String> {
    check_specs(s, &specs_of(cases), tol)
}

/// The canary for [`crate::select::select`]: [`check_session`] over `cases`.
pub fn verifier<'a>(
    cases: &'a [Case],
    tol: Tolerance,
) -> impl Fn(&dyn Session) -> Result<String, String> + 'a {
    let specs = specs_of(cases);
    move |s| check_specs(s, &specs, tol)
}

/// [`verifier`] over [`Spec`]s.
pub fn spec_verifier(
    specs: Vec<Spec>,
    tol: Tolerance,
) -> impl Fn(&dyn Session) -> Result<String, String> {
    move |s| check_specs(s, &specs, tol)
}

fn specs_of(cases: &[Case]) -> Vec<Spec> {
    cases.iter().cloned().map(Spec::from).collect()
}

/// Run every spec on `s`: all float outputs must be finite, every expectation
/// and relation must hold. `Ok` is a one-line summary.
pub fn check_specs(s: &dyn Session, specs: &[Spec], tol: Tolerance) -> Result<String, String> {
    let (mut min_cos, mut max_abs) = (1f32, 0f32);
    for c in specs {
        let outs = run_case(s, c).map_err(|e| format!("{}: {e}", c.name))?;
        for (n, t) in &outs {
            if floats(t).is_some_and(|v| v.iter().any(|x| !x.is_finite())) {
                return Err(format!("{}: output {n} is not finite", c.name));
            }
        }
        for (n, e) in &c.expect {
            let got = find(&outs, n).ok_or_else(|| format!("{}: no output {n}", c.name))?;
            if let Some(a) = e
                .check(got, tol)
                .map_err(|e| format!("{}: {n}: {e}", c.name))?
            {
                min_cos = min_cos.min(a.cosine);
                max_abs = max_abs.max(a.max_abs);
            }
        }
        for (rn, r) in &c.relations {
            r(&Outputs(&outs)).map_err(|e| format!("{}: {rn}: {e}", c.name))?;
        }
    }
    Ok(format!(
        "{} cases, cosine {min_cos:.5}, largest difference {max_abs:.2e}",
        specs.len()
    ))
}

/// How a device's outputs are compared with the CPU's in
/// [`agree_across_devices_specs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Across {
    /// Every output the CPU returns must agree (what a [`Case`] means).
    AllOutputs,
    /// Only the outputs named in `expect` are compared with the CPU, each as
    /// its expectation says (an integer bound stays a bound, a noisy output is
    /// only sanity-checked on the device, relations are checked on the device).
    Declared,
}

/// The outputs of one run, for relations.
pub struct Outputs<'a>(pub &'a [(String, Tensor)]);

impl Outputs<'_> {
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        find(self.0, name)
    }

    /// The output or a readable error.
    pub fn require(&self, name: &str) -> Result<&Tensor, String> {
        self.get(name).ok_or_else(|| format!("no output {name}"))
    }
}

/// A check over a single output tensor.
pub type OutputCheck = Arc<dyn Fn(&Tensor) -> Result<(), String> + Send + Sync>;
/// A check over several outputs of one run (a count relation).
pub type Relation = Arc<dyn Fn(&Outputs<'_>) -> Result<(), String> + Send + Sync>;

/// What one named output must satisfy.
#[derive(Clone)]
pub enum Expect {
    /// Equal to a recording: floats by [`Tolerance`], integers exactly.
    Recorded(Tensor),
    /// Like `Recorded`, but judged row by row along the first dimension
    /// ([`compare_rows`]): the worst row must meet the bar.
    RecordedRows(Tensor),
    /// Integers within `max_abs` of a recording (a frame count one off after
    /// another device rounds).
    IntWithin { want: Tensor, max_abs: i64 },
    /// Floats finite, with at least one value of magnitude `min_peak`
    /// (not silent). No recording needed: for noisy outputs.
    NotSilent { min_peak: f32 },
    /// Any check the library writes.
    Check(OutputCheck),
}

impl Expect {
    fn check(&self, got: &Tensor, tol: Tolerance) -> Result<Option<Agreement>, String> {
        match self {
            Expect::Recorded(want) => compare(got, want, tol).map(Some),
            Expect::RecordedRows(want) => compare_rows(got, want, tol).map(Some),
            Expect::IntWithin { want, max_abs } => compare_int(got, want, *max_abs).map(|_| None),
            Expect::NotSilent { min_peak } => {
                let v = floats(got).ok_or("not a floating-point tensor")?;
                if v.iter().any(|x| !x.is_finite()) {
                    return Err("not finite".into());
                }
                let peak = v.iter().fold(0f32, |m, x| m.max(x.abs()));
                if peak < *min_peak {
                    return Err(format!("silent: peak {peak} below {min_peak}"));
                }
                Ok(None)
            }
            Expect::Check(f) => f(got).map(|_| None),
        }
    }
}

/// Integers within `max_abs` of each other: same shape, same integer type,
/// every difference at most `max_abs`. Returns the largest difference.
pub fn compare_int(got: &Tensor, want: &Tensor, max_abs: i64) -> Result<i64, String> {
    if got.shape != want.shape {
        return Err(format!("shape {:?} instead of {:?}", got.shape, want.shape));
    }
    let wide = |t: &Tensor| -> Option<Vec<i64>> {
        match &t.data {
            Data::I64(v) => Some(v.clone()),
            Data::I32(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            Data::U8(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            _ => None,
        }
    };
    if got.dtype() != want.dtype() {
        return Err(format!("type {} instead of {}", got.dtype(), want.dtype()));
    }
    let (Some(a), Some(b)) = (wide(got), wide(want)) else {
        return Err(format!("{} is not an integer type", got.dtype()));
    };
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .max()
        .unwrap_or(0);
    if worst > max_abs {
        Err(format!("integers differ by {worst}, allowed {max_abs}"))
    } else {
        Ok(worst)
    }
}

/// One run with named checks that need not be "equal to a recording": the
/// general form of a [`Case`].
#[derive(Clone)]
pub struct Spec {
    pub name: String,
    pub inputs: Vec<(String, Tensor)>,
    /// Output names to request; empty means all.
    pub outputs: Vec<String>,
    pub expect: Vec<(String, Expect)>,
    /// Named relations between outputs, for example the number of samples
    /// against the sum of the durations.
    pub relations: Vec<(String, Relation)>,
    pub across: Across,
}

impl Spec {
    pub fn new(name: impl Into<String>, inputs: Vec<(String, Tensor)>) -> Spec {
        Spec {
            name: name.into(),
            inputs,
            outputs: vec![],
            expect: vec![],
            relations: vec![],
            across: Across::Declared,
        }
    }

    pub fn expect(mut self, output: &str, e: Expect) -> Spec {
        self.expect.push((output.to_string(), e));
        self
    }

    pub fn relation(
        mut self,
        name: &str,
        f: impl Fn(&Outputs<'_>) -> Result<(), String> + Send + Sync + 'static,
    ) -> Spec {
        self.relations.push((name.to_string(), Arc::new(f)));
        self
    }
}

impl From<Case> for Spec {
    fn from(c: Case) -> Spec {
        Spec {
            name: c.name,
            inputs: c.inputs,
            outputs: c.outputs,
            expect: c
                .expected
                .into_iter()
                .map(|(n, t)| (n, Expect::Recorded(t)))
                .collect(),
            relations: vec![],
            across: Across::AllOutputs,
        }
    }
}

/// Compare a device's outputs with the CPU's for one spec.
fn across(
    c: &Spec,
    cpu: &[(String, Tensor)],
    dev: &[(String, Tensor)],
    tol: Tolerance,
) -> Result<Agreement, String> {
    let mut agg = Agreement {
        cosine: 1.0,
        max_abs: 0.0,
    };
    let mut take = |a: Agreement| {
        agg.cosine = agg.cosine.min(a.cosine);
        agg.max_abs = agg.max_abs.max(a.max_abs);
    };
    match c.across {
        Across::AllOutputs => {
            for (n, w) in cpu {
                let g = find(dev, n).ok_or_else(|| format!("no output {n}"))?;
                take(compare(g, w, tol).map_err(|e| format!("{n}: {e}"))?);
            }
        }
        Across::Declared => {
            for (n, e) in &c.expect {
                let g = find(dev, n).ok_or_else(|| format!("no output {n}"))?;
                let w = find(cpu, n).ok_or_else(|| format!("the cpu returned no output {n}"))?;
                match e {
                    Expect::Recorded(_) => {
                        take(compare(g, w, tol).map_err(|e| format!("{n}: {e}"))?)
                    }
                    Expect::IntWithin { max_abs, .. } => {
                        compare_int(g, w, *max_abs).map_err(|e| format!("{n}: {e}"))?;
                    }
                    other => {
                        other.check(g, tol).map_err(|e| format!("{n}: {e}"))?;
                    }
                }
            }
            for (rn, r) in &c.relations {
                r(&Outputs(dev)).map_err(|e| format!("{rn}: {e}"))?;
            }
        }
    }
    Ok(agg)
}

/// What one accelerator did in [`agree_across_devices`].
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceVerdict {
    /// Not tried, with the reason (not built in, no such hardware).
    Skipped(String),
    OpenFailed(String),
    /// Opened and gave the CPU's numbers within the tolerance.
    Agrees(Agreement),
    /// Opened and gave different numbers.
    Disagrees(String),
}

#[derive(Clone, Debug)]
pub struct DeviceReport {
    pub accelerator: Accelerator,
    pub verdict: DeviceVerdict,
}

/// Run `cases` on the CPU and on every other accelerator the back end claims,
/// and compare each with the CPU. Fails only when the CPU itself does not
/// open or does not run.
///
/// Forced-only accelerators (TensorRT, MIGraphX, QNN) are included: this is
/// the place to find out whether they agree.
pub fn agree_across_devices_specs(
    backend: &dyn Backend,
    platform: Platform,
    model: &Path,
    opts: &OpenOptions,
    cases: &[Spec],
    tol: Tolerance,
) -> Result<Vec<DeviceReport>, String> {
    let cpu = backend
        .open(model, Accelerator::Cpu, opts)
        .map_err(|e| format!("cpu: failed to open: {e}"))?;
    let reference: Vec<Vec<(String, Tensor)>> = cases
        .iter()
        .map(|c| run_case(cpu.as_ref(), c).map_err(|e| format!("cpu: {}: {e}", c.name)))
        .collect::<Result<_, _>>()?;
    let mut reports = Vec::new();
    for &a in backend
        .accelerators()
        .iter()
        .filter(|&&a| a != Accelerator::Cpu)
    {
        let verdict = (|| {
            if let Err(why) = backend.available(a) {
                return DeviceVerdict::Skipped(format!("not available in this build: {why}"));
            }
            if backend.presence(a, platform) == Presence::Absent {
                return DeviceVerdict::Skipped("no such hardware found".into());
            }
            let s = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                backend.open(model, a, opts)
            })) {
                Ok(Ok(s)) => s,
                Ok(Err(e)) => return DeviceVerdict::OpenFailed(e),
                Err(_) => return DeviceVerdict::OpenFailed("panic while opening".into()),
            };
            let (mut cos, mut abs) = (1f32, 0f32);
            for (c, want) in cases.iter().zip(&reference) {
                let got = match run_case(s.as_ref(), c) {
                    Ok(g) => g,
                    Err(e) => return DeviceVerdict::Disagrees(format!("{}: {e}", c.name)),
                };
                match across(c, want, &got, tol) {
                    Ok(ag) => {
                        cos = cos.min(ag.cosine);
                        abs = abs.max(ag.max_abs);
                    }
                    Err(e) => return DeviceVerdict::Disagrees(format!("{}: {e}", c.name)),
                }
            }
            DeviceVerdict::Agrees(Agreement {
                cosine: cos,
                max_abs: abs,
            })
        })();
        reports.push(DeviceReport {
            accelerator: a,
            verdict,
        });
    }
    Ok(reports)
}

/// The result of [`run_suite`]: one line per check.
#[derive(Clone, Debug, Default)]
pub struct SuiteReport {
    pub checks: Vec<(String, Result<String, String>)>,
}

impl SuiteReport {
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|(_, r)| r.is_ok())
    }

    /// Panics with the whole report when a check failed. For tests.
    pub fn assert_ok(&self) {
        assert!(self.passed(), "conformance failed:\n{self}");
    }
}

impl fmt::Display for SuiteReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (n, r) in &self.checks {
            match r {
                Ok(d) => writeln!(f, "ok    {n}: {d}")?,
                Err(e) => writeln!(f, "FAIL  {n}: {e}")?,
            }
        }
        Ok(())
    }
}

/// The whole kit against one back end and one model file. A device that is
/// claimed but absent is skipped, never a failure; a device that opens and
/// disagrees is.
pub fn run_suite_specs(
    backend: &dyn Backend,
    platform: Platform,
    model: &Path,
    opts: &OpenOptions,
    cases: &[Spec],
    tol: Tolerance,
) -> SuiteReport {
    let mut rep = SuiteReport::default();
    let mut add = |n: &str, r: Result<String, String>| rep.checks.push((n.to_string(), r));
    let cpu = match backend.open(model, Accelerator::Cpu, opts) {
        Ok(s) => s,
        Err(e) => {
            add("opens on the cpu", Err(e));
            return rep;
        }
    };
    add("opens on the cpu", Ok(backend.id().to_string()));
    add(
        "declares at least the cpu",
        if backend.accelerators().contains(&Accelerator::Cpu) {
            Ok(format!("{} accelerators", backend.accelerators().len()))
        } else {
            Err("Backend::accelerators() lacks the cpu".into())
        },
    );
    add(
        "the cpu is always available",
        backend
            .available(Accelerator::Cpu)
            .map(|()| "yes".to_string()),
    );

    // Interface: names.
    let (ins, outs) = (cpu.inputs(), cpu.outputs());
    add(
        "inputs and outputs are named",
        if ins.iter().chain(&outs).all(|i| !i.name.is_empty()) && !outs.is_empty() {
            Ok(format!("{} in, {} out", ins.len(), outs.len()))
        } else {
            Err("a session must name its outputs and every input".into())
        },
    );

    // Bad calls are errors, not panics.
    if let Some(c) = cases.first() {
        let bad = |what: &str, f: &dyn Fn() -> Result<Vec<(String, Tensor)>, String>| {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
                Err(_) => Err(format!("{what}: panicked")),
                Ok(Ok(_)) => Err(format!("{what}: accepted")),
                Ok(Err(e)) => Ok(e),
            }
        };
        let renamed: Vec<(&str, &Tensor)> =
            c.inputs.iter().map(|(_, t)| ("no_such_input", t)).collect();
        if !c.inputs.is_empty() {
            add(
                "an unknown input name is an error",
                bad("unknown input", &|| cpu.run(&renamed, &[])),
            );
        }
        add(
            "no inputs is an error",
            bad("no inputs", &|| {
                if c.inputs.is_empty() {
                    Err("model takes no inputs".into())
                } else {
                    cpu.run(&[], &[])
                }
            }),
        );
        let real = named_refs(&c.inputs);
        add(
            "an unknown output name is an error",
            bad("unknown output", &|| cpu.run(&real, &["no_such_output"])),
        );
    }

    // The recorded outputs, twice (determinism), and from threads.
    add(
        "the cpu gives the recorded outputs",
        check_specs(cpu.as_ref(), cases, tol),
    );
    let first: Result<Vec<_>, _> = cases.iter().map(|c| run_case(cpu.as_ref(), c)).collect();
    add(
        "the same input gives the same output twice",
        match first {
            Err(e) => Err(e),
            Ok(first) => {
                let second: Result<Vec<_>, _> =
                    cases.iter().map(|c| run_case(cpu.as_ref(), c)).collect();
                match second {
                    Err(e) => Err(e),
                    Ok(second) if second == first => Ok("identical".into()),
                    Ok(_) => Err("outputs differ between two runs".into()),
                }
            }
        },
    );
    let threaded = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..4)
            .map(|_| sc.spawn(|| check_specs(cpu.as_ref(), cases, tol)))
            .collect();
        hs.into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("thread panicked".into())))
            .collect::<Result<Vec<_>, _>>()
    });
    add(
        "four threads share one session",
        threaded.map(|v| v.into_iter().next().unwrap_or_default()),
    );

    // Devices.
    match agree_across_devices_specs(backend, platform, model, opts, cases, tol) {
        Err(e) => add("devices agree with the cpu", Err(e)),
        Ok(reports) => {
            for r in reports {
                let name = format!("{} agrees with the cpu", r.accelerator);
                match r.verdict {
                    DeviceVerdict::Agrees(a) => add(
                        &name,
                        Ok(format!(
                            "cosine {:.5}, largest difference {:.2e}",
                            a.cosine, a.max_abs
                        )),
                    ),
                    DeviceVerdict::Skipped(why) => add(&name, Ok(format!("skipped, {why}"))),
                    DeviceVerdict::OpenFailed(e) => {
                        // A device that is built in and present but does not
                        // open is a finding, not a pass.
                        add(&name, Err(format!("failed to open: {e}")))
                    }
                    DeviceVerdict::Disagrees(e) => add(&name, Err(e)),
                }
            }
        }
    }
    rep
}

/// [`agree_across_devices_specs`] over [`Case`]s.
pub fn agree_across_devices(
    backend: &dyn Backend,
    platform: Platform,
    model: &Path,
    opts: &OpenOptions,
    cases: &[Case],
    tol: Tolerance,
) -> Result<Vec<DeviceReport>, String> {
    agree_across_devices_specs(backend, platform, model, opts, &specs_of(cases), tol)
}

/// The whole kit against one back end and one model file, with [`Case`]s.
pub fn run_suite(
    backend: &dyn Backend,
    platform: Platform,
    model: &Path,
    opts: &OpenOptions,
    cases: &[Case],
    tol: Tolerance,
) -> SuiteReport {
    run_suite_specs(backend, platform, model, opts, &specs_of(cases), tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Os;
    use crate::format::Format;
    use crate::tensor::TensorInfo;

    const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };

    /// y = x * scale, plus an optional constant offset, per device.
    struct Scaler {
        scale: f32,
        offset: f32,
    }
    impl Session for Scaler {
        fn inputs(&self) -> Vec<TensorInfo> {
            vec![TensorInfo {
                name: "x".into(),
                dtype: None,
                shape: vec![],
            }]
        }
        fn outputs(&self) -> Vec<TensorInfo> {
            vec![TensorInfo {
                name: "y".into(),
                dtype: None,
                shape: vec![],
            }]
        }
        fn run(
            &self,
            inputs: &[(&str, &Tensor)],
            outputs: &[&str],
        ) -> Result<Vec<(String, Tensor)>, String> {
            let x = inputs
                .iter()
                .find(|(n, _)| *n == "x")
                .ok_or("missing input x")?;
            if outputs.iter().any(|o| *o != "y") {
                return Err("no such output".into());
            }
            let v: Vec<f32> =
                x.1.as_f32()
                    .ok_or("x must be f32")?
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * self.scale + self.offset * (i % 2) as f32)
                    .collect();
            Ok(vec![(
                "y".into(),
                Tensor::f32(x.1.shape.clone(), v).unwrap(),
            )])
        }
    }

    struct Devices {
        gpu: Option<(f32, f32)>,
    }
    impl Backend for Devices {
        fn id(&self) -> &'static str {
            "scaler"
        }
        fn format(&self) -> Format {
            Format::Onnx
        }
        fn accelerators(&self) -> &'static [Accelerator] {
            &[Accelerator::Cpu, Accelerator::Vulkan]
        }
        fn available(&self, a: Accelerator) -> Result<(), String> {
            match a {
                Accelerator::Cpu => Ok(()),
                _ if self.gpu.is_some() => Ok(()),
                _ => Err("no gpu support".into()),
            }
        }
        fn presence(&self, _a: Accelerator, _p: Platform) -> Presence {
            Presence::Present
        }
        fn open(
            &self,
            _m: &Path,
            a: Accelerator,
            _o: &OpenOptions,
        ) -> Result<Box<dyn Session>, String> {
            match (a, self.gpu) {
                (Accelerator::Cpu, _) => Ok(Box::new(Scaler {
                    scale: 2.0,
                    offset: 0.0,
                })),
                (_, Some((s, o))) => Ok(Box::new(Scaler {
                    scale: s,
                    offset: o,
                })),
                _ => Err("unreachable".into()),
            }
        }
    }

    fn cases() -> Vec<Case> {
        let x = Tensor::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let y = Tensor::f32(vec![2, 3], vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]).unwrap();
        vec![Case {
            name: "ramp".into(),
            inputs: vec![("x".into(), x)],
            outputs: vec!["y".into()],
            expected: vec![("y".into(), y)],
        }]
    }

    fn run(b: &Devices) -> SuiteReport {
        run_suite(
            b,
            LINUX,
            Path::new("m"),
            &OpenOptions::default(),
            &cases(),
            Tolerance::SAME_WEIGHTS,
        )
    }

    #[test]
    fn compare_measures_cosine_and_difference() {
        let a = Tensor::f32(vec![3], vec![1.0, 0.0, 0.0]).unwrap();
        let b = Tensor::f32(vec![3], vec![1.0, 0.1, 0.0]).unwrap();
        let ag = compare(
            &a,
            &b,
            Tolerance {
                min_cosine: 0.99,
                max_abs: None,
            },
        )
        .unwrap();
        assert!((ag.cosine - 0.99503).abs() < 1e-4, "{ag:?}");
        assert!((ag.max_abs - 0.1).abs() < 1e-6);
        assert!(
            compare(
                &a,
                &b,
                Tolerance {
                    min_cosine: 0.999,
                    max_abs: None
                }
            )
            .is_err()
        );
        assert!(
            compare(
                &a,
                &b,
                Tolerance {
                    min_cosine: 0.9,
                    max_abs: Some(0.05)
                }
            )
            .is_err()
        );
        // Shapes, types, NaN and zero vectors.
        let c = Tensor::f32(vec![1, 3], vec![1.0, 0.0, 0.0]).unwrap();
        assert!(
            compare(&a, &c, Tolerance::SAME_WEIGHTS)
                .unwrap_err()
                .contains("shape")
        );
        let n = Tensor::f32(vec![3], vec![f32::NAN, 0.0, 0.0]).unwrap();
        assert!(
            compare(&n, &a, Tolerance::SAME_WEIGHTS)
                .unwrap_err()
                .contains("finite")
        );
        let z = Tensor::f32(vec![3], vec![0.0; 3]).unwrap();
        assert!(compare(&z, &a, Tolerance::SAME_WEIGHTS).is_err());
        assert!(compare(&z, &z, Tolerance::SAME_WEIGHTS).is_ok());
        let i = Tensor::i64(vec![2], vec![1, 2]).unwrap();
        assert!(compare(&i, &i, Tolerance::SAME_WEIGHTS).is_ok());
        let j = Tensor::i64(vec![2], vec![1, 3]).unwrap();
        assert!(compare(&i, &j, Tolerance::SAME_WEIGHTS).is_err());
        assert!(
            compare(&i, &a, Tolerance::SAME_WEIGHTS)
                .unwrap_err()
                .contains("shape")
        );
    }

    #[test]
    fn half_precision_is_compared_by_value() {
        // 1.0 = 0x3c00, -2.0 = 0xc000, 0.5 = 0x3800
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0), 0.0);
        let h = Tensor::new(vec![2], Data::F16(vec![0x3c00, 0xc000])).unwrap();
        assert!(compare(&h, &h, Tolerance::SAME_WEIGHTS).is_ok());
    }

    #[test]
    fn cosine_alone_does_not_see_a_scale_error_so_max_abs_exists() {
        let a = Tensor::f32(vec![2], vec![1.0, 2.0]).unwrap();
        let tripled = Tensor::f32(vec![2], vec![3.0, 6.0]).unwrap();
        assert!(compare(&tripled, &a, Tolerance::SAME_WEIGHTS).is_ok());
        let strict = Tolerance {
            min_cosine: 0.999,
            max_abs: Some(1e-3),
        };
        assert!(compare(&tripled, &a, strict).is_err());
    }

    #[test]
    fn precision_bars_are_ordered() {
        let q4 = Tolerance::for_precision(Precision::Q4).min_cosine;
        let q8 = Tolerance::for_precision(Precision::Q8).min_cosine;
        let fp = Tolerance::for_precision(Precision::Fp32).min_cosine;
        assert!(q4 < q8 && q8 < fp);
    }

    #[test]
    fn a_conforming_backend_passes_the_whole_suite() {
        let r = run(&Devices {
            gpu: Some((2.0, 0.0)),
        });
        r.assert_ok();
        assert!(
            r.to_string()
                .contains("vulkan agrees with the cpu: cosine 1.00000")
        );
        assert!(r.checks.len() >= 10, "{r}");
    }

    #[test]
    fn a_device_without_hardware_or_build_is_skipped_not_failed() {
        let r = run(&Devices { gpu: None });
        r.assert_ok();
        assert!(r.to_string().contains("skipped"), "{r}");
    }

    #[test]
    fn a_device_that_gives_other_numbers_fails_the_suite() {
        // A GPU whose odd positions are shifted by 5.
        let r = run(&Devices {
            gpu: Some((2.0, 5.0)),
        });
        assert!(!r.passed());
        let text = r.to_string();
        assert!(text.contains("FAIL  vulkan agrees with the cpu"), "{text}");
        assert!(text.contains("cosine"), "{text}");
    }

    #[test]
    fn wrong_recorded_outputs_fail_the_cpu_check() {
        let mut c = cases();
        c[0].expected[0].1 = Tensor::f32(vec![2, 3], vec![9.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        let r = run_suite(
            &Devices { gpu: None },
            LINUX,
            Path::new("m"),
            &OpenOptions::default(),
            &c,
            Tolerance::SAME_WEIGHTS,
        );
        assert!(!r.passed());
        assert!(
            r.to_string()
                .contains("FAIL  the cpu gives the recorded outputs")
        );
    }

    #[test]
    fn the_verifier_is_the_canary_select_runs() {
        use crate::device::DeviceRequest;
        use crate::select::select;
        let cs = cases();
        let v = verifier(&cs, Tolerance::SAME_WEIGHTS);
        // The GPU is wrong, so auto falls back to the CPU and says why.
        let b = Devices {
            gpu: Some((2.0, 5.0)),
        };
        let (_, sel) = select(
            DeviceRequest::Auto,
            LINUX,
            &b,
            Path::new("m"),
            &OpenOptions::default(),
            &v,
        )
        .unwrap();
        assert_eq!(sel.chosen, Some(Accelerator::Cpu));
        assert!(
            sel.why().contains("vulkan: refused, wrong output"),
            "{}",
            sel.why()
        );
    }

    /// A back end whose outputs are `audio` (noise that differs on every
    /// device), `durations` (integers, one off on the "gpu") and a finite
    /// scalar, per device.
    struct Noisy;
    struct NoisySession {
        dev: usize,
    }
    impl Session for NoisySession {
        fn inputs(&self) -> Vec<TensorInfo> {
            vec![]
        }
        fn outputs(&self) -> Vec<TensorInfo> {
            vec![TensorInfo {
                name: "audio".into(),
                dtype: None,
                shape: vec![],
            }]
        }
        fn run(&self, _i: &[(&str, &Tensor)], o: &[&str]) -> Result<Vec<(String, Tensor)>, String> {
            if o.iter().any(|n| !["audio", "durations"].contains(n)) {
                return Err("no such output".into());
            }
            let d = self.dev as i64;
            let audio: Vec<f32> = (0..768)
                .map(|i| ((i * 7 + self.dev * 13) % 17) as f32 / 17.0 - 0.5)
                .collect();
            Ok(vec![
                ("audio".into(), Tensor::f32(vec![768], audio).unwrap()),
                (
                    "durations".into(),
                    Tensor::i64(vec![3], vec![2 + d, 2, 2]).unwrap(),
                ),
            ])
        }
    }
    impl Backend for Noisy {
        fn id(&self) -> &'static str {
            "noisy"
        }
        fn format(&self) -> Format {
            Format::Onnx
        }
        fn accelerators(&self) -> &'static [Accelerator] {
            &[Accelerator::Cpu, Accelerator::Vulkan]
        }
        fn available(&self, _a: Accelerator) -> Result<(), String> {
            Ok(())
        }
        fn presence(&self, _a: Accelerator, _p: Platform) -> Presence {
            Presence::Present
        }
        fn open(
            &self,
            _m: &Path,
            a: Accelerator,
            _o: &OpenOptions,
        ) -> Result<Box<dyn Session>, String> {
            Ok(Box::new(NoisySession {
                dev: usize::from(a != Accelerator::Cpu),
            }))
        }
    }

    fn noisy_spec(int_allow: i64) -> Spec {
        Spec::new("voice", vec![])
            .expect(
                "durations",
                Expect::IntWithin {
                    want: Tensor::i64(vec![3], vec![2, 2, 2]).unwrap(),
                    max_abs: int_allow,
                },
            )
            .expect("audio", Expect::NotSilent { min_peak: 0.1 })
            .relation("audio is 128 samples per frame", |o| {
                let frames: i64 = o
                    .require("durations")?
                    .as_i64()
                    .ok_or("durations")?
                    .iter()
                    .sum();
                let n = o.require("audio")?.shape[0] as i64;
                if (n - frames * 128).abs() <= 2 * 128 {
                    Ok(())
                } else {
                    Err(format!("{n} samples for {frames} frames"))
                }
            })
    }

    #[test]
    fn integer_bounds_and_sanity_checks_replace_equality_for_a_noisy_model() {
        let r = run_suite_specs(
            &Noisy,
            LINUX,
            Path::new("m"),
            &OpenOptions::default(),
            &[noisy_spec(1)],
            Tolerance::SAME_WEIGHTS,
        );
        println!("{r}");
        r.assert_ok();
        assert!(r.to_string().contains("vulkan agrees with the cpu"));
        // The same model through the equality-based path would be refused:
        // the noise differs per device.
        let cs = [Case {
            name: "c".into(),
            inputs: vec![],
            outputs: vec![],
            expected: vec![],
        }];
        let r = run_suite(
            &Noisy,
            LINUX,
            Path::new("m"),
            &OpenOptions::default(),
            &cs,
            Tolerance::SAME_WEIGHTS,
        );
        assert!(!r.passed(), "Case compares every output across devices");
    }

    #[test]
    fn a_bound_of_zero_still_means_equal_and_relations_and_peaks_fail_loudly() {
        let r = run_suite_specs(
            &Noisy,
            LINUX,
            Path::new("m"),
            &OpenOptions::default(),
            &[noisy_spec(0)],
            Tolerance::SAME_WEIGHTS,
        );
        assert!(!r.passed());
        assert!(
            r.to_string().contains("integers differ by 1, allowed 0"),
            "{r}"
        );
        // Silence is refused.
        let s = NoisySession { dev: 0 };
        let silent = Spec::new("s", vec![]).expect("audio", Expect::NotSilent { min_peak: 5.0 });
        assert!(
            check_specs(&s, &[silent], Tolerance::SAME_WEIGHTS)
                .unwrap_err()
                .contains("silent")
        );
        // A broken relation names itself.
        let bad = Spec::new("r", vec![]).relation("one sample per frame", |o| {
            let n = o.require("audio")?.shape[0];
            if n == 6 {
                Ok(())
            } else {
                Err(format!("{n} samples"))
            }
        });
        let e = check_specs(&s, &[bad], Tolerance::SAME_WEIGHTS).unwrap_err();
        assert!(e.contains("one sample per frame: 768 samples"), "{e}");
        // compare_int on its own.
        let a = Tensor::i64(vec![2], vec![5, 9]).unwrap();
        let b = Tensor::i64(vec![2], vec![6, 8]).unwrap();
        assert_eq!(compare_int(&a, &b, 1), Ok(1));
        assert!(compare_int(&a, &b, 0).is_err());
        let f = Tensor::f32(vec![2], vec![1.0, 2.0]).unwrap();
        assert!(
            compare_int(&f, &f, 9)
                .unwrap_err()
                .contains("not an integer")
        );
    }

    #[test]
    fn a_spec_works_as_the_canary_and_cases_still_convert() {
        use crate::device::DeviceRequest;
        use crate::select::select;
        let v = spec_verifier(vec![noisy_spec(1)], Tolerance::SAME_WEIGHTS);
        let (_, sel) = select(
            DeviceRequest::Auto,
            LINUX,
            &Noisy,
            Path::new("m"),
            &OpenOptions::default(),
            &v,
        )
        .unwrap();
        assert_eq!(sel.chosen, Some(Accelerator::Vulkan), "{}", sel.why());
        let strict = spec_verifier(vec![noisy_spec(0)], Tolerance::SAME_WEIGHTS);
        let (_, sel) = select(
            DeviceRequest::Auto,
            LINUX,
            &Noisy,
            Path::new("m"),
            &OpenOptions::default(),
            &strict,
        )
        .unwrap();
        assert_eq!(sel.chosen, Some(Accelerator::Cpu));
        let s: Spec = cases().remove(0).into();
        assert_eq!(s.across, Across::AllOutputs);
        assert!(matches!(s.expect[0].1, Expect::Recorded(_)));
    }

    #[test]
    fn a_batch_is_judged_by_its_worst_row() {
        // Three right rows and one rotated row: flattened, the cosine hides it.
        let good = [1.0f32, 0.0, 0.0, 0.0];
        let mut w = Vec::new();
        for _ in 0..4 {
            w.extend_from_slice(&good);
        }
        let want = Tensor::f32(vec![4, 4], w.clone()).unwrap();
        let mut g = w;
        g[12..16].copy_from_slice(&[0.8, 0.6, 0.0, 0.0]); // row 3 at cosine 0.8
        let got = Tensor::f32(vec![4, 4], g).unwrap();
        let tol = Tolerance {
            min_cosine: 0.95,
            max_abs: None,
        };
        assert!(
            compare(&got, &want, tol).is_ok(),
            "the flattened batch passes"
        );
        let e = compare_rows(&got, &want, tol).unwrap_err();
        assert!(e.starts_with("row 3: cosine 0.80000"), "{e}");
        let ok = compare_rows(
            &got,
            &want,
            Tolerance {
                min_cosine: 0.7,
                max_abs: None,
            },
        )
        .unwrap();
        assert!((ok.cosine - 0.8).abs() < 1e-6, "{ok:?}");
        assert!((ok.max_abs - 0.6).abs() < 1e-6);
        // As an expectation, in a check and across devices.
        let spec = Spec::new("batch", vec![]).expect("y", Expect::RecordedRows(want.clone()));
        let _ = spec; // checked below against a session that returns `got`
        assert!(compare_rows(&want, &want, tol).is_ok());
        let one = Tensor::f32(vec![4], good.to_vec()).unwrap();
        assert!(
            compare_rows(&one, &one, tol).is_ok(),
            "one dimension is one row set"
        );
        assert!(
            compare_rows(&one, &want, tol)
                .unwrap_err()
                .contains("shape")
        );
    }

    #[test]
    fn recorded_rows_makes_check_specs_report_the_worst_row() {
        struct Rows(Vec<f32>);
        impl Session for Rows {
            fn inputs(&self) -> Vec<TensorInfo> {
                vec![]
            }
            fn outputs(&self) -> Vec<TensorInfo> {
                vec![]
            }
            fn run(
                &self,
                _i: &[(&str, &Tensor)],
                _o: &[&str],
            ) -> Result<Vec<(String, Tensor)>, String> {
                Ok(vec![(
                    "y".into(),
                    Tensor::f32(vec![2, 2], self.0.clone()).unwrap(),
                )])
            }
        }
        let want = Tensor::f32(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let tol = Tolerance {
            min_cosine: 0.85,
            max_abs: None,
        };
        let mk = |e: Expect| Spec::new("b", vec![]).expect("y", e);
        let bad = Rows(vec![1.0, 0.0, 0.6, 0.8]);
        // Whole-batch cosine is 0.9: passes the bar of 0.85; row 1 (0.8) does not.
        assert!(check_specs(&bad, &[mk(Expect::Recorded(want.clone()))], tol).is_ok());
        let e = check_specs(&bad, &[mk(Expect::RecordedRows(want.clone()))], tol).unwrap_err();
        assert!(e.contains("y: row 1: cosine 0.80000"), "{e}");
        let good = Rows(vec![1.0, 0.0, 0.0, 1.0]);
        let ok = check_specs(&good, &[mk(Expect::RecordedRows(want))], tol).unwrap();
        assert!(ok.contains("cosine 1.00000"), "{ok}");
    }
}
