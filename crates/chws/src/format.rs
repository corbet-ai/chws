// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Format selection: which of the model files a library offers to run on this
//! machine, and on what.
//!
//! A library lists its [`Offer`]s (a format and a precision, for instance
//! "ONNX q4" and "MLX 4-bit"). [`Machine::detect`] asks the back ends that are
//! built in what they can reach here. [`choose`] scores every offer by
//! [`Rule`]s, which are plain data ([`DEFAULT_RULES`], or the caller's own),
//! rejects what has no back end or does not fit in memory, and returns the
//! offers best first, each with the reasons for its score. [`open_best`] then
//! walks that list: it resolves the model file, selects the accelerator with
//! the canary, and falls to the next offer when a format cannot be opened at
//! all.
//!
//! Nothing here knows what a model is for.

use crate::backend::{Backend, OpenOptions, Session};
use crate::device::{Accelerator, DeviceRequest, Kind, Os, Platform, plan};
use crate::probe::{Hardware, Presence};
use crate::select::{SelectOptions, Selection, select_with};
use std::fmt;
use std::path::PathBuf;

/// A model file format, and with it the back end that runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// ONNX, run by ONNX Runtime (`cnnx`).
    Onnx,
    /// GGUF, run by ggml/llama.cpp (`cggf`).
    Gguf,
    /// MLX arrays, run by Apple's MLX (`cmlx`).
    Mlx,
}

impl Format {
    pub const ALL: [Format; 3] = [Format::Onnx, Format::Gguf, Format::Mlx];

    pub fn name(self) -> &'static str {
        match self {
            Format::Onnx => "onnx",
            Format::Gguf => "gguf",
            Format::Mlx => "mlx",
        }
    }

    /// The crate that runs this format.
    pub fn backend_id(self) -> &'static str {
        match self {
            Format::Onnx => "cnnx",
            Format::Gguf => "cggf",
            Format::Mlx => "cmlx",
        }
    }

    pub fn from_name(s: &str) -> Option<Format> {
        Format::ALL
            .into_iter()
            .find(|f| f.name().eq_ignore_ascii_case(s.trim()))
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The numeric precision of the weights, in the few classes the rules tell
/// apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    Fp32,
    /// Half precision (fp16 or bf16).
    Fp16,
    /// 8-bit weights.
    Q8,
    /// 4-bit weights, activations in full precision.
    Q4,
    /// 4-bit weights, activations in half precision.
    Q4F16,
}

impl Precision {
    pub const ALL: [Precision; 5] = [
        Precision::Fp32,
        Precision::Fp16,
        Precision::Q8,
        Precision::Q4,
        Precision::Q4F16,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Precision::Fp32 => "fp32",
            Precision::Fp16 => "fp16",
            Precision::Q8 => "q8",
            Precision::Q4 => "q4",
            Precision::Q4F16 => "q4f16",
        }
    }

    /// Reads the labels model hubs use: `fp32`/`f32`, `fp16`/`f16`/`bf16`,
    /// `q8`/`q8_0`/`int8`, `q4`/`q4_0`/`q4_k_m`/`int4`/`4bit`, `q4f16`.
    pub fn from_label(s: &str) -> Option<Precision> {
        let t = s.trim().to_ascii_lowercase().replace('-', "_");
        Some(match t.as_str() {
            "fp32" | "f32" | "float32" | "full" => Precision::Fp32,
            "fp16" | "f16" | "bf16" | "float16" | "half" => Precision::Fp16,
            "q4f16" => Precision::Q4F16,
            _ if t.starts_with("q8") || t == "int8" || t == "8bit" => Precision::Q8,
            _ if t.starts_with("q4") || t == "int4" || t == "4bit" => Precision::Q4,
            _ => return None,
        })
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One model file set a library can run: what the library calls it, in which
/// format and precision, and how big it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    /// The library's own name for it (a pack id in the store).
    pub id: String,
    pub format: Format,
    pub precision: Precision,
    /// Bytes the weights take in memory, about; `None` skips the memory check.
    pub size_bytes: Option<u64>,
}

/// The accelerators a format's back end can reach on this machine, in the
/// order `auto` tries them, ending in the CPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reach {
    pub format: Format,
    pub accelerators: Vec<Accelerator>,
}

/// The machine as the format rules see it.
#[derive(Clone, Debug)]
pub struct Machine {
    pub platform: Platform,
    pub hardware: Hardware,
    /// One entry per back end that is built in. A format without an entry
    /// cannot run here.
    pub reach: Vec<Reach>,
}

impl Machine {
    /// Ask every back end what it can reach: an accelerator counts when the
    /// back end has code for it, the build has it, and the machine does not
    /// plainly lack the hardware. A back end that reaches nothing is left out,
    /// so its format is rejected with "no back end is built in".
    pub fn detect(platform: Platform, hardware: Hardware, backends: &[&dyn Backend]) -> Machine {
        let order = plan(DeviceRequest::Auto, platform);
        let reach = backends
            .iter()
            .map(|b| Reach {
                format: b.format(),
                accelerators: order
                    .iter()
                    .copied()
                    .filter(|&a| {
                        b.accelerators().contains(&a)
                            && b.available(a).is_ok()
                            && (a == Accelerator::Cpu
                                || b.presence(a, platform) != Presence::Absent)
                    })
                    .collect(),
            })
            // A back end that reaches nothing here is not a back end here.
            .filter(|r: &Reach| !r.accelerators.is_empty())
            .collect();
        Machine {
            platform,
            hardware,
            reach,
        }
    }

    fn reach_of(&self, f: Format) -> Option<&Reach> {
        self.reach.iter().find(|r| r.format == f)
    }

    fn ram(&self) -> Option<u64> {
        self.hardware.cpu.ram_bytes
    }
}

/// One scoring rule. Every field that is `Some` must match; the score of every
/// matching rule is added up. Plain data, so a caller can pass its own list.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub name: &'static str,
    pub format: Option<Format>,
    pub precision: Option<Precision>,
    pub os: Option<Os>,
    /// Requires Apple silicon.
    pub apple_silicon: bool,
    /// The kind of the best accelerator this offer would run on here.
    pub best: Option<Kind>,
    pub score: i32,
    pub reason: &'static str,
}

const NONE: Rule = Rule {
    name: "",
    format: None,
    precision: None,
    os: None,
    apple_silicon: false,
    best: None,
    score: 0,
    reason: "",
};

/// The rules chws ships. The numbers only order offers; what matters is which
/// rule fires, and its reason is part of the answer.
///
/// The owner's guidance: depending on the platform the format differs, MLX is
/// likely better on Apple, some devices shine with GGUF, most with ONNX.
pub const DEFAULT_RULES: &[Rule] = &[
    Rule {
        name: "onnx-reach",
        format: Some(Format::Onnx),
        score: 10,
        reason: "ONNX Runtime reaches the most hardware and is the fallback everywhere",
        ..NONE
    },
    Rule {
        name: "onnx-npu",
        format: Some(Format::Onnx),
        best: Some(Kind::Npu),
        score: 25,
        reason: "only ONNX Runtime drives the NPU this machine has",
        ..NONE
    },
    Rule {
        name: "gguf-base",
        format: Some(Format::Gguf),
        score: 5,
        reason: "GGUF: one file, quantised weights, ggml kernels",
        ..NONE
    },
    Rule {
        name: "gguf-gpu",
        format: Some(Format::Gguf),
        best: Some(Kind::Gpu),
        score: 8,
        reason: "ggml has hand-tuned GPU kernels (CUDA, HIP, Vulkan, Metal)",
        ..NONE
    },
    Rule {
        name: "mlx-apple",
        format: Some(Format::Mlx),
        os: Some(Os::MacOs),
        apple_silicon: true,
        best: Some(Kind::Gpu),
        score: 40,
        reason: "MLX is Apple's own array framework: unified memory and Metal kernels",
        ..NONE
    },
    Rule {
        name: "gguf-apple",
        format: Some(Format::Gguf),
        os: Some(Os::MacOs),
        apple_silicon: true,
        best: Some(Kind::Gpu),
        score: 10,
        reason: "ggml runs on Metal on Apple silicon",
        ..NONE
    },
    Rule {
        name: "gpu-half",
        precision: Some(Precision::Fp16),
        best: Some(Kind::Gpu),
        score: 6,
        reason: "GPUs compute natively in half precision",
        ..NONE
    },
    Rule {
        name: "gpu-q4f16",
        precision: Some(Precision::Q4F16),
        best: Some(Kind::Gpu),
        score: 4,
        reason: "small weights and half-precision activations suit a GPU",
        ..NONE
    },
    Rule {
        name: "gpu-q8",
        precision: Some(Precision::Q8),
        best: Some(Kind::Gpu),
        score: 3,
        reason: "8-bit weights lose little and halve the memory traffic",
        ..NONE
    },
    Rule {
        name: "gpu-fp32",
        precision: Some(Precision::Fp32),
        best: Some(Kind::Gpu),
        score: 2,
        reason: "full precision runs everywhere on a GPU",
        ..NONE
    },
    Rule {
        name: "cpu-q8",
        precision: Some(Precision::Q8),
        best: Some(Kind::Cpu),
        score: 6,
        reason: "8-bit weights halve the memory traffic that bounds a CPU",
        ..NONE
    },
    Rule {
        name: "cpu-q4",
        precision: Some(Precision::Q4),
        best: Some(Kind::Cpu),
        score: 5,
        reason: "4-bit weights quarter the memory traffic that bounds a CPU",
        ..NONE
    },
    Rule {
        name: "cpu-no-half",
        precision: Some(Precision::Fp16),
        best: Some(Kind::Cpu),
        score: -6,
        reason: "most CPUs have no half-precision arithmetic and convert on every use",
        ..NONE
    },
    Rule {
        name: "cpu-no-q4f16",
        precision: Some(Precision::Q4F16),
        best: Some(Kind::Cpu),
        score: -6,
        reason: "half-precision activations are slow on most CPUs",
        ..NONE
    },
    Rule {
        name: "npu-half",
        precision: Some(Precision::Fp16),
        best: Some(Kind::Npu),
        score: 5,
        reason: "NPUs run half precision or 8-bit natively",
        ..NONE
    },
    Rule {
        name: "npu-q8",
        precision: Some(Precision::Q8),
        best: Some(Kind::Npu),
        score: 4,
        reason: "NPUs run half precision or 8-bit natively",
        ..NONE
    },
];

impl Rule {
    fn matches(&self, f: Format, p: Precision, best: Kind, m: &Machine) -> bool {
        self.format.is_none_or(|x| x == f)
            && self.precision.is_none_or(|x| x == p)
            && self.os.is_none_or(|x| x == m.platform.os)
            && (!self.apple_silicon || m.platform.apple_silicon())
            && self.best.is_none_or(|x| x == best)
    }
}

/// An offer that can run here, with its score and the reasons for it.
#[derive(Clone, Debug)]
pub struct Choice {
    pub offer: Offer,
    pub score: i32,
    /// The kind of the best accelerator this offer would run on.
    pub best: Kind,
    /// The accelerators its back end would try, best first.
    pub devices: Vec<Accelerator>,
    /// One line per rule that fired, and per adjustment.
    pub reasons: Vec<String>,
}

impl Choice {
    pub fn explain(&self) -> String {
        format!(
            "{} ({} {}, score {}, on {}): {}",
            self.offer.id,
            self.offer.format,
            self.offer.precision,
            self.score,
            self.best,
            self.reasons.join("; ")
        )
    }
}

/// An offer that cannot run here, and why.
#[derive(Clone, Debug)]
pub struct Rejected {
    pub offer: Offer,
    pub why: String,
}

/// The offers that can run here, best first, and those that cannot.
#[derive(Clone, Debug)]
pub struct Ranking {
    pub choices: Vec<Choice>,
    pub rejected: Vec<Rejected>,
}

impl Ranking {
    /// The whole answer in text: the ranking and every rejection.
    pub fn why(&self) -> String {
        let mut s = String::new();
        for (i, c) in self.choices.iter().enumerate() {
            s.push_str(&format!("{}. {}\n", i + 1, c.explain()));
        }
        for r in &self.rejected {
            s.push_str(&format!("rejected {}: {}\n", r.offer.id, r.why));
        }
        s.trim_end().to_string()
    }
}

/// No offer can run here; holds the reasons.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoOffer(pub String);

impl fmt::Display for NoOffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no model file can run on this machine: {}", self.0)
    }
}

impl std::error::Error for NoOffer {}

fn kind_of_best(reach: &Reach) -> Kind {
    reach.accelerators.first().map_or(Kind::Cpu, |a| a.kind())
}

/// Share of the memory budget a model may take; the rest is the runtime's
/// working memory, the operating system and everyone else.
const MEMORY_SHARE_NUM: u64 = 3;
const MEMORY_SHARE_DEN: u64 = 4;

fn fits(size: u64, budget: Option<u64>) -> bool {
    budget.is_none_or(|b| size <= b / MEMORY_SHARE_DEN * MEMORY_SHARE_NUM)
}

/// Score `offers` for `machine` with `rules`.
///
/// An offer is rejected when no built-in back end runs its format, or when it
/// is known not to fit in the memory of the best device; a GPU offer that does
/// not fit in video memory is tried on the CPU instead, and when nothing fits
/// anywhere the smallest offer stays, with a note. Ties go to the smaller
/// offer, then to the earlier one.
pub fn choose(offers: &[Offer], machine: &Machine, rules: &[Rule]) -> Result<Ranking, NoOffer> {
    let mut rejected = Vec::new();
    let mut scored: Vec<(Choice, usize)> = Vec::new();
    for (i, o) in offers.iter().enumerate() {
        let Some(reach) = machine.reach_of(o.format) else {
            rejected.push(Rejected {
                offer: o.clone(),
                why: format!("no {} back end is built in", o.format.backend_id()),
            });
            continue;
        };
        let mut best = kind_of_best(reach);
        let mut devices = reach.accelerators.clone();
        let mut reasons = Vec::new();
        if let Some(size) = o.size_bytes {
            let budget = |k: Kind| match k {
                Kind::Gpu => machine.hardware.gpu_memory_budget().or(machine.ram()),
                _ => machine.ram(),
            };
            if best != Kind::Cpu && !fits(size, budget(best)) {
                // Falls to the CPU, when the back end has one.
                if reach.accelerators.contains(&Accelerator::Cpu) {
                    reasons.push(format!(
                        "{:.1} GiB does not fit in the {best}'s memory: runs on the CPU",
                        size as f64 / (1u64 << 30) as f64
                    ));
                    best = Kind::Cpu;
                    devices = vec![Accelerator::Cpu];
                }
            }
        }
        let mut score = 0;
        for r in rules
            .iter()
            .filter(|r| r.matches(o.format, o.precision, best, machine))
        {
            score += r.score;
            reasons.push(format!("{}: {} ({:+})", r.name, r.reason, r.score));
        }
        scored.push((
            Choice {
                offer: o.clone(),
                score,
                best,
                devices,
                reasons,
            },
            i,
        ));
    }

    // Memory: drop what does not fit the device it would run on, unless that
    // leaves nothing.
    let unfit = |c: &Choice| {
        let Some(size) = c.offer.size_bytes else {
            return false;
        };
        let budget = match c.best {
            Kind::Gpu => machine.hardware.gpu_memory_budget().or(machine.ram()),
            _ => machine.ram(),
        };
        !fits(size, budget)
    };
    if scored.iter().any(|(c, _)| !unfit(c)) {
        let (keep, drop): (Vec<_>, Vec<_>) = scored.into_iter().partition(|(c, _)| !unfit(c));
        for (c, _) in drop {
            rejected.push(Rejected {
                why: format!(
                    "{:.1} GiB does not fit in the memory of the {}",
                    c.offer.size_bytes.unwrap_or(0) as f64 / (1u64 << 30) as f64,
                    c.best
                ),
                offer: c.offer,
            });
        }
        scored = keep;
    } else {
        for (c, _) in scored.iter_mut().filter(|(c, _)| unfit(c)) {
            c.reasons
                .push("does not fit in memory, kept because nothing else can run".into());
        }
    }

    if scored.is_empty() {
        return Err(NoOffer(
            rejected
                .iter()
                .map(|r| format!("{}: {}", r.offer.id, r.why))
                .collect::<Vec<_>>()
                .join("; "),
        ));
    }
    scored.sort_by(|(a, ia), (b, ib)| {
        b.score
            .cmp(&a.score)
            .then(
                a.offer
                    .size_bytes
                    .unwrap_or(u64::MAX)
                    .cmp(&b.offer.size_bytes.unwrap_or(u64::MAX)),
            )
            .then(ia.cmp(ib))
    });
    Ok(Ranking {
        choices: scored.into_iter().map(|(c, _)| c).collect(),
        rejected,
    })
}

/// A model opened by [`open_best`].
pub struct Opened {
    pub session: Box<dyn Session>,
    pub selection: Selection,
    pub choice: Choice,
}

/// Open the best offer that works.
///
/// For each choice in order: find the back end of its format in `backends`,
/// ask `resolve` for the model file (a library looks it up in its store), and
/// [`select`] an accelerator for `request`. The first choice that opens and
/// verifies wins; a choice that cannot is recorded and the next is tried. The
/// error holds the whole record.
pub fn open_best(
    ranking: &Ranking,
    backends: &[&dyn Backend],
    platform: Platform,
    request: DeviceRequest,
    opts: &OpenOptions,
    resolve: &dyn Fn(&Choice) -> Result<PathBuf, String>,
    verify: &dyn Fn(&dyn Session) -> Result<String, String>,
) -> Result<Opened, String> {
    open_best_with(
        ranking,
        backends,
        platform,
        request,
        opts,
        &SelectOptions::default(),
        resolve,
        verify,
    )
}

/// [`open_best`] with the model's own `auto` policy.
#[allow(clippy::too_many_arguments)]
pub fn open_best_with(
    ranking: &Ranking,
    backends: &[&dyn Backend],
    platform: Platform,
    request: DeviceRequest,
    opts: &OpenOptions,
    so: &SelectOptions,
    resolve: &dyn Fn(&Choice) -> Result<PathBuf, String>,
    verify: &dyn Fn(&dyn Session) -> Result<String, String>,
) -> Result<Opened, String> {
    let mut record = Vec::new();
    for c in &ranking.choices {
        let Some(b) = backends.iter().find(|b| b.format() == c.offer.format) else {
            record.push(format!(
                "{}: no back end for {}",
                c.offer.id, c.offer.format
            ));
            continue;
        };
        let path = match resolve(c) {
            Ok(p) => p,
            Err(e) => {
                record.push(format!("{}: {e}", c.offer.id));
                continue;
            }
        };
        match select_with(request, platform, *b, &path, opts, so, verify) {
            Ok((session, selection)) => {
                return Ok(Opened {
                    session,
                    selection,
                    choice: c.clone(),
                });
            }
            Err(sel) => record.push(format!("{}:\n{}", c.offer.id, sel.why())),
        }
    }
    Err(format!("no offer could be opened:\n{}", record.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::{Cpu, Gpu, Npu, Vendor};
    use crate::select::fake::{Behaviour, FakeBackend};

    const GIB: u64 = 1 << 30;

    const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };
    const MAC: Platform = Platform {
        os: Os::MacOs,
        x86_64: false,
        aarch64: true,
    };

    fn hw(ram_gib: u64, gpu_vram_gib: Option<u64>, npu: bool) -> Hardware {
        Hardware {
            cpu: Cpu {
                threads: 8,
                ram_bytes: Some(ram_gib * GIB),
            },
            gpus: gpu_vram_gib
                .map(|v| {
                    vec![Gpu {
                        vendor: Vendor::Amd,
                        device_id: None,
                        driver: None,
                        vram_bytes: Some(v * GIB),
                        unified_memory: false,
                    }]
                })
                .unwrap_or_default(),
            npus: if npu {
                vec![Npu {
                    vendor: Vendor::Intel,
                    node: "/dev/accel/accel0".into(),
                }]
            } else {
                vec![]
            },
        }
    }

    fn machine(p: Platform, h: Hardware, reach: &[(Format, &[Accelerator])]) -> Machine {
        Machine {
            platform: p,
            hardware: h,
            reach: reach
                .iter()
                .map(|(f, a)| Reach {
                    format: *f,
                    accelerators: a.to_vec(),
                })
                .collect(),
        }
    }

    fn offer(id: &str, f: Format, p: Precision, gib: Option<f64>) -> Offer {
        Offer {
            id: id.into(),
            format: f,
            precision: p,
            size_bytes: gib.map(|g| (g * GIB as f64) as u64),
        }
    }

    use Accelerator::*;

    #[test]
    fn labels_parse() {
        for (s, p) in [
            ("fp32", Precision::Fp32),
            ("F16", Precision::Fp16),
            ("bf16", Precision::Fp16),
            ("Q8_0", Precision::Q8),
            ("q4_k_m", Precision::Q4),
            ("int4", Precision::Q4),
            ("q4f16", Precision::Q4F16),
        ] {
            assert_eq!(Precision::from_label(s), Some(p), "{s}");
        }
        assert_eq!(Precision::from_label("mxfp4"), None);
        assert_eq!(Format::from_name("GGUF"), Some(Format::Gguf));
        assert_eq!(Format::Mlx.backend_id(), "cmlx");
        for p in Precision::ALL {
            assert_eq!(Precision::from_label(p.label()), Some(p));
        }
    }

    #[test]
    fn apple_silicon_prefers_mlx_then_gguf_then_onnx() {
        let m = machine(
            MAC,
            Hardware {
                gpus: vec![Gpu {
                    vendor: Vendor::Apple,
                    device_id: None,
                    driver: None,
                    vram_bytes: None,
                    unified_memory: true,
                }],
                ..hw(16, None, false)
            },
            &[
                (Format::Onnx, &[Cpu]),
                (Format::Gguf, &[Metal, Cpu]),
                (Format::Mlx, &[Metal, Cpu]),
            ],
        );
        let offers = [
            offer("onnx-q8", Format::Onnx, Precision::Q8, Some(0.3)),
            offer("gguf-q8", Format::Gguf, Precision::Q8, Some(0.3)),
            offer("mlx-4bit", Format::Mlx, Precision::Q4, Some(0.2)),
        ];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        let ids: Vec<_> = r.choices.iter().map(|c| c.offer.id.as_str()).collect();
        assert_eq!(ids, ["mlx-4bit", "gguf-q8", "onnx-q8"], "{}", r.why());
        assert!(r.choices[0].explain().contains("mlx-apple"));
        assert_eq!(r.choices[0].devices, [Metal, Cpu]);
    }

    #[test]
    fn an_npu_goes_to_onnx() {
        let m = machine(
            LINUX,
            hw(32, None, true),
            &[(Format::Onnx, &[OpenVinoNpu, Cpu]), (Format::Gguf, &[Cpu])],
        );
        let offers = [
            offer("gguf-q8", Format::Gguf, Precision::Q8, None),
            offer("onnx-fp16", Format::Onnx, Precision::Fp16, None),
        ];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        assert_eq!(r.choices[0].offer.id, "onnx-fp16");
        assert_eq!(r.choices[0].best, Kind::Npu);
        assert!(r.choices[0].explain().contains("onnx-npu"));
    }

    #[test]
    fn a_cpu_machine_takes_the_quantised_file_not_the_half_precision_one() {
        let m = machine(LINUX, hw(16, None, false), &[(Format::Onnx, &[Cpu])]);
        let offers = [
            offer("fp16", Format::Onnx, Precision::Fp16, Some(0.6)),
            offer("fp32", Format::Onnx, Precision::Fp32, Some(1.2)),
            offer("q8", Format::Onnx, Precision::Q8, Some(0.3)),
            offer("q4", Format::Onnx, Precision::Q4, Some(0.17)),
        ];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        let ids: Vec<_> = r.choices.iter().map(|c| c.offer.id.as_str()).collect();
        assert_eq!(ids, ["q8", "q4", "fp32", "fp16"], "{}", r.why());
    }

    #[test]
    fn a_gpu_machine_takes_half_precision() {
        let m = machine(
            LINUX,
            hw(32, Some(16), false),
            &[(Format::Onnx, &[WebGpu, Cpu])],
        );
        let offers = [
            offer("fp32", Format::Onnx, Precision::Fp32, Some(1.2)),
            offer("fp16", Format::Onnx, Precision::Fp16, Some(0.6)),
            offer("q4", Format::Onnx, Precision::Q4, Some(0.17)),
        ];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        assert_eq!(r.choices[0].offer.id, "fp16", "{}", r.why());
        assert_eq!(r.choices[0].devices, [WebGpu, Cpu]);
    }

    #[test]
    fn a_format_without_a_back_end_is_rejected_with_the_crate_name() {
        let m = machine(LINUX, hw(8, None, false), &[(Format::Onnx, &[Cpu])]);
        let offers = [
            offer("mlx", Format::Mlx, Precision::Q4, None),
            offer("onnx", Format::Onnx, Precision::Q8, None),
        ];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        assert_eq!(r.choices.len(), 1);
        assert_eq!(r.rejected[0].offer.id, "mlx");
        assert!(r.rejected[0].why.contains("cmlx"));
        let e = choose(&offers[..1], &m, DEFAULT_RULES).unwrap_err();
        assert!(e.to_string().contains("cmlx"), "{e}");
    }

    #[test]
    fn what_does_not_fit_in_video_memory_runs_on_the_cpu() {
        // 8 GiB of weights, 4 GiB of video memory, 64 GiB of RAM.
        let m = machine(
            LINUX,
            hw(64, Some(4), false),
            &[(Format::Onnx, &[WebGpu, Cpu])],
        );
        let offers = [offer("big", Format::Onnx, Precision::Fp16, Some(8.0))];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        assert_eq!(r.choices[0].best, Kind::Cpu);
        assert_eq!(r.choices[0].devices, [Cpu]);
        assert!(r.choices[0].explain().contains("does not fit"));
    }

    #[test]
    fn what_fits_nowhere_is_dropped_unless_it_is_all_there_is() {
        let m = machine(LINUX, hw(2, None, false), &[(Format::Onnx, &[Cpu])]);
        let offers = [
            offer("huge", Format::Onnx, Precision::Q8, Some(8.0)),
            offer("small", Format::Onnx, Precision::Fp32, Some(0.5)),
        ];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        assert_eq!(r.choices.len(), 1);
        assert_eq!(r.choices[0].offer.id, "small");
        assert_eq!(r.rejected[0].offer.id, "huge");

        let only = choose(&offers[..1], &m, DEFAULT_RULES).unwrap();
        assert_eq!(only.choices[0].offer.id, "huge");
        assert!(
            only.choices[0]
                .explain()
                .contains("kept because nothing else")
        );
    }

    #[test]
    fn rules_are_data_the_caller_can_replace() {
        let m = machine(
            LINUX,
            hw(16, None, false),
            &[(Format::Onnx, &[Cpu]), (Format::Gguf, &[Cpu])],
        );
        let offers = [
            offer("onnx", Format::Onnx, Precision::Q8, None),
            offer("gguf", Format::Gguf, Precision::Q8, None),
        ];
        assert_eq!(
            choose(&offers, &m, DEFAULT_RULES).unwrap().choices[0]
                .offer
                .id,
            "onnx"
        );
        let mine = [Rule {
            name: "mine",
            format: Some(Format::Gguf),
            score: 100,
            reason: "the owner likes it",
            ..NONE
        }];
        let r = choose(&offers, &m, &mine).unwrap();
        assert_eq!(r.choices[0].offer.id, "gguf");
        assert!(r.choices[0].explain().contains("the owner likes it"));
    }

    #[test]
    fn ties_go_to_the_smaller_file_then_the_earlier_offer() {
        let m = machine(LINUX, hw(16, None, false), &[(Format::Onnx, &[Cpu])]);
        let offers = [
            offer("a", Format::Onnx, Precision::Q8, Some(0.4)),
            offer("b", Format::Onnx, Precision::Q8, Some(0.3)),
            offer("c", Format::Onnx, Precision::Q8, Some(0.3)),
        ];
        let r = choose(&offers, &m, DEFAULT_RULES).unwrap();
        let ids: Vec<_> = r.choices.iter().map(|c| c.offer.id.as_str()).collect();
        assert_eq!(ids, ["b", "c", "a"]);
    }

    #[test]
    fn detect_asks_the_back_ends_what_they_reach() {
        use crate::select::fake::Behaviour::Works;
        let onnx = FakeBackend::new(&[
            (Cuda, Presence::Absent, Works(1.0)),
            (WebGpu, Presence::Present, Works(1.0)),
            (Cpu, Presence::Present, Works(1.0)),
        ]);
        let m = Machine::detect(LINUX, hw(8, Some(8), false), &[&onnx]);
        assert_eq!(m.reach.len(), 1);
        assert_eq!(m.reach[0].format, Format::Onnx);
        // CUDA's hardware is absent; Vulkan is not built in the fake.
        assert_eq!(m.reach[0].accelerators, [WebGpu, Cpu]);
    }

    #[test]
    fn a_back_end_that_reaches_nothing_is_left_out() {
        let mut gguf = FakeBackend::new(&[]);
        gguf.format = Format::Gguf;
        let m = Machine::detect(LINUX, hw(8, None, false), &[&gguf]);
        assert!(m.reach.is_empty());
    }

    #[test]
    fn open_best_falls_to_the_next_offer() {
        // The first format opens nowhere; the second works on the CPU.
        let mut gguf = FakeBackend::new(&[(Cpu, Presence::Present, Behaviour::Fails("bad file"))]);
        gguf.format = Format::Gguf;
        let onnx = FakeBackend::new(&[(Cpu, Presence::Present, Behaviour::Works(1.0))]);
        let m = machine(
            LINUX,
            hw(16, None, false),
            &[(Format::Onnx, &[Cpu]), (Format::Gguf, &[Cpu])],
        );
        let offers = [
            offer("gguf", Format::Gguf, Precision::Q8, None),
            offer("onnx", Format::Onnx, Precision::Q8, None),
        ];
        let rules = [Rule {
            name: "gguf-first",
            format: Some(Format::Gguf),
            score: 50,
            reason: "test",
            ..NONE
        }];
        let r = choose(&offers, &m, &rules).unwrap();
        assert_eq!(r.choices[0].offer.id, "gguf");
        let opened = open_best(
            &r,
            &[&gguf, &onnx],
            LINUX,
            DeviceRequest::Auto,
            &OpenOptions::default(),
            &|c| Ok(PathBuf::from(&c.offer.id)),
            &|_| Ok("ok".into()),
        )
        .unwrap();
        assert_eq!(opened.choice.offer.id, "onnx");
        assert_eq!(opened.selection.chosen, Some(Cpu));
        assert_eq!(gguf.opened(), vec![Cpu], "the first offer was really tried");

        // Nothing opens: the error carries every record.
        let err = open_best(
            &r,
            &[&gguf, &onnx],
            LINUX,
            DeviceRequest::Auto,
            &OpenOptions::default(),
            &|c| Err(format!("{} is not downloaded", c.offer.id)),
            &|_| Ok("ok".into()),
        )
        .err()
        .unwrap();
        assert!(
            err.contains("gguf is not downloaded") && err.contains("onnx is not downloaded"),
            "{err}"
        );
    }
}
