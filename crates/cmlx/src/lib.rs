// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cmlx: the MLX back end of chws, as far as it can be written on a machine
//! without Apple silicon.
//!
//! What is here: the [`Backend`] interface, the rule for where MLX applies
//! (macOS on aarch64, see [`applies`]) and a clear answer everywhere else:
//! [`Cmlx::available`] says "not available on this platform" with the reason,
//! so the format rules skip MLX and `chws::open_best` falls to GGUF or ONNX.
//!
//! What is not here: the call into MLX. Opening a model and running it needs
//! MLX's array framework (C++ with Metal shaders, built by cmake and the Metal
//! toolchain), which only builds on a Mac. `docs/BACKENDS.md` lists what the
//! survey found (`mlx-rs`, `mlx-sys`) and what remains to be done there.
//! Even on Apple silicon this crate answers "not implemented" rather than
//! pretending.

use chws::{Accelerator, Backend, Format, OpenOptions, Platform, Presence, Session};
use std::path::Path;

/// Where MLX can run at all: macOS on an ARM CPU.
pub fn applies(platform: Platform) -> bool {
    platform.apple_silicon()
}

/// The platform this crate was compiled for.
fn compiled_for() -> Platform {
    Platform::current()
}

/// The MLX back end.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cmlx;

impl Cmlx {
    pub fn new() -> Cmlx {
        Cmlx
    }

    /// Why MLX cannot run for `platform`, or `None` when it could.
    pub fn platform_reason(platform: Platform) -> Option<String> {
        if applies(platform) {
            None
        } else {
            Some(format!(
                "not available on this platform: MLX runs on Apple silicon (macOS on aarch64), this is {:?} on {}",
                platform.os,
                if platform.aarch64 {
                    "aarch64"
                } else if platform.x86_64 {
                    "x86_64"
                } else {
                    "another architecture"
                }
            ))
        }
    }

    fn reason(platform: Platform) -> String {
        Cmlx::platform_reason(platform).unwrap_or_else(|| {
            "cmlx has no MLX runtime binding yet; this machine could run MLX, see docs/BACKENDS.md for what remains".into()
        })
    }
}

impl Backend for Cmlx {
    fn id(&self) -> &'static str {
        "cmlx"
    }

    fn format(&self) -> Format {
        Format::Mlx
    }

    /// MLX drives the Apple GPU through Metal and has a CPU stream.
    fn accelerators(&self) -> &'static [Accelerator] {
        &[Accelerator::Metal, Accelerator::Cpu]
    }

    fn available(&self, _a: Accelerator) -> Result<(), String> {
        Err(Cmlx::reason(compiled_for()))
    }

    fn presence(&self, a: Accelerator, platform: Platform) -> Presence {
        chws::probe::presence(a, platform)
    }

    fn open(
        &self,
        _model: &Path,
        a: Accelerator,
        _opts: &OpenOptions,
    ) -> Result<Box<dyn Session>, String> {
        Err(format!("{a}: {}", Cmlx::reason(compiled_for())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chws::Os;

    const MAC: Platform = Platform {
        os: Os::MacOs,
        x86_64: false,
        aarch64: true,
    };
    const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };
    const INTEL_MAC: Platform = Platform {
        os: Os::MacOs,
        x86_64: true,
        aarch64: false,
    };

    #[test]
    fn mlx_applies_to_apple_silicon_only() {
        assert!(applies(MAC));
        assert!(!applies(LINUX));
        assert!(!applies(INTEL_MAC), "Intel Macs have no MLX GPU path");
        assert!(!applies(Platform {
            os: Os::Windows,
            x86_64: false,
            aarch64: true
        }));
    }

    #[test]
    fn the_answer_elsewhere_names_the_platform() {
        let r = Cmlx::platform_reason(LINUX).unwrap();
        assert!(r.contains("not available on this platform"), "{r}");
        assert!(
            r.contains("Apple silicon") && r.contains("Linux") && r.contains("x86_64"),
            "{r}"
        );
        assert!(Cmlx::platform_reason(MAC).is_none());
    }

    #[test]
    fn availability_is_an_error_with_a_reason_and_open_does_not_pretend() {
        let b = Cmlx::new();
        assert_eq!(b.format(), Format::Mlx);
        assert_eq!(b.id(), "cmlx");
        for a in b.accelerators() {
            assert!(b.available(*a).is_err());
        }
        let e = b
            .open(
                Path::new("model"),
                Accelerator::Metal,
                &OpenOptions::default(),
            )
            .err()
            .unwrap();
        assert!(e.starts_with("metal: "), "{e}");
    }

    #[test]
    fn the_probing_rule_is_chws_apple_silicon() {
        let b = Cmlx::new();
        assert_eq!(b.presence(Accelerator::Metal, MAC), Presence::Present);
        assert_eq!(b.presence(Accelerator::Metal, LINUX), Presence::Absent);
    }

    #[test]
    fn the_format_rules_skip_mlx_here() {
        // No machine here can reach MLX, so an MLX offer is rejected and the
        // ONNX one is chosen, with the crate's name in the reason.
        use chws::{Format, Machine, Offer, Precision, Rule};
        let onnx = chws::select::fake::FakeBackend::new(&[(
            Accelerator::Cpu,
            Presence::Present,
            chws::select::fake::Behaviour::Works(1.0),
        )]);
        let hw = chws::probe::scan(LINUX);
        let m = Machine::detect(LINUX, hw, &[&onnx, &Cmlx::new()]);
        let offers = [
            Offer {
                id: "mlx".into(),
                format: Format::Mlx,
                precision: Precision::Q4,
                size_bytes: None,
            },
            Offer {
                id: "onnx".into(),
                format: Format::Onnx,
                precision: Precision::Q8,
                size_bytes: None,
            },
        ];
        let rules: &[Rule] = chws::format::DEFAULT_RULES;
        let r = chws::choose(&offers, &m, rules).unwrap();
        assert_eq!(r.choices.len(), 1);
        assert_eq!(r.choices[0].offer.id, "onnx");
        assert!(r.rejected[0].why.contains("cmlx"), "{}", r.rejected[0].why);
    }
}
