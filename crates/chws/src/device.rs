// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Which hardware, by which method: the vocabulary of device selection.
//!
//! An [`Accelerator`] is a pair of a method (an ONNX Runtime execution
//! provider, a llama.cpp or MLX device) and the kind of hardware it drives. A
//! [`DeviceRequest`] is what the caller asks for, as a short label (`"auto"`,
//! `"gpu"`, `"npu"`, `"cpu"` or the name of one accelerator). [`plan`] turns a
//! request into the ordered list of accelerators to try; it is a pure function
//! of the request and the [`Platform`], so the whole ordering is in this file
//! and testable.

use std::fmt;
use std::str::FromStr;

/// The kind of hardware an accelerator drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Cpu,
    Gpu,
    Npu,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Kind::Cpu => "cpu",
            Kind::Gpu => "gpu",
            Kind::Npu => "npu",
        })
    }
}

/// One method of running a model on one kind of hardware.
///
/// The list is the union over all back ends; a back end says which of them it
/// can drive ([`crate::Backend::accelerators`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Accelerator {
    /// The CPU, by the back end's own kernels. Always available.
    Cpu,
    /// NVIDIA GPUs, CUDA.
    Cuda,
    /// NVIDIA GPUs, TensorRT (builds an engine per input shape: forced only).
    TensorRt,
    /// Direct3D 12 GPUs on Windows, DirectML.
    DirectMl,
    /// NPUs on Windows (Intel, AMD, Qualcomm), DirectML with the NPU filter.
    DirectMlNpu,
    /// Apple silicon: Neural Engine and GPU, Core ML (forced only).
    CoreMl,
    /// Any GPU through Vulkan, Direct3D 12 or Metal (Dawn), the WebGPU provider.
    WebGpu,
    /// Intel NPU (Core Ultra), OpenVINO.
    OpenVinoNpu,
    /// Intel GPU, OpenVINO.
    OpenVinoGpu,
    /// Intel/AMD CPU through OpenVINO (a measurement aid, never chosen by `auto`).
    OpenVinoCpu,
    /// AMD GPUs, MIGraphX on ROCm (compiles per input shape: forced only).
    MiGraphX,
    /// Qualcomm NPU, QNN (forced only).
    Qnn,
    /// Any GPU with a Vulkan driver, directly (ggml's Vulkan kernels).
    Vulkan,
    /// AMD GPUs, ROCm/HIP kernels (ggml).
    Rocm,
    /// Apple GPUs, Metal (ggml, MLX).
    Metal,
}

impl Accelerator {
    pub const ALL: [Accelerator; 15] = [
        Accelerator::Cpu,
        Accelerator::Cuda,
        Accelerator::TensorRt,
        Accelerator::DirectMl,
        Accelerator::DirectMlNpu,
        Accelerator::CoreMl,
        Accelerator::WebGpu,
        Accelerator::OpenVinoNpu,
        Accelerator::OpenVinoGpu,
        Accelerator::OpenVinoCpu,
        Accelerator::MiGraphX,
        Accelerator::Qnn,
        Accelerator::Vulkan,
        Accelerator::Rocm,
        Accelerator::Metal,
    ];

    /// The label used in requests and reports.
    pub fn name(self) -> &'static str {
        match self {
            Accelerator::Cpu => "cpu",
            Accelerator::Cuda => "cuda",
            Accelerator::TensorRt => "tensorrt",
            Accelerator::DirectMl => "directml",
            Accelerator::DirectMlNpu => "directml-npu",
            Accelerator::CoreMl => "coreml",
            Accelerator::WebGpu => "webgpu",
            Accelerator::OpenVinoNpu => "openvino-npu",
            Accelerator::OpenVinoGpu => "openvino-gpu",
            Accelerator::OpenVinoCpu => "openvino-cpu",
            Accelerator::MiGraphX => "migraphx",
            Accelerator::Qnn => "qnn",
            Accelerator::Vulkan => "vulkan",
            Accelerator::Rocm => "rocm",
            Accelerator::Metal => "metal",
        }
    }

    pub fn kind(self) -> Kind {
        match self {
            Accelerator::Cpu | Accelerator::OpenVinoCpu => Kind::Cpu,
            Accelerator::Cuda
            | Accelerator::TensorRt
            | Accelerator::WebGpu
            | Accelerator::OpenVinoGpu
            | Accelerator::DirectMl
            | Accelerator::MiGraphX
            | Accelerator::Vulkan
            | Accelerator::Rocm
            | Accelerator::Metal => Kind::Gpu,
            Accelerator::CoreMl
            | Accelerator::OpenVinoNpu
            | Accelerator::DirectMlNpu
            | Accelerator::Qnn => Kind::Npu,
        }
    }

    /// Whether `auto` may pick this accelerator. Methods that compile a graph
    /// per input shape (TensorRT, MIGraphX, QNN), run most operators of typical
    /// graphs on the CPU anyway (Core ML), or only measure (OpenVINO on the CPU)
    /// are used when named.
    pub fn auto_eligible(self) -> bool {
        !matches!(
            self,
            Accelerator::TensorRt
                | Accelerator::MiGraphX
                | Accelerator::Qnn
                | Accelerator::CoreMl
                | Accelerator::OpenVinoCpu
                | Accelerator::DirectMlNpu
        )
    }

    pub fn from_name(name: &str) -> Option<Accelerator> {
        Accelerator::ALL
            .into_iter()
            .find(|a| a.name().eq_ignore_ascii_case(name))
    }
}

impl fmt::Display for Accelerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What the caller asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum DeviceRequest {
    /// The best hardware the machine has; falls back step by step to the CPU.
    #[default]
    Auto,
    /// A GPU if one works, otherwise the CPU.
    Gpu,
    /// An NPU if one works, otherwise the CPU.
    Npu,
    /// Exactly this accelerator. It is never replaced: if it cannot be used,
    /// opening fails with the reason.
    Only(Accelerator),
}

impl DeviceRequest {
    /// The label this request parses from.
    pub fn label(self) -> String {
        match self {
            DeviceRequest::Auto => "auto".into(),
            DeviceRequest::Gpu => "gpu".into(),
            DeviceRequest::Npu => "npu".into(),
            DeviceRequest::Only(a) => a.name().into(),
        }
    }

    /// Whether a failure of every named accelerator is an error (no CPU
    /// fallback).
    pub fn strict(self) -> bool {
        matches!(self, DeviceRequest::Only(_))
    }
}

impl fmt::Display for DeviceRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// A label that names no request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownDevice(pub String);

impl fmt::Display for UnknownDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown device {:?}; expected auto, gpu, npu or one of: {}",
            self.0,
            Accelerator::ALL.map(Accelerator::name).join(", ")
        )
    }
}

impl std::error::Error for UnknownDevice {}

impl FromStr for DeviceRequest {
    type Err = UnknownDevice;

    /// `""`, `auto`, `gpu`, `npu`, `cpu` or an accelerator name; case does not
    /// matter. `openvino` alone means the NPU, the reason to pick OpenVINO.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t = s.trim().to_ascii_lowercase();
        Ok(match t.as_str() {
            "" | "auto" => DeviceRequest::Auto,
            "gpu" => DeviceRequest::Gpu,
            "npu" => DeviceRequest::Npu,
            "openvino" => DeviceRequest::Only(Accelerator::OpenVinoNpu),
            other => DeviceRequest::Only(
                Accelerator::from_name(other).ok_or_else(|| UnknownDevice(s.to_string()))?,
            ),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Os {
    Linux,
    Windows,
    MacOs,
    Other,
}

/// The operating system and CPU architecture, as far as the ordering needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Platform {
    pub os: Os,
    pub x86_64: bool,
    pub aarch64: bool,
}

impl Platform {
    pub fn current() -> Platform {
        Platform {
            os: if cfg!(target_os = "linux") {
                Os::Linux
            } else if cfg!(target_os = "windows") {
                Os::Windows
            } else if cfg!(target_os = "macos") {
                Os::MacOs
            } else {
                Os::Other
            },
            x86_64: cfg!(target_arch = "x86_64"),
            aarch64: cfg!(target_arch = "aarch64"),
        }
    }

    /// Apple silicon: macOS on an ARM CPU, where the GPU shares the memory.
    pub fn apple_silicon(self) -> bool {
        self.os == Os::MacOs && self.aarch64
    }
}

/// The accelerators `auto` considers, best first (the CPU last).
///
/// The order is by what the hardware class is known to do well: a discrete
/// NVIDIA GPU through CUDA, then any other GPU, then the NPU, then the CPU.
/// Accelerators that are not [`Accelerator::auto_eligible`] are left out.
fn auto_order(p: Platform) -> Vec<Accelerator> {
    use Accelerator::*;
    let mut v = match p.os {
        Os::Linux => vec![Cuda, Rocm, Vulkan, WebGpu, OpenVinoNpu, OpenVinoGpu],
        Os::Windows => vec![Cuda, DirectMl, Vulkan, WebGpu, OpenVinoNpu, OpenVinoGpu],
        Os::MacOs => vec![Metal, WebGpu],
        Os::Other => vec![],
    };
    debug_assert!(v.iter().all(|a| a.auto_eligible()));
    v.push(Cpu);
    v
}

/// What `auto` means for one model. A library sets it per model: a small model
/// that is slower on a GPU than on the CPU says so here instead of
/// reimplementing selection. Named requests (`gpu`, `npu`, an accelerator) are
/// never changed by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum AutoPolicy {
    /// The best hardware first, the CPU last (the default).
    #[default]
    AcceleratorsFirst,
    /// The CPU first; the accelerators follow, so a failing CPU provider still
    /// falls back.
    CpuFirst,
    /// The CPU only: `auto` never touches an accelerator for this model.
    CpuOnly,
}

impl AutoPolicy {
    /// Words for the selection record.
    pub fn describe(self) -> &'static str {
        match self {
            AutoPolicy::AcceleratorsFirst => "accelerators first",
            AutoPolicy::CpuFirst => "cpu first",
            AutoPolicy::CpuOnly => "cpu only",
        }
    }
}

/// The accelerators to try for `request`, in order. Ends with the CPU unless
/// the request is strict (`Only`).
///
/// The plan is for every back end together; a back end skips what it cannot
/// drive (see [`crate::select`]).
pub fn plan(request: DeviceRequest, p: Platform) -> Vec<Accelerator> {
    plan_with(request, p, AutoPolicy::AcceleratorsFirst)
}

/// [`plan`] with the model's own meaning of `auto`.
pub fn plan_with(request: DeviceRequest, p: Platform, auto: AutoPolicy) -> Vec<Accelerator> {
    use Accelerator::*;
    match request {
        DeviceRequest::Auto => match auto {
            AutoPolicy::AcceleratorsFirst => auto_order(p),
            AutoPolicy::CpuFirst => {
                let mut v = vec![Cpu];
                v.extend(auto_order(p).into_iter().filter(|a| *a != Cpu));
                v
            }
            AutoPolicy::CpuOnly => vec![Cpu],
        },
        DeviceRequest::Gpu => {
            let mut v: Vec<_> = auto_order(p)
                .into_iter()
                .filter(|a| a.kind() == Kind::Gpu)
                .collect();
            v.push(Cpu);
            v
        }
        DeviceRequest::Npu => {
            let mut v = match p.os {
                Os::Linux => vec![OpenVinoNpu],
                Os::Windows => vec![OpenVinoNpu, DirectMlNpu, Qnn],
                Os::MacOs => vec![CoreMl],
                Os::Other => vec![],
            };
            v.push(Cpu);
            v
        }
        DeviceRequest::Only(a) => vec![a],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };
    const WINDOWS: Platform = Platform {
        os: Os::Windows,
        x86_64: true,
        aarch64: false,
    };
    const MAC: Platform = Platform {
        os: Os::MacOs,
        x86_64: false,
        aarch64: true,
    };

    #[test]
    fn labels_round_trip() {
        for a in Accelerator::ALL {
            let r: DeviceRequest = a.name().parse().unwrap();
            assert_eq!(r, DeviceRequest::Only(a));
            assert_eq!(r.label(), a.name());
        }
        for (s, r) in [
            ("", DeviceRequest::Auto),
            ("AUTO", DeviceRequest::Auto),
            (" gpu ", DeviceRequest::Gpu),
            ("NPU", DeviceRequest::Npu),
            ("openvino", DeviceRequest::Only(Accelerator::OpenVinoNpu)),
        ] {
            assert_eq!(s.parse::<DeviceRequest>().unwrap(), r, "{s:?}");
        }
        let e = "tpu".parse::<DeviceRequest>().unwrap_err();
        assert!(e.to_string().contains("webgpu"), "{e}");
    }

    #[test]
    fn only_a_named_accelerator_is_strict() {
        assert!(!DeviceRequest::Auto.strict());
        assert!(!DeviceRequest::Gpu.strict());
        assert!(!DeviceRequest::Npu.strict());
        assert!(DeviceRequest::Only(Accelerator::Cpu).strict());
    }

    #[test]
    fn every_non_strict_plan_ends_in_the_cpu() {
        for p in [LINUX, WINDOWS, MAC] {
            for r in [DeviceRequest::Auto, DeviceRequest::Gpu, DeviceRequest::Npu] {
                assert_eq!(plan(r, p).last(), Some(&Accelerator::Cpu), "{r} {p:?}");
            }
        }
    }

    #[test]
    fn plans_never_repeat_an_accelerator() {
        for p in [LINUX, WINDOWS, MAC] {
            for r in [DeviceRequest::Auto, DeviceRequest::Gpu, DeviceRequest::Npu] {
                let v = plan(r, p);
                for (i, a) in v.iter().enumerate() {
                    assert!(!v[..i].contains(a), "{a} twice in {v:?}");
                }
            }
        }
    }

    #[test]
    fn auto_prefers_cuda_then_other_gpus_then_the_npu() {
        use Accelerator::*;
        assert_eq!(
            plan(DeviceRequest::Auto, LINUX),
            [Cuda, Rocm, Vulkan, WebGpu, OpenVinoNpu, OpenVinoGpu, Cpu]
        );
        assert_eq!(
            plan(DeviceRequest::Auto, WINDOWS),
            [
                Cuda,
                DirectMl,
                Vulkan,
                WebGpu,
                OpenVinoNpu,
                OpenVinoGpu,
                Cpu
            ]
        );
        assert_eq!(plan(DeviceRequest::Auto, MAC), [Metal, WebGpu, Cpu]);
    }

    #[test]
    fn methods_that_need_a_shape_or_partition_are_named_only() {
        use Accelerator::*;
        for p in [LINUX, WINDOWS, MAC] {
            let auto = plan(DeviceRequest::Auto, p);
            for a in [TensorRt, MiGraphX, Qnn, CoreMl, OpenVinoCpu, DirectMlNpu] {
                assert!(!auto.contains(&a), "{a} must not be in auto on {p:?}");
                assert!(!a.auto_eligible());
            }
        }
    }

    #[test]
    fn class_requests_pick_their_class() {
        use Accelerator::*;
        for a in plan(DeviceRequest::Gpu, LINUX) {
            assert!(matches!(a.kind(), Kind::Gpu | Kind::Cpu), "{a}");
        }
        assert_eq!(plan(DeviceRequest::Npu, LINUX), [OpenVinoNpu, Cpu]);
        assert_eq!(plan(DeviceRequest::Npu, MAC), [CoreMl, Cpu]);
        assert_eq!(
            plan(DeviceRequest::Npu, WINDOWS),
            [OpenVinoNpu, DirectMlNpu, Qnn, Cpu]
        );
        assert_eq!(plan(DeviceRequest::Only(Cuda), LINUX), [Cuda]);
    }

    #[test]
    fn the_auto_policy_changes_only_auto() {
        use Accelerator::*;
        assert_eq!(
            plan_with(DeviceRequest::Auto, LINUX, AutoPolicy::CpuOnly),
            [Cpu]
        );
        assert_eq!(
            plan_with(DeviceRequest::Auto, LINUX, AutoPolicy::CpuFirst),
            [Cpu, Cuda, Rocm, Vulkan, WebGpu, OpenVinoNpu, OpenVinoGpu]
        );
        assert_eq!(
            plan_with(DeviceRequest::Auto, LINUX, AutoPolicy::AcceleratorsFirst),
            plan(DeviceRequest::Auto, LINUX)
        );
        for pol in [AutoPolicy::CpuFirst, AutoPolicy::CpuOnly] {
            for r in [
                DeviceRequest::Gpu,
                DeviceRequest::Npu,
                DeviceRequest::Only(Cuda),
            ] {
                assert_eq!(plan_with(r, LINUX, pol), plan(r, LINUX), "{r} {pol:?}");
            }
        }
    }

    #[test]
    fn apple_silicon_is_macos_on_arm() {
        assert!(MAC.apple_silicon());
        assert!(!LINUX.apple_silicon());
    }
}
