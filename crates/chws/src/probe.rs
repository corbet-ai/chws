// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! A cheap look at the machine. Nothing is opened, no driver is loaded and no
//! root is needed; on Linux the answers come from device nodes and sysfs,
//! elsewhere they are [`Presence::Unknown`] and the accelerator is simply tried.
//!
//! Two views: [`presence`] answers "does the machine have the hardware this
//! accelerator drives", and [`scan`] lists what is there (vendor, kind, memory
//! where the kernel says so) for the format rules and for reports.

use crate::device::{Accelerator, Os, Platform};
use std::fmt;
use std::path::Path;

/// Whether the machine has the hardware an accelerator drives, as far as a
/// cheap look can tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presence {
    Present,
    Absent,
    /// Cannot be told without opening it (Windows adapters, most NPUs).
    Unknown,
}

fn any_entry(dir: &Path, prefix: &str) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with(prefix))
        })
        .unwrap_or(false)
}

/// Whether a render node of an Intel GPU exists (PCI vendor 0x8086).
fn intel_gpu(root: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(root.join("sys/class/drm")) else {
        return false;
    };
    rd.flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("renderD"))
        .any(|e| {
            std::fs::read_to_string(e.path().join("device/vendor"))
                .map(|v| v.trim().eq_ignore_ascii_case("0x8086"))
                .unwrap_or(false)
        })
}

/// [`presence`] against the file system under `root` (`/` in production).
pub fn presence_in(root: &Path, a: Accelerator, p: Platform) -> Presence {
    use Accelerator::*;
    use Presence::*;
    let yes = |b: bool| if b { Present } else { Absent };
    // A render node of any vendor, or the NVIDIA driver (which has no render
    // node on some setups). No node: only a software rasteriser could answer,
    // and that is never the right choice.
    let any_gpu_linux =
        || any_entry(&root.join("dev/dri"), "renderD") || root.join("dev/nvidiactl").exists();
    match (a, p.os) {
        (Cpu | OpenVinoCpu, _) => Present,

        (Cuda | TensorRt, Os::Linux) => yes(root.join("dev/nvidiactl").exists()),
        (Cuda | TensorRt, Os::Windows) => Unknown,
        (Cuda | TensorRt, _) => Absent,

        (WebGpu, Os::Linux) => yes(any_gpu_linux()),
        (WebGpu, Os::MacOs) => {
            if p.aarch64 {
                Present
            } else {
                Unknown
            }
        }
        (WebGpu, _) => Unknown,

        (Vulkan, Os::Linux) => yes(any_gpu_linux()),
        (Vulkan, Os::Windows) => Unknown,
        (Vulkan, _) => Absent,

        // The ROCm kernel driver creates /dev/kfd.
        (Rocm, Os::Linux) => yes(root.join("dev/kfd").exists()),
        (Rocm, Os::Windows) => Unknown,
        (Rocm, _) => Absent,

        (Metal, Os::MacOs) => {
            if p.aarch64 {
                Present
            } else {
                Unknown
            }
        }
        (Metal, _) => Absent,

        (OpenVinoGpu, Os::Linux) => yes(intel_gpu(root)),
        (OpenVinoGpu, Os::Windows) => Unknown,
        (OpenVinoGpu, _) => Absent,

        // The kernel's intel_vpu driver creates /dev/accel/accel0.
        (OpenVinoNpu, Os::Linux) => yes(any_entry(&root.join("dev/accel"), "accel")),
        (OpenVinoNpu, Os::Windows) => Unknown,
        (OpenVinoNpu, _) => Absent,

        (MiGraphX, Os::Linux) => yes(root.join("dev/kfd").exists()),
        (MiGraphX, _) => Absent,

        (DirectMl | DirectMlNpu, Os::Windows) => Unknown,
        (DirectMl | DirectMlNpu, _) => Absent,

        (CoreMl, Os::MacOs) => Present,
        (CoreMl, _) => Absent,

        (Qnn, Os::Windows | Os::Linux) if p.aarch64 => Unknown,
        (Qnn, _) => Absent,
    }
}

/// Whether the machine this process runs on has the hardware for `a`.
pub fn presence(a: Accelerator, p: Platform) -> Presence {
    presence_in(Path::new("/"), a, p)
}

/// Who made a device, from its PCI vendor id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Qualcomm,
    Other(u32),
}

impl Vendor {
    pub fn from_pci(id: u32) -> Vendor {
        match id {
            0x10de => Vendor::Nvidia,
            0x1002 | 0x1022 => Vendor::Amd,
            0x8086 => Vendor::Intel,
            0x106b => Vendor::Apple,
            0x17cb => Vendor::Qualcomm,
            other => Vendor::Other(other),
        }
    }
}

impl fmt::Display for Vendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Vendor::Nvidia => f.write_str("NVIDIA"),
            Vendor::Amd => f.write_str("AMD"),
            Vendor::Intel => f.write_str("Intel"),
            Vendor::Apple => f.write_str("Apple"),
            Vendor::Qualcomm => f.write_str("Qualcomm"),
            Vendor::Other(id) => write!(f, "pci:{id:04x}"),
        }
    }
}

/// A GPU the machine has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub vendor: Vendor,
    /// PCI device id, when the kernel shows one.
    pub device_id: Option<u32>,
    /// The kernel driver bound to it (`amdgpu`, `nvidia`, `i915`, `xe`).
    pub driver: Option<String>,
    /// Dedicated video memory in bytes, when the kernel says so without root
    /// (amdgpu does; the NVIDIA driver does not). `None` means unknown, never
    /// zero.
    pub vram_bytes: Option<u64>,
    /// Shares the memory with the CPU (Apple silicon).
    pub unified_memory: bool,
}

/// An NPU the machine has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Npu {
    pub vendor: Vendor,
    pub node: String,
}

/// The CPU and the memory it can use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cpu {
    pub threads: usize,
    /// Installed memory in bytes, when known.
    pub ram_bytes: Option<u64>,
}

/// What a machine has, as far as it can be seen without root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hardware {
    pub cpu: Cpu,
    pub gpus: Vec<Gpu>,
    pub npus: Vec<Npu>,
}

impl Hardware {
    /// The largest amount of memory a model could be put into on a GPU:
    /// dedicated video memory of the biggest GPU, or the main memory when the
    /// GPU shares it. `None` when it cannot be known.
    pub fn gpu_memory_budget(&self) -> Option<u64> {
        let dedicated = self.gpus.iter().filter_map(|g| g.vram_bytes).max();
        if dedicated.is_some() {
            return dedicated;
        }
        if self.gpus.iter().any(|g| g.unified_memory) {
            return self.cpu.ram_bytes;
        }
        None
    }

    /// One line per device, for logs and `--why` output.
    pub fn summary(&self) -> String {
        let mut s = format!("cpu: {} threads", self.cpu.threads);
        if let Some(r) = self.cpu.ram_bytes {
            s.push_str(&format!(", {:.1} GiB RAM", r as f64 / (1u64 << 30) as f64));
        }
        for g in &self.gpus {
            s.push_str(&format!("\ngpu: {}", g.vendor));
            if let Some(d) = &g.driver {
                s.push_str(&format!(" ({d})"));
            }
            match (g.vram_bytes, g.unified_memory) {
                (Some(v), _) => s.push_str(&format!(
                    ", {:.1} GiB video memory",
                    v as f64 / (1u64 << 30) as f64
                )),
                (None, true) => s.push_str(", unified memory"),
                (None, false) => s.push_str(", video memory unknown"),
            }
        }
        for n in &self.npus {
            s.push_str(&format!("\nnpu: {} ({})", n.vendor, n.node));
        }
        s
    }
}

fn read_trim(p: &Path) -> Option<String> {
    std::fs::read_to_string(p)
        .ok()
        .map(|s| s.trim().to_string())
}

fn parse_hex(s: &str) -> Option<u32> {
    u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
}

fn mem_total(root: &Path) -> Option<u64> {
    let t = std::fs::read_to_string(root.join("proc/meminfo")).ok()?;
    let line = t.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// [`scan`] against the file system under `root` (`/` in production).
pub fn scan_in(root: &Path, p: Platform) -> Hardware {
    let ram_bytes = mem_total(root);
    let cpu = Cpu {
        threads: threads(),
        ram_bytes,
    };
    let mut gpus = Vec::new();
    let mut npus = Vec::new();
    if p.apple_silicon() {
        gpus.push(Gpu {
            vendor: Vendor::Apple,
            device_id: None,
            driver: None,
            vram_bytes: None,
            unified_memory: true,
        });
    }
    if p.os == Os::Linux {
        // card0, card1, ...; connectors are named card0-DP-1 and skipped.
        if let Ok(rd) = std::fs::read_dir(root.join("sys/class/drm")) {
            let mut names: Vec<_> = rd
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| {
                    n.strip_prefix("card")
                        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
                })
                .collect();
            names.sort();
            for n in names {
                let dev = root.join("sys/class/drm").join(&n).join("device");
                let Some(vendor) = read_trim(&dev.join("vendor")).and_then(|v| parse_hex(&v))
                else {
                    continue;
                };
                gpus.push(Gpu {
                    vendor: Vendor::from_pci(vendor),
                    device_id: read_trim(&dev.join("device")).and_then(|v| parse_hex(&v)),
                    driver: std::fs::read_link(dev.join("driver"))
                        .ok()
                        .and_then(|l| l.file_name().map(|f| f.to_string_lossy().into_owned())),
                    vram_bytes: read_trim(&dev.join("mem_info_vram_total"))
                        .and_then(|v| v.parse().ok()),
                    unified_memory: false,
                });
            }
        }
        // The NVIDIA driver without kernel mode setting has no DRM card.
        if !gpus.iter().any(|g| g.vendor == Vendor::Nvidia) && root.join("dev/nvidiactl").exists() {
            gpus.push(Gpu {
                vendor: Vendor::Nvidia,
                device_id: None,
                driver: Some("nvidia".into()),
                vram_bytes: None,
                unified_memory: false,
            });
        }
        if let Ok(rd) = std::fs::read_dir(root.join("dev/accel")) {
            let mut names: Vec<_> = rd
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("accel"))
                .collect();
            names.sort();
            for n in names {
                let vendor =
                    read_trim(&root.join("sys/class/accel").join(&n).join("device/vendor"))
                        .and_then(|v| parse_hex(&v))
                        .map_or(Vendor::Other(0), Vendor::from_pci);
                npus.push(Npu {
                    vendor,
                    node: format!("/dev/accel/{n}"),
                });
            }
        }
    }
    Hardware { cpu, gpus, npus }
}

/// What the machine this process runs on has.
pub fn scan(p: Platform) -> Hardware {
    scan_in(Path::new("/"), p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };

    fn root(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("chws-probe-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn an_empty_machine_has_only_a_cpu() {
        let r = root("empty");
        for a in Accelerator::ALL {
            let want = if matches!(a, Accelerator::Cpu | Accelerator::OpenVinoCpu) {
                Presence::Present
            } else {
                Presence::Absent
            };
            assert_eq!(presence_in(&r, a, LINUX), want, "{a}");
        }
        let h = scan_in(&r, LINUX);
        assert!(h.gpus.is_empty() && h.npus.is_empty());
        assert!(h.cpu.threads >= 1);
        assert_eq!(h.cpu.ram_bytes, None);
        assert_eq!(h.gpu_memory_budget(), None);
    }

    #[test]
    fn device_nodes_are_found() {
        let r = root("nodes");
        fs::create_dir_all(r.join("dev/dri")).unwrap();
        fs::write(r.join("dev/dri/renderD128"), "").unwrap();
        fs::create_dir_all(r.join("dev/accel")).unwrap();
        fs::write(r.join("dev/accel/accel0"), "").unwrap();
        fs::write(r.join("dev/nvidiactl"), "").unwrap();
        fs::write(r.join("dev/kfd"), "").unwrap();
        for a in [
            Accelerator::WebGpu,
            Accelerator::Vulkan,
            Accelerator::OpenVinoNpu,
            Accelerator::Cuda,
            Accelerator::MiGraphX,
            Accelerator::Rocm,
        ] {
            assert_eq!(presence_in(&r, a, LINUX), Presence::Present, "{a}");
        }
        // No Intel GPU registered in sysfs.
        assert_eq!(
            presence_in(&r, Accelerator::OpenVinoGpu, LINUX),
            Presence::Absent
        );
        assert_eq!(presence_in(&r, Accelerator::Metal, LINUX), Presence::Absent);
    }

    #[test]
    fn an_intel_render_node_is_recognised_by_vendor() {
        let r = root("intel");
        let dev = r.join("sys/class/drm/renderD128/device");
        fs::create_dir_all(&dev).unwrap();
        fs::write(dev.join("vendor"), "0x8086\n").unwrap();
        assert_eq!(
            presence_in(&r, Accelerator::OpenVinoGpu, LINUX),
            Presence::Present
        );
        fs::write(dev.join("vendor"), "0x1002\n").unwrap();
        assert_eq!(
            presence_in(&r, Accelerator::OpenVinoGpu, LINUX),
            Presence::Absent
        );
    }

    #[test]
    fn windows_adapters_are_unknown_not_absent() {
        let w = Platform {
            os: Os::Windows,
            x86_64: true,
            aarch64: false,
        };
        let r = root("win");
        for a in [
            Accelerator::WebGpu,
            Accelerator::Vulkan,
            Accelerator::DirectMl,
            Accelerator::DirectMlNpu,
            Accelerator::OpenVinoNpu,
            Accelerator::Cuda,
        ] {
            assert_eq!(presence_in(&r, a, w), Presence::Unknown, "{a}");
        }
    }

    #[test]
    fn apple_silicon_has_metal_and_unified_memory() {
        let mac = Platform {
            os: Os::MacOs,
            x86_64: false,
            aarch64: true,
        };
        let r = root("mac");
        assert_eq!(presence_in(&r, Accelerator::Metal, mac), Presence::Present);
        assert_eq!(presence_in(&r, Accelerator::Cuda, mac), Presence::Absent);
        let h = scan_in(&r, mac);
        assert_eq!(h.gpus.len(), 1);
        assert!(h.gpus[0].unified_memory);
        assert_eq!(h.gpu_memory_budget(), h.cpu.ram_bytes);
    }

    #[test]
    fn scan_reads_vendor_memory_and_driver() {
        let r = root("scan");
        fs::create_dir_all(r.join("proc")).unwrap();
        fs::write(
            r.join("proc/meminfo"),
            "MemTotal:       16384000 kB\nMemFree: 1 kB\n",
        )
        .unwrap();
        let dev = r.join("sys/class/drm/card1/device");
        fs::create_dir_all(&dev).unwrap();
        fs::write(dev.join("vendor"), "0x1002\n").unwrap();
        fs::write(dev.join("device"), "0x73bf\n").unwrap();
        fs::write(dev.join("mem_info_vram_total"), "17163091968\n").unwrap();
        // A connector entry must not count as a second GPU.
        fs::create_dir_all(r.join("sys/class/drm/card1-DP-1")).unwrap();
        #[cfg(unix)]
        {
            fs::create_dir_all(r.join("sys/bus/pci/drivers/amdgpu")).unwrap();
            std::os::unix::fs::symlink(r.join("sys/bus/pci/drivers/amdgpu"), dev.join("driver"))
                .unwrap();
        }
        fs::create_dir_all(r.join("dev/accel")).unwrap();
        fs::write(r.join("dev/accel/accel0"), "").unwrap();
        let npu = r.join("sys/class/accel/accel0/device");
        fs::create_dir_all(&npu).unwrap();
        fs::write(npu.join("vendor"), "0x8086\n").unwrap();

        let h = scan_in(&r, LINUX);
        assert_eq!(h.cpu.ram_bytes, Some(16384000 * 1024));
        assert_eq!(h.gpus.len(), 1);
        let g = &h.gpus[0];
        assert_eq!(g.vendor, Vendor::Amd);
        assert_eq!(g.device_id, Some(0x73bf));
        assert_eq!(g.vram_bytes, Some(17163091968));
        #[cfg(unix)]
        assert_eq!(g.driver.as_deref(), Some("amdgpu"));
        assert_eq!(h.gpu_memory_budget(), Some(17163091968));
        assert_eq!(h.npus.len(), 1);
        assert_eq!(h.npus[0].vendor, Vendor::Intel);
        let s = h.summary();
        assert!(s.contains("gpu: AMD") && s.contains("npu: Intel"), "{s}");
    }

    #[test]
    fn nvidia_without_a_drm_card_is_still_a_gpu() {
        let r = root("nvidia");
        fs::create_dir_all(r.join("dev")).unwrap();
        fs::write(r.join("dev/nvidiactl"), "").unwrap();
        let h = scan_in(&r, LINUX);
        assert_eq!(h.gpus.len(), 1);
        assert_eq!(h.gpus[0].vendor, Vendor::Nvidia);
        assert_eq!(h.gpus[0].vram_bytes, None, "unknown is not zero");
    }
}
