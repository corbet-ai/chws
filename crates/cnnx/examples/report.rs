// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! What this machine and this build of cnnx do with the tiny test model:
//! the hardware, the selection with its reasons, and the conformance suite on
//! every device. Run it with the accelerator features you built, for example
//! `cargo run -p cnnx --example report --features webgpu`.

#[path = "../tests/support/mod.rs"]
mod support;

use chws::conformance::{Tolerance, run_suite, verifier};
use chws::{Accelerator, Backend, DeviceRequest, OpenOptions, Platform, named_refs, select};
use std::time::Instant;

fn main() {
    let platform = Platform::current();
    let hw = chws::probe::scan(platform);
    println!("{}\n", hw.summary());

    let model = support::write_model("report");
    let cases = support::cases();
    let backend = cnnx::Cnnx::new();
    let opts = OpenOptions::default();
    let tol = Tolerance::SAME_WEIGHTS;

    println!("accelerators of cnnx on this machine:");
    for a in backend.accelerators() {
        println!(
            "  {:<13} build: {:<4} hardware: {:?}",
            a.name(),
            if backend.available(*a).is_ok() {
                "yes"
            } else {
                "no"
            },
            backend.presence(*a, platform)
        );
    }

    let v = verifier(&cases, tol);
    println!();
    for req in ["auto", "gpu", "cpu"] {
        let req: DeviceRequest = req.parse().unwrap();
        let t = Instant::now();
        match select(req, platform, &backend, &model, &opts, &v) {
            Ok((_, sel)) => println!(
                "{}\n  ({:.0} ms)\n",
                sel.why(),
                t.elapsed().as_secs_f64() * 1e3
            ),
            Err(sel) => println!("{}\n", sel.why()),
        }
    }

    // Timing: 200 runs of a 3-row batch per device that opens.
    println!("time per run (tiny model, 200 runs, includes tensor copies):");
    for a in [
        Accelerator::Cpu,
        Accelerator::WebGpu,
        Accelerator::Cuda,
        Accelerator::OpenVinoGpu,
        Accelerator::MiGraphX,
    ] {
        if backend.available(a).is_err() {
            continue;
        }
        match backend.open(&model, a, &opts) {
            Ok(s) => {
                let ins = support::input(&[vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]], 1.0);
                let _ = s.run(&named_refs(&ins), &["embedding"]);
                let t = Instant::now();
                for _ in 0..200 {
                    s.run(&named_refs(&ins), &["embedding"]).unwrap();
                }
                println!(
                    "  {:<10} {:.3} ms",
                    a.name(),
                    t.elapsed().as_secs_f64() * 1e3 / 200.0
                );
            }
            Err(e) => println!("  {:<10} did not open: {e}", a.name()),
        }
    }

    println!("\nconformance suite:");
    let r = run_suite(&backend, platform, &model, &opts, &cases, tol);
    print!("{r}");
    if !r.passed() {
        std::process::exit(1);
    }
}
