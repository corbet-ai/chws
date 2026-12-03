// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! `run` against `run_owned` on an identity model with a large input: what
//! moving the buffer instead of cloning it saves.

#[path = "../tests/support/mod.rs"]
mod support;

use chws::{Accelerator, Backend, OpenOptions, Tensor, named_refs};
use std::time::Instant;

fn main() {
    let p = support::write_identity("owned");
    let s = cnnx::Cnnx::new()
        .open(&p, Accelerator::Cpu, &OpenOptions::default())
        .unwrap();
    for n in [1usize << 10, 1 << 16, 1 << 20, 1 << 24] {
        let t = Tensor::f32(vec![n], vec![0.5; n]).unwrap();
        let reps = if n >= 1 << 20 { 20 } else { 2000 };
        let inputs = vec![("x".to_string(), t.clone())];
        // warm up
        s.run(&named_refs(&inputs), &["y"]).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            s.run(&named_refs(&inputs), &["y"]).unwrap();
        }
        let borrowed = t0.elapsed().as_secs_f64() / reps as f64;
        // The owned path needs a fresh tensor per call; the clone to make it is
        // outside the timing, as it is what the caller no longer needs.
        let mut fresh: Vec<_> = (0..reps)
            .map(|_| vec![("x".to_string(), t.clone())])
            .collect();
        let t0 = Instant::now();
        for f in fresh.drain(..) {
            s.run_owned(f, &["y"]).unwrap();
        }
        let owned = t0.elapsed().as_secs_f64() / reps as f64;
        println!(
            "{:>9} floats ({:>6.1} MiB): run {:>9.3} ms, run_owned {:>9.3} ms, saved {:>5.1} %",
            n,
            n as f64 * 4.0 / 1048576.0,
            borrowed * 1e3,
            owned * 1e3,
            (1.0 - owned / borrowed) * 100.0
        );
    }
}
