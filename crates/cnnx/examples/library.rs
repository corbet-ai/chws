// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! How a library on top of chws (an embedder, a recogniser, a synthesiser)
//! uses it: this is the body quoted in docs/DESIGN.md. The model is the tiny
//! test embedder, written to `out/` first so the example needs no download.

#[path = "../tests/support/mod.rs"]
mod support;

use chws::conformance::{Tolerance, verifier};
use chws::{
    Backend, DEFAULT_RULES, DeviceRequest, Format, Machine, Offer, OpenOptions, Platform, Precision,
};
use chws::{choose, named_refs, open_best};

fn main() -> Result<(), String> {
    let model = support::write_model("library");
    let platform = Platform::current();
    let backends: [&dyn Backend; 3] = [&cnnx::Cnnx::new(), &cggf::Cggf::new(), &cmlx::Cmlx::new()];
    let machine = Machine::detect(platform, chws::probe::scan(platform), &backends);
    let offers = [
        Offer {
            id: "tiny-embedder/onnx".into(),
            format: Format::Onnx,
            precision: Precision::Fp32,
            size_bytes: Some(1024),
        },
        Offer {
            id: "tiny-embedder/gguf".into(),
            format: Format::Gguf,
            precision: Precision::Q8,
            size_bytes: Some(1024),
        },
        Offer {
            id: "tiny-embedder/mlx".into(),
            format: Format::Mlx,
            precision: Precision::Q4,
            size_bytes: Some(1024),
        },
    ];
    let ranking = choose(&offers, &machine, DEFAULT_RULES).map_err(|e| e.to_string())?;
    println!("{}\n", ranking.why());

    let cases = support::cases();
    let canary = verifier(&cases, Tolerance::SAME_WEIGHTS);
    let opened = open_best(
        &ranking,
        &backends,
        platform,
        DeviceRequest::Auto,
        &OpenOptions::default(),
        &|_choice| Ok(model.clone()), // a real library: store.locate(&PACK)? + file name
        &canary,
    )?;
    println!("{}\n", opened.selection.why());

    let out = opened.session.run(
        &named_refs(&support::input(&[vec![1, 2, 3]], 1.0)),
        &["embedding"],
    )?;
    println!("embedding: {:?}", out[0].1.as_f32().unwrap());
    Ok(())
}
