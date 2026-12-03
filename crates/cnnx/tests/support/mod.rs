// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! A tiny ONNX model written byte by byte, so the tests need no download and
//! no Python. The graph is an embedder in miniature:
//!
//! ```text
//! embedding = ReduceMean(Gather(table, input_ids), axis 1) * scale
//! ids_echo  = Identity(input_ids)
//! ```
//!
//! `input_ids` is i64 `[batch, length]`, `scale` is f32 `[1]`, `table` is an
//! f32 `[16, 4]` initializer with `table[v][d] = (4v + d) / 4`.

#![allow(dead_code)]

use chws::Tensor;
use chws::conformance::Case;
use std::path::{Path, PathBuf};

pub const VOCAB: usize = 16;
pub const WIDTH: usize = 4;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn field_varint(n: u32, v: u64, out: &mut Vec<u8>) {
    varint(u64::from(n) << 3, out);
    varint(v, out);
}

fn field_bytes(n: u32, b: &[u8], out: &mut Vec<u8>) {
    varint((u64::from(n) << 3) | 2, out);
    varint(b.len() as u64, out);
    out.extend_from_slice(b);
}

fn field_str(n: u32, s: &str, out: &mut Vec<u8>) {
    field_bytes(n, s.as_bytes(), out);
}

fn node(op: &str, name: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        field_str(1, i, &mut n);
    }
    for o in outputs {
        field_str(2, o, &mut n);
    }
    field_str(3, name, &mut n);
    field_str(4, op, &mut n);
    for a in attrs {
        field_bytes(5, a, &mut n);
    }
    n
}

fn attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut a = Vec::new();
    field_str(1, name, &mut a);
    field_varint(3, v as u64, &mut a);
    field_varint(20, 2, &mut a); // INT
    a
}

fn attr_ints(name: &str, vs: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    field_str(1, name, &mut a);
    for v in vs {
        field_varint(8, *v as u64, &mut a);
    }
    field_varint(20, 7, &mut a); // INTS
    a
}

/// `dims`: `Some(n)` fixed, `None` dynamic (named `d<i>`).
fn value_info(name: &str, elem_type: u64, dims: &[Option<i64>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for (i, d) in dims.iter().enumerate() {
        let mut dim = Vec::new();
        match d {
            Some(n) => field_varint(1, *n as u64, &mut dim),
            None => field_str(2, &format!("d{i}"), &mut dim),
        }
        field_bytes(1, &dim, &mut shape);
    }
    let mut tensor = Vec::new();
    field_varint(1, elem_type, &mut tensor);
    field_bytes(2, &shape, &mut tensor);
    let mut ty = Vec::new();
    field_bytes(1, &tensor, &mut ty);
    let mut vi = Vec::new();
    field_str(1, name, &mut vi);
    field_bytes(2, &ty, &mut vi);
    vi
}

pub fn table() -> Vec<f32> {
    (0..VOCAB * WIDTH).map(|i| i as f32 / 4.0).collect()
}

/// The serialised ONNX model.
pub fn model_bytes() -> Vec<u8> {
    const FLOAT: u64 = 1;
    const INT64: u64 = 7;
    let mut init = Vec::new();
    field_varint(1, VOCAB as u64, &mut init);
    field_varint(1, WIDTH as u64, &mut init);
    field_varint(2, FLOAT, &mut init);
    field_str(8, "table", &mut init);
    let raw: Vec<u8> = table().iter().flat_map(|v| v.to_le_bytes()).collect();
    field_bytes(9, &raw, &mut init);

    let mut g = Vec::new();
    field_bytes(
        1,
        &node(
            "Gather",
            "gather",
            &["table", "input_ids"],
            &["rows"],
            &[attr_int("axis", 0)],
        ),
        &mut g,
    );
    field_bytes(
        1,
        &node(
            "ReduceMean",
            "mean",
            &["rows"],
            &["mean"],
            &[attr_ints("axes", &[1]), attr_int("keepdims", 0)],
        ),
        &mut g,
    );
    field_bytes(
        1,
        &node("Mul", "scale", &["mean", "scale"], &["embedding"], &[]),
        &mut g,
    );
    field_bytes(
        1,
        &node("Identity", "echo", &["input_ids"], &["ids_echo"], &[]),
        &mut g,
    );
    field_str(2, "tiny-embedder", &mut g);
    field_bytes(5, &init, &mut g);
    field_bytes(11, &value_info("input_ids", INT64, &[None, None]), &mut g);
    field_bytes(11, &value_info("scale", FLOAT, &[Some(1)]), &mut g);
    field_bytes(
        12,
        &value_info("embedding", FLOAT, &[None, Some(WIDTH as i64)]),
        &mut g,
    );
    field_bytes(12, &value_info("ids_echo", INT64, &[None, None]), &mut g);

    let mut opset = Vec::new();
    field_str(1, "", &mut opset);
    field_varint(2, 13, &mut opset);
    let mut m = Vec::new();
    field_varint(1, 8, &mut m); // ir_version
    field_str(2, "chws-tests", &mut m);
    field_bytes(7, &g, &mut m);
    field_bytes(8, &opset, &mut m);
    m
}

/// Write the model under the test scratch directory (inside `target/`).
pub fn write_model(tag: &str) -> PathBuf {
    // Integration tests have a scratch directory inside `target/`; examples
    // use the git-ignored `out/` of the workspace.
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out"));
    let dir = base.join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("tiny-embedder.onnx");
    std::fs::write(&p, model_bytes()).unwrap();
    p
}

/// What the model must compute, done by hand.
pub fn reference(ids: &[Vec<i64>], scale: f32) -> Vec<f32> {
    let t = table();
    ids.iter()
        .flat_map(|row| {
            (0..WIDTH)
                .map(|d| {
                    let s: f32 = row.iter().map(|&v| t[v as usize * WIDTH + d]).sum();
                    s / row.len() as f32 * scale
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

pub fn input(ids: &[Vec<i64>], scale: f32) -> Vec<(String, Tensor)> {
    let l = ids[0].len();
    vec![
        (
            "input_ids".into(),
            Tensor::i64(vec![ids.len(), l], ids.iter().flatten().copied().collect()).unwrap(),
        ),
        ("scale".into(), Tensor::f32(vec![1], vec![scale]).unwrap()),
    ]
}

/// Conformance cases with their expected outputs.
pub fn cases() -> Vec<Case> {
    let a = vec![vec![1, 2, 3], vec![4, 5, 6]];
    let b = vec![vec![15, 0, 7, 7, 9]];
    [(a, 1.0), (b, 0.5)]
        .into_iter()
        .enumerate()
        .map(|(i, (ids, scale))| {
            let echo = Tensor::i64(
                vec![ids.len(), ids[0].len()],
                ids.iter().flatten().copied().collect(),
            )
            .unwrap();
            let emb = Tensor::f32(vec![ids.len(), WIDTH], reference(&ids, scale)).unwrap();
            Case {
                name: format!("case{i}"),
                inputs: input(&ids, scale),
                outputs: vec![],
                expected: vec![("embedding".into(), emb), ("ids_echo".into(), echo)],
            }
        })
        .collect()
}

/// `y = Identity(x)` with `x` f32 `[n]`: the cheapest model there is, so that
/// the cost of moving a large tensor in and out is what is measured.
pub fn identity_model_bytes() -> Vec<u8> {
    let mut g = Vec::new();
    field_bytes(1, &node("Identity", "id", &["x"], &["y"], &[]), &mut g);
    field_str(2, "identity", &mut g);
    field_bytes(11, &value_info("x", 1, &[None]), &mut g);
    field_bytes(12, &value_info("y", 1, &[None]), &mut g);
    let mut opset = Vec::new();
    field_str(1, "", &mut opset);
    field_varint(2, 13, &mut opset);
    let mut m = Vec::new();
    field_varint(1, 8, &mut m);
    field_str(2, "chws-tests", &mut m);
    field_bytes(7, &g, &mut m);
    field_bytes(8, &opset, &mut m);
    m
}

pub fn write_identity(tag: &str) -> PathBuf {
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out"));
    let dir = base.join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("identity.onnx");
    std::fs::write(&p, identity_model_bytes()).unwrap();
    p
}
