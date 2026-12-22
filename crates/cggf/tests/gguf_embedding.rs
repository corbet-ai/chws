// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The GGUF back end against a public embedding model, all-MiniLM-L6-v2
//! (Apache-2.0) in the `second-state` GGUF conversion, at a pinned revision.
//! The files are fetched once into the git-ignored `models/` of the workspace
//! through chws's own store, with checksums, and used offline afterwards.

#![cfg(feature = "llama")]

use cggf::{Cggf, GgufSession};
use chws::conformance::{Case, Tolerance, agree_across_devices, run_suite};
use chws::{Accelerator, Backend, FileSpec, OpenOptions, Pack, Platform, Precision, Store, Tensor};
use std::path::PathBuf;

const BASE: &str = "https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/544f204f2eaa2d71361ffc74d6df7170285b286a";

static Q8_FILES: [FileSpec; 1] = [FileSpec {
    name: "all-MiniLM-L6-v2-Q8_0.gguf",
    url_path: "all-MiniLM-L6-v2-Q8_0.gguf",
    sha256: "263215c3cadd6e16740741a7624ab4cbb6c8e777688bd5331ecfbf5681c2f8ed",
    size: 25_008_064,
}];
static F16_FILES: [FileSpec; 1] = [FileSpec {
    name: "all-MiniLM-L6-v2-ggml-model-f16.gguf",
    url_path: "all-MiniLM-L6-v2-ggml-model-f16.gguf",
    sha256: "797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662",
    size: 45_949_216,
}];
static Q8: Pack = Pack {
    id: "minilm-l6-v2/gguf-q8",
    base_url: BASE,
    files: &Q8_FILES,
    licence: "Apache-2.0",
};
static F16: Pack = Pack {
    id: "minilm-l6-v2/gguf-f16",
    base_url: BASE,
    files: &F16_FILES,
    licence: "Apache-2.0",
};

fn model(pack: &Pack) -> PathBuf {
    // `CHWS_MODELS` lets CI keep the files in a persistent cache.
    let dir = std::env::var_os("CHWS_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let store = Store::at(dir);
    if !store.is_cached(pack) {
        // The one explicit fetch of the test run; cached from then on.
        store.fetch(pack).unwrap_or_else(|e| panic!("{e}"));
    }
    store.verify(pack).unwrap();
    store.path(pack, pack.files[0].name)
}

fn open(pack: &Pack, a: Accelerator) -> GgufSession {
    Cggf::new()
        .open_gguf(&model(pack), a, &OpenOptions::default())
        .unwrap()
}

fn embed(s: &GgufSession, texts: &[&str]) -> Vec<Vec<f32>> {
    // One text per call: the same path a library takes for a single query.
    texts
        .iter()
        .map(|t| {
            let ids = s.tokenize(t);
            let ids = Tensor::i64(vec![1, ids.len()], ids).unwrap();
            let out = chws::Session::run(s, &[("input_ids", &ids)], &["embedding"]).unwrap();
            out[0].1.as_f32().unwrap().to_vec()
        })
        .collect()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    d / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt())
}

const TEXTS: [&str; 4] = [
    "The cat sat on the warm windowsill.",
    "A kitten is resting on the sunny window ledge.",
    "Quarterly revenue grew by twelve percent in Europe.",
    "A bakery in Turin sells fresh focaccia every morning.",
];

#[test]
fn the_file_declarations_are_sound() {
    Q8.check_declaration().unwrap();
    F16.check_declaration().unwrap();
}

#[test]
fn embeddings_of_similar_sentences_are_closer() {
    let s = open(&Q8, Accelerator::Cpu);
    assert_eq!(s.n_embd(), 384);
    let v = embed(&s, &TEXTS);
    assert!(
        v.iter()
            .all(|e| e.len() == 384 && e.iter().all(|x| x.is_finite()))
    );
    let near = cos(&v[0], &v[1]);
    let far = cos(&v[0], &v[2]);
    let far2 = cos(&v[0], &v[3]);
    println!("cat/kitten {near:.4}, cat/revenue {far:.4}, cat/bakery {far2:.4}");
    assert!(near > far + 0.2 && near > far2 + 0.2, "{near} {far} {far2}");
}

#[test]
fn a_batch_equals_its_rows_one_by_one_and_the_mask_drops_padding() {
    let s = open(&Q8, Accelerator::Cpu);
    let single = embed(&s, &TEXTS[..2]);
    // Both rows in one call, the shorter padded with ids that the mask removes.
    let (a, b) = (s.tokenize(TEXTS[0]), s.tokenize(TEXTS[1]));
    let l = a.len().max(b.len());
    let pad = |v: &Vec<i64>| {
        v.iter()
            .copied()
            .chain(std::iter::repeat_n(7, l - v.len()))
            .collect::<Vec<_>>()
    };
    let mask = |v: &Vec<i64>| (0..l).map(|i| i64::from(i < v.len())).collect::<Vec<_>>();
    let ids = Tensor::i64(vec![2, l], [pad(&a), pad(&b)].concat()).unwrap();
    let m = Tensor::i64(vec![2, l], [mask(&a), mask(&b)].concat()).unwrap();
    let out = chws::Session::run(&s, &[("input_ids", &ids), ("attention_mask", &m)], &[]).unwrap();
    let w = s.n_embd();
    let flat = out[0].1.as_f32().unwrap();
    for (i, want) in single.iter().enumerate() {
        let c = cos(&flat[i * w..(i + 1) * w], want);
        assert!(c > 0.9999, "row {i}: cosine {c}");
    }
}

/// A causal embedding model keeps a memory between decodes, which BERT models
/// do not. None small enough to fetch in every run is pinned here, so the file
/// is named by the caller.
#[test]
#[ignore = "needs a causal embedding GGUF; set CHWS_CAUSAL_GGUF"]
fn a_causal_model_takes_rows_of_different_lengths_in_one_call() {
    let file = std::env::var_os("CHWS_CAUSAL_GGUF").expect("CHWS_CAUSAL_GGUF");
    let s = Cggf::new()
        .open_gguf(file.as_ref(), Accelerator::Cpu, &OpenOptions::default())
        .unwrap();
    let single = embed(&s, &TEXTS[..3]);
    let rows: Vec<Vec<i64>> = TEXTS[..3].iter().map(|t| s.tokenize(t)).collect();
    let l = rows.iter().map(Vec::len).max().unwrap();
    assert!(
        rows.iter().any(|r| r.len() < l),
        "the rows need two lengths"
    );
    let ids = rows
        .iter()
        .flat_map(|r| (0..l).map(move |i| *r.get(i).unwrap_or(&0)))
        .collect();
    let mask = rows
        .iter()
        .flat_map(|r| (0..l).map(move |i| i64::from(i < r.len())))
        .collect();
    let ids = Tensor::i64(vec![3, l], ids).unwrap();
    let mask = Tensor::i64(vec![3, l], mask).unwrap();
    let out =
        chws::Session::run(&s, &[("input_ids", &ids), ("attention_mask", &mask)], &[]).unwrap();
    let w = s.n_embd();
    let flat = out[0].1.as_f32().unwrap();
    for (i, want) in single.iter().enumerate() {
        let c = cos(&flat[i * w..(i + 1) * w], want);
        assert!(c > 0.9999, "row {i}: cosine {c}");
    }
}

#[test]
fn an_embedder_names_its_space_by_model_file_and_engine() {
    let space = |pack| {
        chws::Session::space(&open(pack, Accelerator::Cpu))
            .unwrap()
            .unwrap()
    };
    let (q8, f16) = (space(&Q8), space(&F16));
    assert!(
        q8.starts_with(&format!("gguf:sha256:{};llama-cpp-rs:", Q8_FILES[0].sha256)),
        "{q8}"
    );
    assert!(f16.contains(F16_FILES[0].sha256), "{f16}");
    // The same engine, another file: another space.
    assert_ne!(q8, f16);
    assert_eq!(
        q8.split_once(';').unwrap().1,
        f16.split_once(';').unwrap().1
    );
    println!("{q8}");
}

#[test]
fn quantised_and_half_precision_files_agree_within_the_q8_bar() {
    let q = embed(&open(&Q8, Accelerator::Cpu), &TEXTS);
    let h = embed(&open(&F16, Accelerator::Cpu), &TEXTS);
    let bar = Tolerance::for_precision(Precision::Q8).min_cosine;
    for (i, (a, b)) in q.iter().zip(&h).enumerate() {
        let c = cos(a, b);
        println!("text {i}: q8 against f16 cosine {c:.5}");
        assert!(c >= bar, "text {i}: {c} below {bar}");
    }
}

#[test]
fn bad_calls_are_errors() {
    let s = open(&Q8, Accelerator::Cpu);
    let ids = Tensor::i64(vec![1, 3], vec![101, 2000, 102]).unwrap();
    let f = chws::Session::run;
    assert!(
        f(&s, &[("tokens", &ids)], &[])
            .unwrap_err()
            .contains("no input")
    );
    assert!(f(&s, &[], &[]).unwrap_err().contains("missing"));
    assert!(
        f(&s, &[("input_ids", &ids)], &["logits"])
            .unwrap_err()
            .contains("no output")
    );
    let out_of_vocab = Tensor::i64(vec![1, 1], vec![9_999_999]).unwrap();
    assert!(
        f(&s, &[("input_ids", &out_of_vocab)], &[])
            .unwrap_err()
            .contains("outside the vocabulary")
    );
    let wrong = Tensor::f32(vec![1, 1], vec![1.0]).unwrap();
    assert!(
        f(&s, &[("input_ids", &wrong)], &[])
            .unwrap_err()
            .contains("must be i64")
    );
    let empty = Tensor::i64(vec![1, 0], vec![]).unwrap();
    assert!(f(&s, &[("input_ids", &empty)], &[]).is_err());
    assert!(
        Cggf::new()
            .open_gguf(
                std::path::Path::new("missing.gguf"),
                Accelerator::Cpu,
                &OpenOptions::default()
            )
            .is_err()
    );
    assert!(Cggf::new().available(Accelerator::WebGpu).is_err());
}

#[test]
fn the_conformance_suite_passes_on_every_device_this_build_has() {
    let path = model(&F16);
    let s = open(&F16, Accelerator::Cpu);
    // Recorded from the CPU run itself: the suite then checks determinism,
    // threads, the bad-call behaviour and that every other device agrees.
    let cases: Vec<Case> = TEXTS
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let ids = s.tokenize(t);
            let ids = Tensor::i64(vec![1, ids.len()], ids).unwrap();
            let want = chws::Session::run(&s, &[("input_ids", &ids)], &[]).unwrap();
            Case {
                name: format!("text{i}"),
                inputs: vec![("input_ids".into(), ids)],
                outputs: vec!["embedding".into()],
                expected: want,
            }
        })
        .collect();
    let report = run_suite(
        &Cggf::new(),
        Platform::current(),
        &path,
        &OpenOptions::default(),
        &cases,
        Tolerance::SAME_WEIGHTS,
    );
    println!("{report}");
    report.assert_ok();
    let devices = agree_across_devices(
        &Cggf::new(),
        Platform::current(),
        &path,
        &OpenOptions::default(),
        &cases,
        Tolerance::SAME_WEIGHTS,
    )
    .unwrap();
    println!("{devices:?}");
}
