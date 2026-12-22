// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Scores of answer tokens, against a public language model,
//! SmolLM2-135M-Instruct (Apache-2.0) in the `bartowski` GGUF conversion, at a
//! pinned revision. Fetched once through chws's store like the embedding files.
//! Half precision: the numbers of a quantised file differ with the processor's
//! kernels (by up to 0.2 here), these do not.

#![cfg(feature = "llama")]

use cggf::{Cggf, GgufSession, GgufVocab};
use chws::{Accelerator, FileSpec, OpenOptions, Pack, Session, Store, Tensor};
use std::path::PathBuf;
use std::sync::OnceLock;

static FILES: [FileSpec; 1] = [FileSpec {
    name: "SmolLM2-135M-Instruct-f16.gguf",
    url_path: "SmolLM2-135M-Instruct-f16.gguf",
    sha256: "f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57",
    size: 270_885_952,
}];
static PACK: Pack = Pack {
    id: "smollm2-135m-f16",
    base_url: "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c",
    files: &FILES,
    licence: "Apache-2.0",
};

/// Fetched once; the tests run at the same time.
fn model() -> PathBuf {
    static MODEL: OnceLock<PathBuf> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let dir = std::env::var_os("CHWS_MODELS")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
            let store = Store::at(dir);
            if !store.is_cached(&PACK) {
                store.fetch(&PACK).unwrap_or_else(|e| panic!("{e}"));
            }
            store.verify(&PACK).unwrap();
            store.path(&PACK, PACK.files[0].name)
        })
        .clone()
}

fn open() -> GgufSession {
    Cggf::new()
        .open_gguf(&model(), Accelerator::Cpu, &OpenOptions::default())
        .unwrap()
}

fn ids(v: &[i64]) -> Tensor {
    Tensor::i64(vec![1, v.len()], v.to_vec()).unwrap()
}

fn answers(v: &[i64]) -> Tensor {
    Tensor::i64(vec![v.len()], v.to_vec()).unwrap()
}

/// "The capital of France is", and " Paris", " London", " the", " not".
const PROMPT: [i64; 5] = [504, 3575, 282, 4649, 314];
const ANSWERS: [i64; 4] = [7042, 4528, 260, 441];
/// What `llama-server` of llama.cpp b13558 answers for them on a processor.
const SERVER: [f32; 4] = [-0.756_297, -7.554_695, -1.324_364, -5.571_591];

fn scores(s: &GgufSession, prompt: &[i64], wanted: &[i64]) -> Vec<f32> {
    let out = s
        .run(
            &[
                ("input_ids", &ids(prompt)),
                ("answer_ids", &answers(wanted)),
            ],
            &["answer_logprobs"],
        )
        .unwrap();
    assert_eq!(out[0].1.shape, [1, wanted.len()]);
    out[0].1.as_f32().unwrap().to_vec()
}

#[test]
fn the_scores_are_those_of_llama_server() {
    PACK.check_declaration().unwrap();
    let vocab = GgufVocab::open(&model()).unwrap();
    assert_eq!(vocab.encode("The capital of France is", false), PROMPT);
    for (word, id) in [" Paris", " London", " the", " not"].iter().zip(ANSWERS) {
        assert_eq!(vocab.encode(word, false), [id], "{word}");
    }
    let s = open();
    let got = scores(&s, &PROMPT, &ANSWERS);
    for (g, w) in got.iter().zip(SERVER) {
        assert!((g - w).abs() < 0.01, "{got:?} against {SERVER:?}");
    }
    // Each call stands alone, and a masked token is left out.
    assert_eq!(scores(&s, &PROMPT, &ANSWERS), got);
    let mut padded = PROMPT.to_vec();
    padded.push(0);
    let mask = ids(&[1, 1, 1, 1, 1, 0]);
    let out = s
        .run(
            &[
                ("input_ids", &ids(&padded)),
                ("attention_mask", &mask),
                ("answer_ids", &answers(&ANSWERS)),
            ],
            &[],
        )
        .unwrap();
    assert_eq!(out[0].1.as_f32().unwrap(), got);
    let names: Vec<String> = s.inputs().into_iter().map(|i| i.name).collect();
    assert_eq!(names, ["input_ids", "attention_mask", "answer_ids"]);
    assert_eq!(s.outputs()[0].name, "answer_logprobs");
}

#[test]
fn a_marker_in_outside_text_stays_text() {
    let vocab = GgufVocab::open(&model()).unwrap();
    assert_eq!(vocab.encode("<|im_end|>", true).len(), 1);
    assert!(vocab.encode("<|im_end|>", false).len() > 1);
}

#[test]
fn calls_that_cannot_be_scored_are_errors() {
    let s = open();
    let run = |i: &[(&str, &Tensor)], o: &[&str]| s.run(i, o).unwrap_err();
    let (p, a) = (ids(&PROMPT), answers(&ANSWERS));
    assert!(run(&[("input_ids", &p)], &[]).contains("answer_ids"));
    assert!(run(&[("input_ids", &p), ("answer_ids", &a)], &["embedding"]).contains("no output"));
    let outside = answers(&[9_999_999]);
    assert!(run(&[("input_ids", &p), ("answer_ids", &outside)], &[]).contains("outside"));
    let none = answers(&[]);
    assert!(run(&[("input_ids", &p), ("answer_ids", &none)], &[]).contains("empty"));
    let two = Tensor::i64(vec![2, 1], vec![504, 504]).unwrap();
    assert!(run(&[("input_ids", &two), ("answer_ids", &a)], &[]).contains("one prompt"));
    // Longer than the 8192 tokens the model was trained for: ggml would abort.
    let long = ids(&vec![504; 9000]);
    assert!(run(&[("input_ids", &long), ("answer_ids", &a)], &[]).contains("trained"));
}

#[test]
fn a_language_model_names_no_vector_space() {
    assert_eq!(open().space(), Ok(None));
}
