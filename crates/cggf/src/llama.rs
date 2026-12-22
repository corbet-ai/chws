// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! ggml through `llama-cpp-2`. Every line that names the C++ library is here.

use crate::{ACCELERATORS, ggml_backend_names};
use chws::{
    Accelerator, Backend, DType, Data, Format, OpenOptions, Platform, Presence, Session, Tensor,
    TensorInfo,
};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::{LlamaBackendDeviceType, list_llama_ggml_backend_devices};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();

/// llama.cpp is initialised once per process.
fn backend() -> Result<&'static LlamaBackend, String> {
    BACKEND
        .get_or_init(|| {
            let mut b = LlamaBackend::init().map_err(|e| e.to_string())?;
            // ggml logs every tensor it loads; the application decides what to
            // show, and that is not this.
            b.void_logs();
            Ok(b)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// The devices ggml found: backend name, description, total memory.
pub fn devices() -> Vec<(String, String, u64)> {
    if backend().is_err() {
        return vec![];
    }
    list_llama_ggml_backend_devices()
        .into_iter()
        .map(|d| (d.backend, d.description, d.memory_total as u64))
        .collect()
}

/// The ggml device index that drives `a`, when this build has one.
fn device_of(a: Accelerator) -> Option<usize> {
    let names = ggml_backend_names(a);
    list_llama_ggml_backend_devices()
        .into_iter()
        .find(|d| {
            matches!(
                d.device_type,
                LlamaBackendDeviceType::Gpu | LlamaBackendDeviceType::IntegratedGpu
            ) && names.iter().any(|n| d.backend.eq_ignore_ascii_case(n))
        })
        .map(|d| d.index)
}

/// The GGUF back end.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cggf;

impl Cggf {
    pub fn new() -> Cggf {
        Cggf
    }

    /// Open `model` on `a` as the concrete session type, which can also
    /// tokenise.
    pub fn open_gguf(
        &self,
        model: &Path,
        a: Accelerator,
        opts: &OpenOptions,
    ) -> Result<GgufSession, String> {
        self.available(a)?;
        let be = backend()?;
        let mut params = LlamaModelParams::default();
        match device_of(a) {
            Some(i) => {
                params = params.with_n_gpu_layers(999);
                params = params.with_devices(&[i]).map_err(|e| e.to_string())?;
            }
            None if a == Accelerator::Cpu => params = params.with_n_gpu_layers(0),
            None => return Err(format!("ggml has no {a} device")),
        }
        if !model.exists() {
            return Err(format!("{}: no such file", model.display()));
        }
        let m = LlamaModel::load_from_file(be, model, &params)
            .map_err(|e| format!("{}: {e}", model.display()))?;
        // An embedding model says how it pools; a language model does not.
        let arch = m.meta_val_str("general.architecture").unwrap_or_default();
        let language = m.meta_val_str(&format!("{arch}.pooling_type")).is_err();
        Ok(GgufSession {
            model: Arc::new(m),
            language,
            accelerator: a,
            threads: opts.threads,
            lock: Mutex::new(()),
        })
    }
}

/// The vocabulary of a GGUF file, without its weights.
pub struct GgufVocab {
    model: LlamaModel,
}

impl GgufVocab {
    pub fn open(model: &Path) -> Result<GgufVocab, String> {
        let be = backend()?;
        if !model.exists() {
            return Err(format!("{}: no such file", model.display()));
        }
        let params = LlamaModelParams::default().with_vocab_only(true);
        let model = LlamaModel::load_from_file(be, model, &params)
            .map_err(|e| format!("{}: {e}", model.display()))?;
        Ok(GgufVocab { model })
    }

    /// Token ids of `text`, with no token added around it. With `markers`,
    /// the text of a special token (a chat marker) is that token; without, it
    /// is ordinary text, so that text from outside cannot forge one.
    pub fn encode(&self, text: &str, markers: bool) -> Vec<i64> {
        self.model
            .vocab()
            .tokenize(text.as_bytes(), false, markers)
            .into_iter()
            .map(|t| i64::from(t.0))
            .collect()
    }
}

impl Backend for Cggf {
    fn id(&self) -> &'static str {
        "cggf"
    }

    fn format(&self) -> Format {
        Format::Gguf
    }

    fn accelerators(&self) -> &'static [Accelerator] {
        ACCELERATORS
    }

    fn available(&self, a: Accelerator) -> Result<(), String> {
        backend().map_err(|e| format!("llama.cpp did not start: {e}"))?;
        if a == Accelerator::Cpu {
            return Ok(());
        }
        if ggml_backend_names(a).is_empty() {
            return Err(format!("{a} is not a ggml backend"));
        }
        match device_of(a) {
            Some(_) => Ok(()),
            None => Err(format!(
                "ggml was built without a {a} backend, or found no such device (it found: {})",
                list_llama_ggml_backend_devices()
                    .iter()
                    .map(|d| d.backend.clone())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    fn presence(&self, a: Accelerator, platform: Platform) -> Presence {
        // ggml enumerated its devices in `available`; a listed device exists.
        if a != Accelerator::Cpu && device_of(a).is_some() {
            Presence::Present
        } else {
            chws::probe::presence(a, platform)
        }
    }

    fn open(
        &self,
        model: &Path,
        a: Accelerator,
        opts: &OpenOptions,
    ) -> Result<Box<dyn Session>, String> {
        Ok(Box::new(self.open_gguf(model, a, opts)?))
    }
}

/// A model opened by ggml on one accelerator: an embedding model, or a
/// language model asked for the scores of a few tokens.
///
/// The ggml context is created for each call and dropped after it: it borrows
/// the model, and a call is far longer than creating it. Calls on one session
/// run one after another.
pub struct GgufSession {
    model: Arc<LlamaModel>,
    language: bool,
    accelerator: Accelerator,
    threads: usize,
    lock: Mutex<()>,
}

impl GgufSession {
    /// The accelerator this session was opened on.
    pub fn accelerator(&self) -> Accelerator {
        self.accelerator
    }

    /// Width of the embedding the model produces.
    pub fn n_embd(&self) -> usize {
        self.model.n_embd() as usize
    }

    /// Token ids of `text` in the file's own vocabulary, with the special
    /// tokens the model asks for.
    pub fn tokenize(&self, text: &str) -> Vec<i64> {
        self.model
            .vocab()
            .tokenize(text.as_bytes(), true, false)
            .into_iter()
            .map(|t| i64::from(t.0))
            .collect()
    }
}

/// The log-probability of each of `answers` as the token after `prompt`, from
/// a softmax over the whole vocabulary.
fn scored(s: &GgufSession, prompt: &[LlamaToken], answers: &[usize]) -> Result<Vec<f32>, String> {
    let be = backend()?;
    let len = prompt.len() as u32;
    // The whole prompt goes in one micro-batch: a model with non-causal
    // attention needs that, and ggml aborts the process otherwise.
    let mut cp = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(len))
        .with_n_batch(len)
        .with_n_ubatch(len);
    if s.threads > 0 {
        cp = cp
            .with_n_threads(s.threads as i32)
            .with_n_threads_batch(s.threads as i32);
    }
    let mut ctx = s.model.new_context(be, cp).map_err(|e| e.to_string())?;
    let mut batch = LlamaBatch::new(prompt.len(), 1);
    batch
        .add_sequence(prompt, 0, false)
        .map_err(|e| e.to_string())?;
    ctx.decode(&mut batch).map_err(|e| e.to_string())?;
    let logits = ctx.logits_ith(prompt.len() as i32 - 1);
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = logits.iter().map(|&l| f64::from(l - top).exp()).sum();
    let norm = total.ln();
    Ok(answers
        .iter()
        .map(|&a| (f64::from(logits[a] - top) - norm) as f32)
        .collect())
}

fn pooled(s: &GgufSession, rows: &[Vec<LlamaToken>]) -> Result<Vec<Vec<f32>>, String> {
    let be = backend()?;
    if rows.iter().any(Vec::is_empty) {
        return Err("a row has no tokens (empty, or all masked out)".into());
    }
    // ggml aborts the whole process (GGML_ASSERT, not a panic) when one batch
    // holds sequences of different lengths for a pooled embedding model, so
    // rows are decoded in groups of equal length, one decode per group.
    let mut lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
    lengths.sort_unstable();
    lengths.dedup();
    let group = |len: usize| rows.iter().enumerate().filter(move |(_, r)| r.len() == len);
    let n_ctx = lengths
        .iter()
        .map(|&l| l * group(l).count())
        .max()
        .unwrap_or(1) as u32;
    let n_seq = lengths.iter().map(|&l| group(l).count()).max().unwrap_or(1) as u32;
    let mut cp = LlamaContextParams::default()
        .with_embeddings(true)
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(n_ctx)
        .with_n_ubatch(n_ctx)
        .with_n_seq_max(n_seq)
        .with_kv_unified(true);
    if s.threads > 0 {
        cp = cp
            .with_n_threads(s.threads as i32)
            .with_n_threads_batch(s.threads as i32);
    }
    let mut ctx = s.model.new_context(be, cp).map_err(|e| e.to_string())?;
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); rows.len()];
    for &len in &lengths {
        let members: Vec<(usize, &Vec<LlamaToken>)> = group(len).collect();
        let mut batch = LlamaBatch::new(len * members.len(), members.len() as i32);
        for (k, (_, r)) in members.iter().enumerate() {
            // An output for every token: pooling needs them all (llama.cpp's
            // own embedding example does the same).
            batch
                .add_sequence(r, k as i32, true)
                .map_err(|e| e.to_string())?;
        }
        // A model with a memory (a causal one) would still hold the group
        // before in the same sequences and refuse this one.
        ctx.clear_kv_cache();
        ctx.decode(&mut batch).map_err(|e| e.to_string())?;
        for (k, (i, _)) in members.iter().enumerate() {
            out[*i] = ctx
                .embeddings_seq_ith(k as i32)
                .map(<[f32]>::to_vec)
                .map_err(|_| {
                    "the model gives no pooled embedding (is it an embedding model with pooling?)"
                        .to_string()
                })?;
        }
    }
    Ok(out)
}

impl Session for GgufSession {
    fn inputs(&self) -> Vec<TensorInfo> {
        let mut inputs = vec![
            TensorInfo {
                name: "input_ids".into(),
                dtype: Some(DType::I64),
                shape: vec![None, None],
            },
            TensorInfo {
                name: "attention_mask".into(),
                dtype: Some(DType::I64),
                shape: vec![None, None],
            },
        ];
        if self.language {
            inputs.push(TensorInfo {
                name: "answer_ids".into(),
                dtype: Some(DType::I64),
                shape: vec![None],
            });
        }
        inputs
    }

    fn outputs(&self) -> Vec<TensorInfo> {
        let (name, width) = if self.language {
            ("answer_logprobs", None)
        } else {
            ("embedding", Some(self.n_embd()))
        };
        vec![TensorInfo {
            name: name.into(),
            dtype: Some(DType::F32),
            shape: vec![None, width],
        }]
    }

    fn run(
        &self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String> {
        let names: Vec<String> = self.inputs().into_iter().map(|i| i.name).collect();
        for (n, _) in inputs {
            if !names.iter().any(|x| x == n) {
                return Err(format!(
                    "the model has no input {n:?}; its inputs are {names:?}"
                ));
            }
        }
        let output = self.outputs().remove(0).name;
        for o in outputs {
            if *o != output {
                return Err(format!(
                    "the model has no output {o:?}; its outputs are [{output:?}]"
                ));
            }
        }
        let find = |name: &str| inputs.iter().find(|(n, _)| *n == name).map(|(_, t)| *t);
        let ids = find("input_ids").ok_or("input \"input_ids\" is missing")?;
        let Data::I64(ids_v) = &ids.data else {
            return Err(format!("input_ids must be i64, got {}", ids.dtype()));
        };
        let &[b, l] = ids.shape.as_slice() else {
            return Err(format!(
                "input_ids must be [batch, length], got {:?}",
                ids.shape
            ));
        };
        let mask: Option<&Vec<i64>> = match find("attention_mask") {
            None => None,
            Some(m) => match (&m.data, m.shape.as_slice()) {
                (Data::I64(v), &[mb, ml]) if mb == b && ml == l => Some(v),
                _ => return Err("attention_mask must be i64 with the shape of input_ids".into()),
            },
        };
        let n_vocab = self.model.n_vocab();
        // ggml asserts (and aborts the process) past the trained context.
        let n_train = self.model.n_ctx_train() as usize;
        if l > n_train {
            return Err(format!(
                "{l} tokens per row; the model was trained for {n_train}"
            ));
        }
        let mut rows = Vec::with_capacity(b);
        for i in 0..b {
            let mut row = Vec::with_capacity(l);
            for j in 0..l {
                if mask.is_some_and(|m| m[i * l + j] == 0) {
                    continue;
                }
                let id = ids_v[i * l + j];
                if id < 0 || id >= i64::from(n_vocab) {
                    return Err(format!(
                        "token id {id} is outside the vocabulary of {n_vocab}"
                    ));
                }
                row.push(LlamaToken::new(id as i32));
            }
            rows.push(row);
        }
        let answers = if self.language {
            let t = find("answer_ids").ok_or("input \"answer_ids\" is missing")?;
            let (Data::I64(v), 1) = (&t.data, t.shape.len()) else {
                return Err("answer_ids must be i64 [answers]".into());
            };
            if let Some(id) = v.iter().find(|&&i| i < 0 || i >= i64::from(n_vocab)) {
                return Err(format!(
                    "token id {id} is outside the vocabulary of {n_vocab}"
                ));
            }
            if v.is_empty() {
                return Err("answer_ids is empty".into());
            }
            Some(v.iter().map(|&i| i as usize).collect::<Vec<_>>())
        } else {
            None
        };
        let _one_at_a_time = self
            .lock
            .lock()
            .map_err(|_| "session lock poisoned".to_string())?;
        if let Some(answers) = answers {
            let [prompt] = rows.as_slice() else {
                return Err(format!("one prompt per call, got {b}"));
            };
            if prompt.is_empty() {
                return Err("the prompt has no tokens".into());
            }
            let scores = scored(self, prompt, &answers)?;
            let t = Tensor::f32(vec![1, scores.len()], scores).map_err(|e| e.to_string())?;
            return Ok(vec![("answer_logprobs".to_string(), t)]);
        }
        let vecs = pooled(self, &rows)?;
        let w = self.n_embd();
        let flat: Vec<f32> = vecs.into_iter().flatten().collect();
        let t = Tensor::f32(vec![b, w], flat).map_err(|e| e.to_string())?;
        Ok(vec![("embedding".to_string(), t)])
    }
}
