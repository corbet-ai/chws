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
use sha2::{Digest, Sha256};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// The commit of `llama-cpp-rs` the workspace patches in; a test holds it to
/// `Cargo.lock`.
const LLAMA_CPP_RS: &str = "fb453e222eb4be31d09e9908af2e3124495bcc3e";

/// The llama.cpp that commit of the binding carries (its submodule). The
/// binding is chosen by the workspace that builds, so only the compiled library
/// can say which engine it is; it must say this one.
const LLAMA_CPP: &str = "1579b02545274244eb159d204218d8dfab37baf0";

unsafe extern "C" {
    // Of the ggml that llama-cpp-sys-2 links: static strings.
    fn ggml_version() -> *const std::ffi::c_char;
    fn ggml_commit() -> *const std::ffi::c_char;
}

/// Which engine computes: the pinned binding, and what the compiled library
/// says of itself. An error when that is not the pinned llama.cpp: built without
/// its git history ("unknown"), changed locally ("-dirty") or another commit,
/// two engines could answer to one name.
fn engine() -> Result<String, String> {
    // SAFETY: both return a pointer to a NUL-terminated string literal.
    let (version, commit) = unsafe {
        (
            std::ffi::CStr::from_ptr(ggml_version()),
            std::ffi::CStr::from_ptr(ggml_commit()),
        )
    };
    engine_name(&version.to_string_lossy(), &commit.to_string_lossy())
}

/// `commit` is an abbreviation of a length that git chooses.
fn engine_name(version: &str, commit: &str) -> Result<String, String> {
    if commit.len() < 7 || !LLAMA_CPP.starts_with(commit) {
        return Err(format!(
            "the compiled llama.cpp says it is {commit:?}, not {LLAMA_CPP}: \
             its vectors cannot be named"
        ));
    }
    Ok(format!(
        "llama-cpp-rs:{LLAMA_CPP_RS},ggml:{version}+{commit}"
    ))
}

/// Which file, and in which state: to notice that a path holds another file or
/// other content than before. Outside Unix only size and time are known, so
/// there the hash is taken when the model is opened.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stamp {
    len: u64,
    modified: std::time::SystemTime,
    /// Device, inode, and change time in seconds and nanoseconds.
    #[cfg(unix)]
    file: (u64, u64, i64, i64),
}

fn stamp_of(m: std::io::Result<std::fs::Metadata>, file: &Path) -> Result<Stamp, String> {
    let fail = |e: std::io::Error| format!("{}: {e}", file.display());
    let m = m.map_err(fail)?;
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Ok(Stamp {
        len: m.len(),
        modified: m.modified().map_err(fail)?,
        #[cfg(unix)]
        file: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
    })
}

/// The stamp of what `file` leads to.
fn stamp(file: &Path) -> Result<Stamp, String> {
    stamp_of(std::fs::metadata(file), file)
}

/// The files of a model: `file`, and for a split one (`…-00001-of-00003.gguf`)
/// all its parts.
fn parts(file: &Path) -> Vec<PathBuf> {
    let split = || {
        let name = file.file_name()?.to_str()?.strip_suffix(".gguf")?;
        let (head, total) = name.rsplit_once("-of-")?;
        let (head, first) = head.rsplit_once('-')?;
        let n: u32 = total.parse().ok()?;
        (first == "00001" && total.len() == 5).then(|| {
            (1..=n)
                .map(|i| file.with_file_name(format!("{head}-{i:05}-of-{total}.gguf")))
                .collect::<Vec<_>>()
        })
    };
    split().unwrap_or_else(|| vec![file.to_path_buf()])
}

/// The SHA-256 of the model's files, in order, as one stream. An error when a
/// file read is not the one that was stamped.
fn sha256(files: &[(PathBuf, Stamp)]) -> Result<String, String> {
    let mut hash = Sha256::new();
    for (f, then) in files {
        let fail = |e: std::io::Error| format!("{}: {e}", f.display());
        let mut open = std::fs::File::open(f).map_err(fail)?;
        // Asked of the open file, before and after: a link led elsewhere or a
        // write during the reading does not slip through.
        let same = |open: &std::fs::File| match stamp_of(open.metadata(), f)? == *then {
            true => Ok(()),
            false => Err(format!("{}: changed since it was loaded", f.display())),
        };
        same(&open)?;
        std::io::copy(&mut open, &mut hash).map_err(fail)?;
        same(&open)?;
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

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
        let files = parts(model)
            .into_iter()
            .map(|f| stamp(&f).map(|s| (f, s)))
            .collect::<Result<Vec<_>, _>>()?;
        let m = LlamaModel::load_from_file(be, model, &params)
            .map_err(|e| format!("{}: {e}", model.display()))?;
        // An embedding model says how it pools; a language model does not.
        let arch = m.meta_val_str("general.architecture").unwrap_or_default();
        let language = m.meta_val_str(&format!("{arch}.pooling_type")).is_err();
        let session = GgufSession {
            model: Arc::new(m),
            files,
            space: OnceLock::new(),
            language,
            accelerator: a,
            threads: opts.threads,
            lock: Mutex::new(()),
        };
        // Without a file identity, a later hash could be of another file.
        #[cfg(not(unix))]
        let _ = session.space();
        Ok(session)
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
    /// The model's files as they were when it was loaded.
    files: Vec<(PathBuf, Stamp)>,
    space: OnceLock<Result<String, String>>,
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
    fn space(&self) -> Result<Option<String>, String> {
        if self.language {
            return Ok(None);
        }
        self.space
            .get_or_init(|| {
                let engine = engine()?;
                let hash = sha256(&self.files)?;
                Ok(format!("gguf:sha256:{hash};{engine}"))
            })
            .clone()
            .map(Some)
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_name_is_the_locked_one() {
        let lock =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"))
                .unwrap();
        assert!(
            lock.contains(&format!("?rev={LLAMA_CPP_RS}#{LLAMA_CPP_RS}")),
            "Cargo.lock patches in another llama-cpp-rs than the space name says"
        );
        let e = engine().unwrap();
        assert!(e.starts_with("llama-cpp-rs:"), "{e}");
    }

    #[test]
    fn only_the_pinned_llama_cpp_gets_a_name() {
        for commit in [&LLAMA_CPP[..7], &LLAMA_CPP[..9], LLAMA_CPP] {
            let name = engine_name("1.2.0", commit).unwrap();
            assert!(name.ends_with(&format!("ggml:1.2.0+{commit}")), "{name}");
        }
        let dirty = format!("{}-dirty", &LLAMA_CPP[..9]);
        for commit in ["unknown", "", "1579b0", "0123456789", &dirty] {
            let e = engine_name("1.2.0", commit).unwrap_err();
            assert!(e.contains("cannot be named"), "{e}");
        }
    }

    /// Two files of one size and time, as a model store holds them, and a link
    /// led from the first to the second.
    #[cfg(unix)]
    #[test]
    fn a_link_led_elsewhere_is_not_the_loaded_file() {
        let dir = std::env::temp_dir().join(format!("cggf-stamp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b, link) = (dir.join("a"), dir.join("b"), dir.join("link"));
        std::fs::write(&a, b"one").unwrap();
        std::fs::write(&b, b"two").unwrap();
        let time = std::fs::metadata(&a).unwrap().modified().unwrap();
        std::fs::File::options()
            .write(true)
            .open(&b)
            .unwrap()
            .set_modified(time)
            .unwrap();
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let loaded = [(link.clone(), stamp(&link).unwrap())];
        assert_eq!(sha256(&loaded).unwrap(), sha256(&loaded).unwrap());
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        let now = stamp(&link).unwrap();
        assert_eq!((now.len, now.modified), (loaded[0].1.len, time));
        let e = sha256(&loaded).unwrap_err();
        assert!(e.contains("changed since it was loaded"), "{e}");
        for f in [&link, &a, &b] {
            std::fs::remove_file(f).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn a_split_model_is_all_its_parts() {
        let all = parts(Path::new("/m/x-00001-of-00002.gguf"));
        assert_eq!(
            all,
            [
                PathBuf::from("/m/x-00001-of-00002.gguf"),
                PathBuf::from("/m/x-00002-of-00002.gguf")
            ]
        );
        assert_eq!(
            parts(Path::new("/m/x-v1.gguf")),
            [PathBuf::from("/m/x-v1.gguf")]
        );
    }
}
