// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cnnx: the ONNX back end of chws.
//!
//! ONNX Runtime through the `ort` crate, one execution provider per
//! [`Accelerator`], each behind the Cargo feature that compiles it in (the
//! provider table is the one of cmbd). The default build is the CPU provider
//! on the prebuilt static runtime. Every provider is registered with
//! `error_on_failure`: a provider that cannot start is an error here, never a
//! silent run on the CPU.
//!
//! ```no_run
//! use chws::{DeviceRequest, OpenOptions, Platform, select};
//! let backend = cnnx::Cnnx::new();
//! let canary = |_s: &dyn chws::Session| Ok("no canary in this example".to_string());
//! let (session, why) = select(
//!     DeviceRequest::Auto,
//!     Platform::current(),
//!     &backend,
//!     std::path::Path::new("model.onnx"),
//!     &OpenOptions::default(),
//!     &canary,
//! )
//! .map_err(|s| s.why())
//! .unwrap();
//! println!("{}", why.why());
//! # let _ = session;
//! ```

use chws::{
    Accelerator, Backend, DType, Data, Format, OpenOptions, Presence, Session, Tensor, TensorInfo,
};
#[allow(unused_imports)]
use ort::ep::ExecutionProvider;
use ort::ep::ExecutionProviderDispatch;
use ort::session::{OutputSelector, RunOptions, builder::GraphOptimizationLevel};
use ort::value::{DynValue, Tensor as OrtTensor, ValueType};
use ort::value::{Shape, TensorElementType};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
static ENV_NAME: OnceLock<&'static str> = OnceLock::new();

/// Name the process-wide ONNX Runtime environment (it appears in the runtime's
/// logs and profiles; the default is `chws`). Call before the first model is
/// opened; afterwards, or when a different name was already set, it is an
/// `Err` and nothing changes.
pub fn set_environment_name(name: &'static str) -> Result<(), String> {
    if ENV.get().is_some() {
        return Err(
            "the ONNX Runtime environment already exists; name it before the first open".into(),
        );
    }
    match ENV_NAME.set(name) {
        Ok(()) => Ok(()),
        Err(_) if ENV_NAME.get() == Some(&name) => Ok(()),
        Err(_) => Err(format!(
            "the environment is already named {:?}",
            ENV_NAME.get().unwrap()
        )),
    }
}

/// ONNX Runtime allows one environment per process; cnnx creates it on first
/// use. An application that creates its own `ort` environment first must do
/// so before opening a model through cnnx and gets an error here.
fn env() -> Result<&'static ort::environment::Environment, String> {
    ENV.get_or_init(|| {
        ort::environment::init()
            .with_name(ENV_NAME.get().copied().unwrap_or("chws"))
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The execution providers that make up `a`, or the name of the feature that
/// is missing. The CPU has none: it is the runtime's default.
fn providers(a: Accelerator) -> Result<Vec<ExecutionProviderDispatch>, &'static str> {
    match a {
        Accelerator::Cpu => Ok(vec![]),
        #[cfg(feature = "webgpu")]
        Accelerator::WebGpu => Ok(vec![ort::ep::WebGPU::default().build().error_on_failure()]),
        #[cfg(not(feature = "webgpu"))]
        Accelerator::WebGpu => Err("webgpu"),
        #[cfg(feature = "cuda")]
        Accelerator::Cuda => Ok(vec![ort::ep::CUDA::default().build().error_on_failure()]),
        #[cfg(not(feature = "cuda"))]
        Accelerator::Cuda => Err("cuda"),
        #[cfg(feature = "tensorrt")]
        Accelerator::TensorRt => Ok(vec![
            ort::ep::TensorRT::default().build().error_on_failure(),
            ort::ep::CUDA::default().build(),
        ]),
        #[cfg(not(feature = "tensorrt"))]
        Accelerator::TensorRt => Err("tensorrt"),
        #[cfg(feature = "directml")]
        Accelerator::DirectMl => Ok(vec![
            ort::ep::DirectML::default()
                .with_device_filter(ort::ep::directml::DeviceFilter::Gpu)
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "directml")]
        Accelerator::DirectMlNpu => Ok(vec![
            ort::ep::DirectML::default()
                .with_device_filter(ort::ep::directml::DeviceFilter::Npu)
                .build()
                .error_on_failure(),
        ]),
        #[cfg(not(feature = "directml"))]
        Accelerator::DirectMl | Accelerator::DirectMlNpu => Err("directml"),
        #[cfg(feature = "coreml")]
        Accelerator::CoreMl => Ok(vec![
            ort::ep::CoreML::default()
                .with_compute_units(ort::ep::coreml::ComputeUnits::CPUAndNeuralEngine)
                .build()
                .error_on_failure(),
        ]),
        #[cfg(not(feature = "coreml"))]
        Accelerator::CoreMl => Err("coreml"),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoNpu => Ok(vec![
            ort::ep::OpenVINO::default()
                .with_device_type("NPU")
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoGpu => Ok(vec![
            ort::ep::OpenVINO::default()
                .with_device_type("GPU")
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoCpu => Ok(vec![
            ort::ep::OpenVINO::default()
                .with_device_type("CPU")
                .build()
                .error_on_failure(),
        ]),
        #[cfg(not(feature = "openvino"))]
        Accelerator::OpenVinoNpu | Accelerator::OpenVinoGpu | Accelerator::OpenVinoCpu => {
            Err("openvino")
        }
        #[cfg(feature = "migraphx")]
        Accelerator::MiGraphX => Ok(vec![
            ort::ep::MIGraphX::default().build().error_on_failure(),
        ]),
        #[cfg(not(feature = "migraphx"))]
        Accelerator::MiGraphX => Err("migraphx"),
        #[cfg(feature = "qnn")]
        Accelerator::Qnn => Ok(vec![
            ort::ep::QNN::default()
                .with_backend_path(if cfg!(windows) {
                    "QnnHtp.dll"
                } else {
                    "libQnnHtp.so"
                })
                .build()
                .error_on_failure(),
        ]),
        #[cfg(not(feature = "qnn"))]
        Accelerator::Qnn => Err("qnn"),
        // Accelerators of other back ends (ggml, MLX).
        _ => Err(""),
    }
}

/// Whether the loaded ONNX Runtime was built with the provider `a` needs.
fn runtime_has(a: Accelerator) -> bool {
    match a {
        Accelerator::Cpu => true,
        #[cfg(feature = "webgpu")]
        Accelerator::WebGpu => ort::ep::WebGPU::is_available().unwrap_or(false),
        #[cfg(feature = "cuda")]
        Accelerator::Cuda => ort::ep::CUDA::is_available().unwrap_or(false),
        #[cfg(feature = "tensorrt")]
        Accelerator::TensorRt => ort::ep::TensorRT::is_available().unwrap_or(false),
        #[cfg(feature = "directml")]
        Accelerator::DirectMl | Accelerator::DirectMlNpu => {
            ort::ep::DirectML::is_available().unwrap_or(false)
        }
        #[cfg(feature = "coreml")]
        Accelerator::CoreMl => ort::ep::CoreML::is_available().unwrap_or(false),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoNpu | Accelerator::OpenVinoGpu | Accelerator::OpenVinoCpu => {
            ort::ep::OpenVINO::is_available().unwrap_or(false)
        }
        #[cfg(feature = "migraphx")]
        Accelerator::MiGraphX => ort::ep::MIGraphX::is_available().unwrap_or(false),
        #[cfg(feature = "qnn")]
        Accelerator::Qnn => ort::ep::QNN::is_available().unwrap_or(false),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The ONNX back end.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cnnx;

impl Cnnx {
    pub fn new() -> Cnnx {
        Cnnx
    }
}

const ACCELERATORS: &[Accelerator] = &[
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
];

impl Backend for Cnnx {
    fn id(&self) -> &'static str {
        "cnnx"
    }

    fn format(&self) -> Format {
        Format::Onnx
    }

    fn accelerators(&self) -> &'static [Accelerator] {
        ACCELERATORS
    }

    fn available(&self, a: Accelerator) -> Result<(), String> {
        if let Err(feature) = providers(a) {
            return Err(if feature.is_empty() {
                format!("{a} is not an ONNX Runtime provider")
            } else {
                format!("cnnx was built without the `{feature}` feature")
            });
        }
        // With a dynamically loaded runtime the first call may fail to load
        // the library; that is "not available", never a crash.
        match catch_unwind(AssertUnwindSafe(|| env().map(|_| runtime_has(a)))) {
            Ok(Ok(true)) => Ok(()),
            Ok(Ok(false)) => Err(format!("the loaded ONNX Runtime has no {a} provider")),
            Ok(Err(e)) => Err(format!("ONNX Runtime did not start: {e}")),
            Err(_) => Err("ONNX Runtime could not be loaded".into()),
        }
    }

    fn presence(&self, a: Accelerator, platform: chws::Platform) -> Presence {
        chws::probe::presence(a, platform)
    }

    fn open(
        &self,
        model: &Path,
        a: Accelerator,
        opts: &OpenOptions,
    ) -> Result<Box<dyn Session>, String> {
        let eps = providers(a)
            .map_err(|f| format!("{a} is not compiled into this build (feature `{f}`)"))?;
        let env = env()?;
        let mut b = ort::session::Session::builder(env).map_err(err)?;
        // Level3 is the CPU provider's best; other providers partition the
        // graph themselves and take the runtime's default (all levels).
        b = b
            .with_optimization_level(if a == Accelerator::Cpu {
                GraphOptimizationLevel::Level3
            } else {
                GraphOptimizationLevel::All
            })
            .map_err(err)?;
        if opts.threads > 0 {
            b = b.with_intra_threads(opts.threads).map_err(err)?;
        }
        b = b.with_inter_threads(1).map_err(err)?;
        if matches!(a, Accelerator::DirectMl | Accelerator::DirectMlNpu) {
            // Both are required by the DirectML provider.
            b = b.with_memory_pattern(false).map_err(err)?;
            b = b.with_parallel_execution(false).map_err(err)?;
        }
        if let Some(p) = &opts.profile {
            b = b.with_profiling(p).map_err(err)?;
        }
        if !eps.is_empty() {
            b = b.with_execution_providers(eps).map_err(err)?;
        }
        let session = b
            .commit_from_file(model)
            .map_err(|e| format!("{}: {e}", model.display()))?;
        Ok(Box::new(OrtSession {
            session: Mutex::new(session),
        }))
    }
}

struct OrtSession {
    session: Mutex<ort::session::Session>,
}

fn dtype_of(t: TensorElementType) -> Option<DType> {
    Some(match t {
        TensorElementType::Float32 => DType::F32,
        TensorElementType::Float16 => DType::F16,
        TensorElementType::Int64 => DType::I64,
        TensorElementType::Int32 => DType::I32,
        TensorElementType::Uint8 => DType::U8,
        TensorElementType::Bool => DType::Bool,
        _ => return None,
    })
}

fn info(o: &ort::value::Outlet) -> TensorInfo {
    match o.dtype() {
        ValueType::Tensor { ty, shape, .. } => TensorInfo {
            name: o.name().to_string(),
            dtype: dtype_of(*ty),
            shape: shape.iter().map(|&d| usize::try_from(d).ok()).collect(),
        },
        _ => TensorInfo {
            name: o.name().to_string(),
            dtype: None,
            shape: vec![],
        },
    }
}

fn to_ort(t: &Tensor) -> Result<DynValue, String> {
    let shape: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
    Ok(match &t.data {
        Data::F32(v) => OrtTensor::from_array((shape, v.clone()))
            .map_err(err)?
            .into_dyn(),
        Data::F16(v) => OrtTensor::from_array((
            shape,
            v.iter()
                .map(|&b| half::f16::from_bits(b))
                .collect::<Vec<_>>(),
        ))
        .map_err(err)?
        .into_dyn(),
        Data::I64(v) => OrtTensor::from_array((shape, v.clone()))
            .map_err(err)?
            .into_dyn(),
        Data::I32(v) => OrtTensor::from_array((shape, v.clone()))
            .map_err(err)?
            .into_dyn(),
        Data::U8(v) => OrtTensor::from_array((shape, v.clone()))
            .map_err(err)?
            .into_dyn(),
        Data::Bool(v) => OrtTensor::from_array((shape, v.clone()))
            .map_err(err)?
            .into_dyn(),
    })
}

fn to_ort_owned(t: Tensor) -> Result<DynValue, String> {
    let shape: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
    Ok(match t.data {
        Data::F32(v) => OrtTensor::from_array((shape, v)).map_err(err)?.into_dyn(),
        Data::F16(v) => OrtTensor::from_array((
            shape,
            v.into_iter().map(half::f16::from_bits).collect::<Vec<_>>(),
        ))
        .map_err(err)?
        .into_dyn(),
        Data::I64(v) => OrtTensor::from_array((shape, v)).map_err(err)?.into_dyn(),
        Data::I32(v) => OrtTensor::from_array((shape, v)).map_err(err)?.into_dyn(),
        Data::U8(v) => OrtTensor::from_array((shape, v)).map_err(err)?.into_dyn(),
        Data::Bool(v) => OrtTensor::from_array((shape, v)).map_err(err)?.into_dyn(),
    })
}

fn from_ort(name: &str, v: &DynValue) -> Result<Tensor, String> {
    let ValueType::Tensor { ty, .. } = v.dtype() else {
        return Err(format!("output {name} is not a tensor"));
    };
    let shape_of = |s: &Shape| s.iter().map(|&d| d.max(0) as usize).collect::<Vec<_>>();
    let (shape, data) = match ty {
        TensorElementType::Float32 => {
            let (s, d) = v.try_extract_tensor::<f32>().map_err(err)?;
            (shape_of(s), Data::F32(d.to_vec()))
        }
        TensorElementType::Float16 => {
            let (s, d) = v.try_extract_tensor::<half::f16>().map_err(err)?;
            (
                shape_of(s),
                Data::F16(d.iter().map(|x| x.to_bits()).collect()),
            )
        }
        TensorElementType::Int64 => {
            let (s, d) = v.try_extract_tensor::<i64>().map_err(err)?;
            (shape_of(s), Data::I64(d.to_vec()))
        }
        TensorElementType::Int32 => {
            let (s, d) = v.try_extract_tensor::<i32>().map_err(err)?;
            (shape_of(s), Data::I32(d.to_vec()))
        }
        TensorElementType::Uint8 => {
            let (s, d) = v.try_extract_tensor::<u8>().map_err(err)?;
            (shape_of(s), Data::U8(d.to_vec()))
        }
        TensorElementType::Bool => {
            let (s, d) = v.try_extract_tensor::<bool>().map_err(err)?;
            (shape_of(s), Data::Bool(d.to_vec()))
        }
        other => {
            return Err(format!(
                "output {name} has the unsupported element type {other:?}"
            ));
        }
    };
    Tensor::new(shape, data).map_err(err)
}

impl OrtSession {
    /// The one run path. `names` are the input names; `value(i)` makes the
    /// ONNX Runtime value of input `i` (cloned from a borrow, or moved).
    fn go(
        &self,
        names: &[&str],
        mut value: impl FnMut(usize) -> Result<DynValue, String>,
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String> {
        let mut session = self
            .session
            .lock()
            .map_err(|_| "session lock poisoned".to_string())?;
        // Check the names here so the error says which one is wrong.
        for n in names {
            if !session.inputs().iter().any(|i| i.name() == *n) {
                return Err(format!(
                    "the model has no input {n:?}; its inputs are {:?}",
                    session
                        .inputs()
                        .iter()
                        .map(|i| i.name())
                        .collect::<Vec<_>>()
                ));
            }
        }
        for i in session.inputs() {
            if !names.contains(&i.name()) {
                return Err(format!("input {:?} is missing", i.name()));
            }
        }
        let known: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        for o in outputs {
            if !known.iter().any(|k| k == o) {
                return Err(format!(
                    "the model has no output {o:?}; its outputs are {known:?}"
                ));
            }
        }
        let values: Vec<(String, DynValue)> = names
            .iter()
            .enumerate()
            .map(|(i, n)| Ok((n.to_string(), value(i)?)))
            .collect::<Result<_, String>>()?;
        let wanted: Vec<String> = if outputs.is_empty() {
            known
        } else {
            outputs.iter().map(|s| s.to_string()).collect()
        };
        let mut sel = OutputSelector::no_default();
        for w in &wanted {
            sel = sel.with(w.clone());
        }
        let options = RunOptions::new().map_err(err)?.with_outputs(sel);
        let result = session.run_with_options(values, &options).map_err(err)?;
        wanted
            .iter()
            .map(|n| {
                let v = result
                    .get(n)
                    .ok_or_else(|| format!("the runtime returned no output {n:?}"))?;
                Ok((n.clone(), from_ort(n, v)?))
            })
            .collect()
    }
}

impl Session for OrtSession {
    fn inputs(&self) -> Vec<TensorInfo> {
        self.session
            .lock()
            .map(|s| s.inputs().iter().map(info).collect())
            .unwrap_or_default()
    }

    fn outputs(&self) -> Vec<TensorInfo> {
        self.session
            .lock()
            .map(|s| s.outputs().iter().map(info).collect())
            .unwrap_or_default()
    }

    fn run(
        &self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String> {
        let names: Vec<&str> = inputs.iter().map(|(n, _)| *n).collect();
        self.go(&names, |i| to_ort(inputs[i].1), outputs)
    }

    /// Moves each buffer into ONNX Runtime instead of cloning it.
    fn run_owned(
        &self,
        inputs: Vec<(String, Tensor)>,
        outputs: &[&str],
    ) -> Result<Vec<(String, Tensor)>, String> {
        let (names_owned, mut tensors): (Vec<String>, Vec<Option<Tensor>>) =
            inputs.into_iter().map(|(n, t)| (n, Some(t))).unzip();
        let names: Vec<&str> = names_owned.iter().map(String::as_str).collect();
        self.go(
            &names,
            |i| to_ort_owned(tensors[i].take().ok_or("input used twice")?),
            outputs,
        )
    }

    fn end_profile(&self) -> Option<String> {
        self.session
            .lock()
            .ok()
            .and_then(|mut s| s.end_profiling().ok())
    }
}
