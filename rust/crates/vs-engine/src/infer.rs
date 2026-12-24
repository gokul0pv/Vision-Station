//! Trained networks (.onnx) through ONNX Runtime, for every check that has one.
//!
//! The runtime is a library beside the program (`onnxruntime.dll`), loaded on
//! first use: the DirectML build of it runs on any DirectX 12 graphics card,
//! the plain one on the processor. A model that asks for the graphics card
//! runs on the processor when there is none; it never fails for that.
use crate::paths;
use crate::py::{Dict, PyErr, PyResult, Settings};
use ort::environment::GlobalThreadPoolOptions;
use ort::ep::{self, ExecutionProvider};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{DynValue, TensorRef, ValueType};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::UNIX_EPOCH;

/// What a network answers: numbers and how they are laid out.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
impl Tensor {
    /// The layout without its ones, as `np.squeeze` leaves it.
    pub fn squeezed(&self) -> Vec<usize> {
        self.shape.iter().copied().filter(|n| *n != 1).collect()
    }
}

/// One graphics-card model runs at a time, and none is made meanwhile: two at
/// once crash DirectML.
static GPU: Mutex<()> = Mutex::new(());

/// Sessions of one network on the processor. A session must not run twice at
/// once, so checks side by side each take one; another is made while all are
/// busy. They share the runtime's threads, not their memory: a second one of
/// the text networks takes 190 MB; a third made nothing faster.
const COPIES: usize = 2;

struct Copies {
    idle: Vec<Session>,
    made: usize,
}
pub struct Model {
    copies: Mutex<Copies>,
    back: Condvar,
    path: PathBuf,
    /// the file as it was opened: a copy is never made of a newer one
    stamp: (u128, u64),
    /// -1 where any size is taken
    pub input: Vec<i64>,
    pub meta: HashMap<String, String>,
    pub gpu: bool,
}

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
/// The runtime's own error, worded as its Python package words it.
fn failed<R>(e: ort::Error<R>) -> PyErr {
    use ort::ErrorCode::*;
    let (n, name) = match e.code() {
        Ok => (0, "SUCCESS"),
        InvalidArgument => (2, "INVALID_ARGUMENT"),
        NoSuchFile => (3, "NO_SUCHFILE"),
        NoModel => (4, "NO_MODEL"),
        EngineError => (5, "ENGINE_ERROR"),
        RuntimeException => (6, "RUNTIME_EXCEPTION"),
        InvalidProtobuf => (7, "INVALID_PROTOBUF"),
        ModelLoaded => (8, "MODEL_LOADED"),
        NotImplemented => (9, "NOT_IMPLEMENTED"),
        InvalidGraph => (10, "INVALID_GRAPH"),
        ExecutionProviderFailure => (11, "EP_FAIL"),
        ModelLoadCanceled => (12, "MODEL_LOAD_CANCELED"),
        CompilationRequired => (13, "MODEL_REQUIRES_COMPILATION"),
        NotFound => (14, "NOT_FOUND"),
        _ => (1, "FAIL"),
    };
    let text = format!("[ONNXRuntimeError] : {n} : {name} : {}", e.message());
    PyErr::new("RuntimeError", text.lines().next().unwrap_or("").chars().take(300).collect::<String>())
}

fn library() -> Option<PathBuf> {
    let name = if cfg!(windows) { "onnxruntime.dll" } else if cfg!(target_os = "macos") { "libonnxruntime.dylib" } else { "libonnxruntime.so" };
    let set = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from);
    let home = paths::home();
    set.into_iter().chain([home.join(name), home.join("runtime").join(name)]).find(|p| p.is_file())
}
fn environment() -> PyResult<&'static ort::environment::Environment> {
    static E: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    E.get_or_init(|| {
        let lib = library().ok_or("no inference runtime installed - put onnxruntime beside the program")?;
        ort::init_from(&lib).map_err(|e| e.to_string())?.with_telemetry(false)
            .with_global_thread_pool(GlobalThreadPoolOptions::default()).build().map_err(|e| e.to_string())
    }).as_ref().map_err(|e| PyErr::new("ImportError", e.clone()))
}

/// Why networks cannot run on this PC; None when they can.
pub fn unavailable() -> Option<String> {
    environment().err().map(|e| e.msg)
}

/// The graphics-card routes this runtime has, best first.
pub fn gpu_providers() -> Vec<&'static str> {
    if environment().is_err() {
        return vec![];
    }
    let mut v = vec![];
    if ep::CUDA::is_available().unwrap_or(false) {
        v.push("CUDAExecutionProvider");
    }
    if ep::DirectML::is_available().unwrap_or(false) {
        v.push("DmlExecutionProvider");
    }
    v
}
fn forced() -> String {
    std::env::var("VS_DEVICE").unwrap_or_default().trim().to_uppercase()
}
/// The device of a check whose own setting is `gpu`.
pub fn wants_gpu(gpu: bool) -> bool {
    gpu || forced() == "GPU"
}
/// Text and the deep surface model use the graphics card whenever there is one.
pub fn best_gpu() -> bool {
    forced() != "CPU" && !gpu_providers().is_empty()
}
pub fn cpu_only() -> bool {
    forced() == "CPU"
}

/// A network made ready to run, and whether on the graphics card.
fn session(path: &Path, gpu: bool) -> PyResult<(Session, bool)> {
    let env = environment()?;
    let have = if gpu { gpu_providers() } else { vec![] };
    let gpu = !have.is_empty();
    let _one = gpu.then(|| held(&GPU));
    let mut b = Session::builder(env).map_err(failed)?
        .with_optimization_level(GraphOptimizationLevel::Level3).map_err(failed)?;
    if gpu {
        let on: Vec<_> = have.iter().map(|p| if p.starts_with('C') {
            ep::CUDA::default().build()
        } else {
            ep::DirectML::default().build()
        }).collect();
        b = b.with_execution_providers(on).map_err(failed)?;
        if have[0].starts_with('D') {
            b = b.with_memory_pattern(false).map_err(failed)?.with_parallel_execution(false).map_err(failed)?;
        }
    }
    Ok((b.commit_from_file(path).map_err(failed)?, gpu))
}
/// A session taken for one run; handed back however the run ends.
struct Taken<'a>(&'a Model, Option<Session>);
impl Drop for Taken<'_> {
    fn drop(&mut self) {
        held(&self.0.copies).idle.extend(self.1.take());
        self.0.back.notify_one();
    }
}

impl Model {
    fn take(&self) -> Taken<'_> {
        let mut c = held(&self.copies);
        let mut may = !self.gpu;
        loop {
            if let Some(s) = c.idle.pop() {
                return Taken(self, Some(s));
            }
            if may && c.made < COPIES {
                c.made += 1;
                drop(c);
                let same = || stamp(&self.path) == self.stamp;
                let s = if same() { session(&self.path, false).ok().filter(|_| same()) } else { None };
                if let Some((s, _)) = s {
                    return Taken(self, Some(s));
                }
                // no memory, or the file is another by now: wait for one there is
                may = false;
                c = held(&self.copies);
                c.made -= 1;
                continue;
            }
            c = self.back.wait(c).unwrap_or_else(|e| e.into_inner());
        }
    }
    fn open(path: &Path, gpu: bool) -> PyResult<Model> {
        if !path.is_file() {
            return Err(PyErr::new("FileNotFoundError", path.display().to_string()));
        }
        let stamp = stamp(path);
        let (s, gpu) = session(path, gpu)?;
        let input = match s.inputs().first().map(|i| i.dtype()) {
            Some(ValueType::Tensor { shape, .. }) => shape.iter().copied().collect(),
            _ => vec![],
        };
        let mut meta = HashMap::new();
        if let Ok(m) = s.metadata() {
            for k in m.custom_keys().unwrap_or_default() {
                if let Some(v) = m.custom(&k) {
                    meta.insert(k, v);
                }
            }
        }
        Ok(Model { copies: Mutex::new(Copies { idle: vec![s], made: 1 }), back: Condvar::new(), path: path.into(), stamp, input, meta, gpu })
    }
    /// The size this model takes in place `k`, or `d` when it takes any.
    pub fn side(&self, k: usize, d: usize) -> usize {
        self.input.get(k).filter(|n| **n > 0).map_or(d, |n| *n as usize)
    }
    pub fn run(&self, shape: [usize; 4], data: &[f32]) -> PyResult<Vec<Tensor>> {
        let x = TensorRef::from_array_view((shape, data)).map_err(failed)?;
        let _one = self.gpu.then(|| held(&GPU));
        let mut s = self.take();
        let Some(s) = &mut s.1 else { unreachable!("taken with a session") };
        let out = s.run(ort::inputs![x]).map_err(failed)?;
        out.iter().map(|(_, v)| numbers(&v)).collect()
    }
}
fn numbers(v: &DynValue) -> PyResult<Tensor> {
    let of = |s: &ort::value::Shape| s.iter().map(|n| *n as usize).collect();
    if let Ok((s, d)) = v.try_extract_tensor::<f32>() {
        return Ok(Tensor { shape: of(s), data: d.to_vec() });
    }
    if let Ok((s, d)) = v.try_extract_tensor::<f64>() {
        return Ok(Tensor { shape: of(s), data: d.iter().map(|v| *v as f32).collect() });
    }
    let (s, d) = v.try_extract_tensor::<i64>().map_err(failed)?;
    Ok(Tensor { shape: of(s), data: d.iter().map(|v| *v as f32).collect() })
}

/// When a model file was written and its size: one trained again under the
/// same name is another model.
pub fn stamp(p: &Path) -> (u128, u64) {
    std::fs::metadata(p).map_or((0, 0), |m| {
        let t = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        (t.map_or(0, |d| d.as_nanos()), m.len())
    })
}
type Open = HashMap<(PathBuf, bool), ((u128, u64), Arc<Model>)>;

/// The model in a file, opened once and kept.
pub fn load(path: &Path, gpu: bool) -> PyResult<Arc<Model>> {
    static OPEN: Mutex<Option<Open>> = Mutex::new(None);
    let key = (std::path::absolute(path).unwrap_or_else(|_| path.into()), gpu);
    let now = stamp(path);
    let mut open = held(&OPEN);
    let open = open.get_or_insert_default();
    if let Some((was, m)) = open.get(&key) {
        if *was == now {
            return Ok(m.clone());
        }
    }
    let m = Arc::new(Model::open(path, gpu)?);
    if let Some((_, old)) = open.insert(key, (now, m.clone())) {
        if old.gpu {
            std::mem::forget(old); // a DirectML model let go of crashes the next one
        }
    }
    Ok(m)
}
/// The file a check's "model" setting names, looked for in the job's folder.
pub fn file_of(p: &Dict, folder: &str) -> Option<PathBuf> {
    let name = p.word("model", "");
    if name.is_empty() {
        return None;
    }
    Some(Path::new(folder).join(name)).filter(|p| p.exists())
}
