//! What this PC can run, and what is chosen for it: where the networks run,
//! which text models, and whether a part detector can be trained here.
//!
//! The same application goes on PCs from a line PC with integrated graphics
//! to one with an RTX 5060, so the PC is looked at once and the rest follows.
use serde_json::{json, Value};
use std::sync::OnceLock;

const GB: f64 = 1073741824.0;
/// GB of the card's own memory to run networks on it. Integrated graphics
/// report little or none: there the processor is the safer place.
pub const MIN_VRAM_INFER: f64 = 2.0;
/// ... and to train on it.
pub const MIN_VRAM_TRAIN: f64 = 4.0;
/// A processor this big runs the networks faster than the graphics card: its
/// checks run side by side, DirectML's one at a time (i7-14700 and RTX 5060,
/// 172 checks: 1.12 s against 2.16 s a picture, no judgement different).
const CPU_FIRST_THREADS: usize = 16;
/// "16 GB" PCs report a little under.
const CPU_FIRST_MEMORY: f64 = 15.0;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Gpu {
    pub name: String,
    pub vendor: String,
    pub vram_gb: f64,
    pub driver: String,
}
#[derive(Debug, Clone, Default)]
pub struct Profile {
    pub cpu: String,
    pub cores: usize,
    pub memory_gb: f64,
    pub gpus: Vec<Gpu>,
    /// the graphics-card routes the model runtime has
    pub gpu_runtime: Vec<String>,
}
#[derive(Debug, Clone)]
pub struct Train {
    pub possible: bool,
    pub why: String,
    pub batch: usize,
}
#[derive(Debug, Clone)]
pub struct Plan {
    pub gpu: bool,
    pub ocr_models: &'static str,
    pub parallel_jobs: bool,
    pub train: Train,
    pub warnings: Vec<String>,
}
const TRAINED: &str = "Vision on Rust small";

fn run(program: &str, args: &[&str]) -> String {
    crate::quiet(program).args(args).output().ok().filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
}
fn tenth(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
/// NVIDIA's own tool knows the memory and driver exactly.
fn from_smi(text: &str) -> Vec<Gpu> {
    text.lines().filter_map(|l| {
        let p: Vec<&str> = l.split(',').map(str::trim).collect();
        let [name, mem, driver, ..] = p[..] else { return None };
        Some(Gpu { name: name.into(), vendor: "NVIDIA".into(), vram_gb: tenth(mem.parse::<f64>().ok()? / 1024.0), driver: driver.into() })
    }).collect()
}
/// Every card from the display adapters' own entries: Windows' other list
/// stops at 4 GB of memory.
fn from_registry(text: &str, have: &mut Vec<Gpu>) {
    let rows = match serde_json::from_str::<Value>(text) {
        Ok(Value::Array(a)) => a,
        Ok(v @ Value::Object(_)) => vec![v],
        _ => vec![],
    };
    for r in rows {
        let name = r["name"].as_str().unwrap_or("").trim().to_string();
        let low = name.to_lowercase();
        if name.is_empty() || have.iter().any(|g| g.name == name) || low.contains("basic") || low.contains("remote") {
            continue;
        }
        let vendor = if low.contains("nvidia") { "NVIDIA" } else if low.contains("amd") || low.contains("radeon") { "AMD" }
            else if low.contains("intel") { "Intel" } else { "other" };
        let vram_gb = r["mem"].as_f64().map_or(0.0, |m| tenth(m / GB));
        have.push(Gpu { name, vendor: vendor.into(), vram_gb, driver: String::new() });
    }
}
fn gpus() -> Vec<Gpu> {
    let mut v = from_smi(&run("nvidia-smi", &["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]));
    if cfg!(windows) {
        from_registry(&run("powershell", &["-NoProfile", "-Command", "Get-ItemProperty \
            'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | \
            ForEach-Object { [pscustomobject]@{ name = $_.DriverDesc; mem = $_.'HardwareInformation.qwMemorySize' } } | \
            ConvertTo-Json -Compress"]), &mut v);
    }
    v
}
/// What this PC has.
pub fn detect(gpu_runtime: Vec<String>) -> Profile {
    let mut s = sysinfo::System::new();
    s.refresh_memory();
    s.refresh_cpu_all();
    let cpu = s.cpus().first().map(|c| c.brand().split_whitespace().collect::<Vec<_>>().join(" ")).filter(|b| !b.is_empty());
    Profile {
        cpu: cpu.unwrap_or("unknown".into()),
        cores: std::thread::available_parallelism().map_or(1, |n| n.get()),
        memory_gb: tenth(s.total_memory() as f64 / GB),
        gpus: gpus(), gpu_runtime,
    }
}
impl Profile {
    /// The card with the most memory.
    pub fn best(&self) -> Option<&Gpu> {
        self.gpus.iter().rev().max_by(|a, b| a.vram_gb.total_cmp(&b.vram_gb))
    }
    /// The card a detector is trained on, when there is one for it.
    pub fn trains_on(&self) -> Option<&Gpu> {
        self.best().filter(|g| g.vram_gb >= MIN_VRAM_TRAIN)
    }
    pub fn plan(&self) -> Plan {
        let best = self.best();
        let mem = self.memory_gb;
        let gpu_ok = !self.gpu_runtime.is_empty() && best.is_some_and(|g| g.vram_gb >= MIN_VRAM_INFER);
        let cpu_first = self.cores >= CPU_FIRST_THREADS && mem >= CPU_FIRST_MEMORY;
        let gpu = gpu_ok && !cpu_first;
        let train = match best {
            None => Train { possible: false, why: "no graphics card: train on a PC with one and copy the model".into(), batch: 0 },
            Some(g) if g.vram_gb < MIN_VRAM_TRAIN => Train {
                possible: false, batch: 0,
                why: format!("{} has {:.0} GB; training needs {MIN_VRAM_TRAIN:.0} GB or more", g.name, g.vram_gb),
            },
            // pieces of 640 px a step for the small network
            Some(g) => Train {
                possible: true, why: format!("on {} ({:.0} GB)", g.name, g.vram_gb),
                batch: ((16.0 * (g.vram_gb / 7.5).min(2.0)) as usize).max(1),
            },
        };
        let mut warnings = vec![];
        if mem > 0.0 && mem < 15.0 {
            warnings.push(format!("{mem:.0} GB of memory: 16 GB is recommended for 20-megapixel pictures"));
        }
        if !gpu && !cpu_first {
            warnings.push("no GPU runtime for the networks: text reading and Find parts run on the processor (slower)".into());
        }
        Plan {
            gpu, train, warnings,
            ocr_models: if gpu && best.is_some_and(|g| g.vram_gb >= 6.0) { "medium" } else { "small" },
            parallel_jobs: !gpu && self.cores >= 8 && mem >= 16.0,
        }
    }
    pub fn describe(&self) -> String {
        let p = self.plan();
        let mut v = vec![format!("Processor: {}, {} threads, {:.0} GB memory", self.cpu, self.cores, self.memory_gb)];
        for g in &self.gpus {
            let driver = if g.driver.is_empty() { String::new() } else { format!(", driver {}", g.driver) };
            v.push(format!("Graphics: {}, {:.0} GB{driver}", g.name, g.vram_gb));
        }
        if self.gpus.is_empty() {
            v.push("Graphics: none found".into());
        }
        v.push(if p.gpu { format!("Networks run on: GPU ({})", self.gpu_runtime.join(", ")) } else { "Networks run on: CPU".into() });
        v.push(format!("Text-reading models: {}", p.ocr_models));
        v.push(if p.train.possible {
            format!("Part detector training: yes - {TRAINED}, batch {}, {}", p.train.batch, p.train.why)
        } else {
            format!("Part detector training: no - {}", p.train.why)
        });
        v.extend(p.warnings.iter().map(|w| format!("Note: {w}")));
        v.join("\n")
    }
}
impl Plan {
    pub fn json(&self) -> Value {
        let t = &self.train;
        json!({"device": if self.gpu { "GPU" } else { "CPU" }, "ocr_models": self.ocr_models, "parallel_jobs": self.parallel_jobs,
               "train": {"possible": t.possible, "why": if t.possible || !t.why.is_empty() { t.why.as_str() } else { "" },
                         "model": t.possible.then_some(TRAINED), "batch": t.batch, "imgsz": 640},
               "warnings": self.warnings})
    }
}
/// This PC, looked at once. The first caller says what the runtime has.
pub fn current(gpu_runtime: impl FnOnce() -> Vec<String>) -> &'static (Profile, Plan) {
    static P: OnceLock<(Profile, Plan)> = OnceLock::new();
    P.get_or_init(|| {
        let p = detect(gpu_runtime());
        let plan = p.plan();
        (p, plan)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_from_both_lists() {
        let mut v = from_smi("NVIDIA GeForce RTX 5060, 8151, 591.44\nbroken line\n");
        assert_eq!(v, [Gpu { name: "NVIDIA GeForce RTX 5060".into(), vendor: "NVIDIA".into(), vram_gb: 8.0, driver: "591.44".into() }]);
        from_registry(r#"[{"name":"NVIDIA GeForce RTX 5060","mem":8547991552},{"name":"Intel(R) UHD Graphics 770","mem":null},
                          {"name":"Microsoft Basic Display Adapter","mem":0},{"name":"AMD Radeon RX 7600","mem":8573157376}]"#, &mut v);
        let all: Vec<_> = v.iter().map(|g| (g.vendor.as_str(), g.vram_gb)).collect();
        assert_eq!(all, [("NVIDIA", 8.0), ("Intel", 0.0), ("AMD", 8.0)]);
        from_registry(r#"{"name":"One card alone","mem":2147483648}"#, &mut v);
        assert_eq!((v[3].vendor.as_str(), v[3].vram_gb), ("other", 2.0));
    }
    #[test]
    fn this_computer_is_described() {
        let p = detect(vec![]);
        assert!(p.cores > 0 && p.memory_gb > 0.5);
        assert!(p.describe().starts_with("Processor: "));
        assert!(crate::free_space(&std::env::temp_dir()).unwrap() > 0);
    }
}
