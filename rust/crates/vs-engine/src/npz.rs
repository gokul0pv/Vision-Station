//! numpy's .npz files, as the trained models of both apps are kept: a zip of
//! arrays, each a short text header and the numbers.
use crate::py::{PyErr, PyResult};
use half::f16;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub enum Data {
    F16(Vec<f16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    Text(String),
}
#[derive(Debug, Clone)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}
pub struct Npz(Vec<(String, Array)>);

fn bad(e: impl std::fmt::Display) -> PyErr {
    PyErr::value(format!("not a trained model: {e}"))
}
fn many<const N: usize, T>(b: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
    b.chunks_exact(N).map(|c| f(c.try_into().expect("N bytes"))).collect()
}
fn parse(b: &[u8]) -> Option<Array> {
    if !b.starts_with(b"\x93NUMPY") {
        return None;
    }
    let (n, at) = if b[6] == 1 {
        (u16::from_le_bytes(b.get(8..10)?.try_into().ok()?) as usize, 10)
    } else {
        (u32::from_le_bytes(b.get(8..12)?.try_into().ok()?) as usize, 12)
    };
    let head = std::str::from_utf8(b.get(at..at + n)?).ok()?;
    let after = |k: &str| head.split_once(k).map(|h| h.1);
    let descr = after("'descr': '")?.split('\'').next()?;
    if after("'fortran_order': ")?.starts_with("True") {
        return None;
    }
    let shape: Vec<usize> = after("'shape': (")?.split(')').next()?.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    let count = shape.iter().product::<usize>();
    let d = &b[at + n..];
    let data = match descr {
        "<f2" => Data::F16(many(d, f16::from_le_bytes)),
        "<f4" => Data::F32(many(d, f32::from_le_bytes)),
        "<f8" => Data::F64(many(d, f64::from_le_bytes)),
        "<i8" => Data::I64(many(d, i64::from_le_bytes)),
        "<i4" => Data::I64(many(d, |v| i32::from_le_bytes(v) as i64)),
        t if t.starts_with("<U") => {
            let s: String = many(d, u32::from_le_bytes).into_iter().filter(|c| *c != 0).filter_map(char::from_u32).collect();
            return Some(Array { shape, data: Data::Text(s) });
        }
        _ => return None,
    };
    let has = match &data {
        Data::F16(v) => v.len(),
        Data::F32(v) => v.len(),
        Data::F64(v) => v.len(),
        Data::I64(v) => v.len(),
        Data::Text(_) => count,
    };
    (has == count).then_some(Array { shape, data })
}
impl Array {
    pub fn f32s(&self) -> Vec<f32> {
        match &self.data {
            Data::F16(v) => v.iter().map(|v| v.to_f32()).collect(),
            Data::F32(v) => v.clone(),
            Data::F64(v) => v.iter().map(|v| *v as f32).collect(),
            Data::I64(v) => v.iter().map(|v| *v as f32).collect(),
            Data::Text(_) => vec![],
        }
    }
    pub fn f64s(&self) -> Vec<f64> {
        match &self.data {
            Data::F64(v) => v.clone(),
            Data::I64(v) => v.iter().map(|v| *v as f64).collect(),
            _ => self.f32s().into_iter().map(f64::from).collect(),
        }
    }
    fn bytes(&self) -> Vec<u8> {
        let (descr, body): (String, Vec<u8>) = match &self.data {
            Data::F16(v) => ("<f2".into(), v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            Data::F32(v) => ("<f4".into(), v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            Data::F64(v) => ("<f8".into(), v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            Data::I64(v) => ("<i8".into(), v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            Data::Text(s) => (format!("<U{}", s.chars().count()), s.chars().flat_map(|c| (c as u32).to_le_bytes()).collect()),
        };
        let shape = match self.shape[..] {
            [] => "()".into(),
            [n] => format!("({n},)"),
            _ => format!("({})", self.shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
        };
        let mut head = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + head.len() + 1) % 64 != 0 {
            head.push(' ');
        }
        head.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((head.len() as u16).to_le_bytes());
        out.extend(head.as_bytes());
        out.extend(body);
        out
    }
}
impl Npz {
    pub fn read(path: &Path) -> PyResult<Npz> {
        let f = std::fs::File::open(path).map_err(bad)?;
        let mut z = zip::ZipArchive::new(f).map_err(bad)?;
        let mut v = vec![];
        for i in 0..z.len() {
            let mut e = z.by_index(i).map_err(bad)?;
            let name = e.name().trim_end_matches(".npy").to_string();
            let mut b = vec![];
            e.read_to_end(&mut b).map_err(bad)?;
            v.push((name.clone(), parse(&b).ok_or_else(|| bad(name))?));
        }
        Ok(Npz(v))
    }
    pub fn find(&self, k: &str) -> Option<&Array> {
        self.0.iter().find(|a| a.0 == k).map(|a| &a.1)
    }
    pub fn get(&self, k: &str) -> PyResult<&Array> {
        self.find(k).ok_or_else(|| PyErr::new("KeyError", format!("'{k} is not a file in the archive'")))
    }
    pub fn number(&self, k: &str) -> PyResult<f64> {
        self.get(k)?.f64s().first().copied().ok_or_else(|| bad(k))
    }
    /// Written whole beside the old file, then put in its place: a training
    /// stopped half way leaves the old model.
    pub fn write(path: &Path, arrays: &[(&str, Array)]) -> PyResult<()> {
        let io = |e: std::io::Error| PyErr::new("OSError", e.to_string());
        let part = path.with_extension("npz.part");
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(io)?;
        }
        let mut z = zip::ZipWriter::new(std::fs::File::create(&part).map_err(io)?);
        let o = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated).large_file(true);
        for (k, a) in arrays {
            z.start_file(format!("{k}.npy"), o).map_err(bad)?;
            z.write_all(&a.bytes()).map_err(io)?;
        }
        z.finish().map_err(bad)?.sync_all().map_err(io)?;
        std::fs::rename(&part, path).map_err(io)
    }
}
pub fn scalar(v: f64) -> Array {
    Array { shape: vec![], data: Data::F64(vec![v]) }
}
