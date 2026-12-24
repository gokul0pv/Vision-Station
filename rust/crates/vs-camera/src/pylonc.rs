//! Basler cameras through Pylon's C library, which is looked for when the
//! program runs: nothing of Basler's is needed to build it.
//!
//! Signatures, constants and the order of the calls are from Basler's own
//! headers (tools/pylonc_stub.py compares: pylon 6, 8 and 11 agree), their C
//! programmer's guide and sample OverlappedGrab.c. Pylon 5 has another grab
//! result and lacks functions named here, so loading it fails with a reason.
use crate::device::Said;
use crate::{Device, DeviceInfo, Grab, Nodes, Value, Which};
use libloading::Library;
use std::collections::HashSet;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use vs_cv::Mat;

type H = *mut c_void;
type R = std::ffi::c_long; // GENAPIC_RESULT, an HRESULT: 0 = done
/// An enum whose values need more than 32 bits signed: `int` for Microsoft's
/// compiler, `long` for the others.
#[cfg(windows)]
type PixelType = i32;
#[cfg(not(windows))]
type PixelType = i64;

const CONTROL_AND_STREAM: c_int = 1 | 2;
const BGR8PACKED: PixelType = 0x0200_0000 | 24 << 16 | 0x15;
const TOP_DOWN: c_int = 0;
const GRABBED: c_int = 2;
// EGenApiNodeType
const INTEGER: c_int = 0;
const BOOLEAN: c_int = 1;
const FLOAT: c_int = 2;
const STRING: c_int = 4;
const ENUMERATION: c_int = 5;
/// As many as Pylon's own InstantCamera uses.
const BUFFERS: usize = 10;

/// PylonGrabResult_t
#[repr(C)]
#[derive(Clone, Copy)]
struct GrabResult {
    context: *const c_void,
    buffer: H,
    data: *const c_void,
    status: c_int,
    payload_type: c_int,
    pixel_type: PixelType,
    time_stamp: u64,
    size_x: c_int,
    size_y: c_int,
    offset_x: c_int,
    offset_y: c_int,
    padding_x: c_int,
    padding_y: c_int,
    payload_size: u64,
    error_code: u32,
    block_id: u64,
}

macro_rules! api {
    ($($name:ident($($t:ty),*);)*) => {
        /// The functions, by Basler's names. They stay valid with `_lib`.
        #[allow(non_snake_case)]
        struct Api { _lib: Library, $($name: unsafe extern "system" fn($($t),*) -> R),* }
        #[allow(non_snake_case)]
        impl Api {
            /// # Safety
            /// `lib` is Pylon's C library: these names have these signatures.
            unsafe fn of(lib: Library) -> Said<Api> {
                $( let $name = *unsafe { lib.get::<unsafe extern "system" fn($($t),*) -> R>(concat!(stringify!($name), "\0").as_bytes()) }
                    .map_err(|_| concat!("it has no ", stringify!($name), "; pylon 6.1 or newer is needed").to_string())?; )*
                Ok(Api { _lib: lib, $($name),* })
            }
        }
    };
}
type Text = *const c_char;
type Buf = *mut c_char;
type RemovalCallback = extern "system" fn(H);
api! {
    PylonInitialize();
    PylonEnumerateDevices(*mut usize);
    PylonGigEAnnounceRemoteDevice(Text);
    PylonGetDeviceInfoHandle(usize, *mut H);
    PylonDeviceGetDeviceInfoHandle(H, *mut H);
    PylonDeviceInfoGetPropertyValueByName(H, Text, Buf, *mut usize);
    PylonCreateDeviceByIndex(usize, *mut H);
    PylonDestroyDevice(H);
    PylonDeviceOpen(H, c_int);
    PylonDeviceClose(H);
    PylonDeviceGetNodeMap(H, *mut H);
    PylonDeviceGetTLNodeMap(H, *mut H);
    PylonDeviceRegisterRemovalCallback(H, RemovalCallback, *mut H);
    PylonDeviceDeregisterRemovalCallback(H, H);
    PylonDeviceExecuteCommandFeature(H, Text);
    PylonDeviceGetNumStreamGrabberChannels(H, *mut usize);
    PylonDeviceGetStreamGrabber(H, usize, *mut H);
    PylonStreamGrabberOpen(H);
    PylonStreamGrabberClose(H);
    PylonStreamGrabberGetNodeMap(H, *mut H);
    PylonStreamGrabberGetWaitObject(H, *mut H);
    PylonStreamGrabberGetPayloadSize(H, H, *mut usize);
    PylonStreamGrabberSetMaxNumBuffer(H, usize);
    PylonStreamGrabberSetMaxBufferSize(H, usize);
    PylonStreamGrabberPrepareGrab(H);
    PylonStreamGrabberRegisterBuffer(H, *mut c_void, usize, *mut H);
    PylonStreamGrabberDeregisterBuffer(H, H);
    PylonStreamGrabberQueueBuffer(H, H, *const c_void);
    PylonStreamGrabberStartStreamingIfMandatory(H);
    PylonStreamGrabberStopStreamingIfMandatory(H);
    PylonStreamGrabberFlushBuffersToOutput(H);
    PylonStreamGrabberFinishGrab(H);
    PylonStreamGrabberRetrieveResult(H, *mut GrabResult, *mut u8);
    PylonWaitObjectWait(H, u32, *mut u8);
    PylonImageFormatConverterCreate(*mut H);
    PylonImageFormatConverterDestroy(H);
    PylonImageFormatConverterGetNodeMap(H, *mut H);
    PylonImageFormatConverterSetOutputPixelFormat(H, PixelType);
    PylonImageFormatConverterConvert(H, *mut c_void, usize, *const c_void, usize, PixelType, u32, u32, usize, c_int);
    GenApiGetLastErrorMessage(Buf, *mut usize);
    GenApiGetLastErrorDetail(Buf, *mut usize);
    GenApiNodeMapGetNode(H, Text, *mut H);
    GenApiNodeGetType(H, *mut c_int);
    GenApiNodeIsReadable(H, *mut u8);
    GenApiNodeIsWritable(H, *mut u8);
    GenApiNodeIsAvailable(H, *mut u8);
    GenApiNodeToString(H, Buf, *mut usize);
    GenApiNodeFromString(H, Text);
    GenApiIntegerSetValue(H, i64);
    GenApiIntegerGetValue(H, *mut i64);
    GenApiIntegerGetMin(H, *mut i64);
    GenApiIntegerGetMax(H, *mut i64);
    GenApiIntegerGetInc(H, *mut i64);
    GenApiBooleanSetValue(H, bool);
    GenApiBooleanGetValue(H, *mut u8);
    GenApiFloatSetValue(H, f64);
    GenApiFloatGetValue(H, *mut f64);
    GenApiFloatGetMin(H, *mut f64);
    GenApiFloatGetMax(H, *mut f64);
    GenApiCommandExecute(H);
    GenApiEnumerationGetNumEntries(H, *mut usize);
    GenApiEnumerationGetEntryByIndex(H, usize, *mut H);
    GenApiEnumerationEntryGetSymbolic(H, Buf, *mut usize);
}

/// Devices whose camera is gone. Pylon tells it on a thread of its own.
static REMOVED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
extern "system" fn was_removed(dev: H) {
    REMOVED.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_default().insert(dev as usize);
}

fn c(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

pub(crate) struct Pylon {
    api: Api,
    /// The list of devices is Pylon's own, one for the process: found and
    /// created from it in one go.
    list: Mutex<()>,
}

// SAFETY (every `unsafe` below): handles come from Pylon and are used until
// they are closed, by one thread at a time (`Device` is used so); out-pointers
// are to locals of the type the header names; texts end in a zero and buffers
// go with their own length.
impl Pylon {
    /// The newest library found, or why there is none.
    pub(crate) fn load() -> Said<Arc<Pylon>> {
        let mut why = None;
        for p in candidates() {
            match Self::load_from(&p) {
                Ok(p) => return Ok(Arc::new(p)),
                Err(e) => _ = why.get_or_insert(format!("{}: {e}", p.display())),
            }
        }
        Err(why.unwrap_or("pylon is not installed (PylonC_v*.dll was not found)".into()))
    }
    fn load_from(p: &Path) -> Said<Pylon> {
        // What it needs lies beside it: that folder is searched first, so that
        // another version's libraries on the PATH are not taken instead.
        #[cfg(windows)]
        let lib = unsafe { libloading::os::windows::Library::load_with_flags(p, libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH) }.map(Library::from);
        #[cfg(not(windows))]
        let lib = unsafe { Library::new(p) };
        let api = unsafe { Api::of(lib.map_err(|e| e.to_string())?)? };
        let me = Pylon { api, list: Mutex::new(()) };
        me.ok(unsafe { (me.api.PylonInitialize)() })?;
        Ok(me)
    }
    fn text(&self, f: impl Fn(Buf, *mut usize) -> R) -> Option<String> {
        let mut b = vec![0u8; 2048];
        let mut n = b.len();
        if f(b.as_mut_ptr().cast(), &mut n) != 0 {
            // too long for it: `n` is now what it needs
            if n <= b.len() || n > 1 << 24 {
                return None;
            }
            b = vec![0u8; n];
            if f(b.as_mut_ptr().cast(), &mut n) != 0 {
                return None;
            }
        }
        CStr::from_bytes_until_nul(&b).ok().map(|s| s.to_string_lossy().into_owned())
    }
    /// The words for a call that failed; asked for right after it.
    fn ok(&self, r: R) -> Said<()> {
        if r == 0 {
            return Ok(());
        }
        let detail = self.text(|b, n| unsafe { (self.api.GenApiGetLastErrorDetail)(b, n) }).unwrap_or_default();
        let short = self.text(|b, n| unsafe { (self.api.GenApiGetLastErrorMessage)(b, n) }).unwrap_or_default();
        let one = |t: String| t.split_whitespace().collect::<Vec<_>>().join(" ");
        Err(match (one(detail), one(short)) {
            (d, _) if !d.is_empty() => d,
            (_, s) if !s.is_empty() => s,
            _ => format!("pylon error 0x{r:08X}"),
        })
    }
    fn out<T: Default>(&self, f: impl FnOnce(*mut T) -> R) -> Said<T> {
        let mut v = T::default();
        self.ok(f(&mut v)).map(|_| v)
    }
    fn handle(&self, f: impl FnOnce(*mut H) -> R) -> Said<H> {
        let mut h: H = null_mut();
        self.ok(f(&mut h))?;
        if h.is_null() { Err("pylon gave no handle".into()) } else { Ok(h) }
    }
    fn yes(&self, f: impl FnOnce(*mut u8) -> R) -> bool {
        let mut v = 0u8;
        f(&mut v) == 0 && v != 0
    }

    fn info(&self, h: H) -> DeviceInfo {
        let get = |k: &str| {
            let k = c(k);
            self.text(|b, n| unsafe { (self.api.PylonDeviceInfoGetPropertyValueByName)(h, k.as_ptr(), b, n) }).unwrap_or_default()
        };
        DeviceInfo { vendor: get("VendorName"), model: get("ModelName"), serial: get("SerialNumber"), ip: get("IpAddress"), class: get("DeviceClass"), name: get("UserDefinedName") }
    }
    fn found(&self) -> Said<Vec<DeviceInfo>> {
        let n: usize = self.out(|n| unsafe { (self.api.PylonEnumerateDevices)(n) })?;
        (0..n).map(|i| Ok(self.info(self.handle(|h| unsafe { (self.api.PylonGetDeviceInfoHandle)(i, h) })?))).collect()
    }
    pub(crate) fn devices(&self) -> Said<Vec<DeviceInfo>> {
        let _one = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        self.found()
    }
    pub(crate) fn create(self: &Arc<Self>, which: &Which) -> Said<Box<dyn Device>> {
        let _one = self.list.lock().unwrap_or_else(PoisonError::into_inner);
        let mut why = "No device is available or no device contains the provided device info properties.".to_string();
        if let Which::Ip(ip) = which {
            // asked directly, not by broadcast; from then on it is listed (one
            // that discovery finds is, whatever is said here)
            let ip = c(ip);
            if let Err(e) = self.ok(unsafe { (self.api.PylonGigEAnnounceRemoteDevice)(ip.as_ptr()) }) {
                why = e;
            }
        }
        let all = self.found()?;
        let at = match which {
            Which::Listed(i) => Some(*i).filter(|i| *i < all.len()),
            Which::Ip(t) => all.iter().position(|d| d.ip == *t),
            Which::Serial(t) => all.iter().position(|d| d.serial == *t),
            Which::Name(t) => all.iter().position(|d| d.name == *t),
        }.ok_or(why)?;
        let dev = self.handle(|h| unsafe { (self.api.PylonCreateDeviceByIndex)(at, h) })?;
        let info = self.handle(|h| unsafe { (self.api.PylonDeviceGetDeviceInfoHandle)(dev, h) }).map_or_else(|_| all[at].clone(), |h| self.info(h));
        Ok(Box::new(Camera { p: self.clone(), dev, info, nodes: null_mut(), transport: null_mut(), stream: null_mut(), wait: null_mut(),
            converter: null_mut(), callback: null_mut(), open: false, grabbing: false, buffers: vec![] }))
    }

    // -- one node --------------------------------------------------------------
    fn node(&self, map: H, name: &str) -> Option<H> {
        if map.is_null() {
            return None;
        }
        let name = c(name);
        let mut h: H = null_mut();
        (unsafe { (self.api.GenApiNodeMapGetNode)(map, name.as_ptr(), &mut h) } == 0 && !h.is_null()).then_some(h)
    }
    fn kind(&self, n: H) -> Said<c_int> {
        self.out(|t| unsafe { (self.api.GenApiNodeGetType)(n, t) })
    }
    fn get(&self, n: H) -> Said<Value> {
        let a = &self.api;
        Ok(match self.kind(n)? {
            INTEGER => Value::Int(self.out(|v| unsafe { (a.GenApiIntegerGetValue)(n, v) })?),
            FLOAT => Value::Float(self.out(|v| unsafe { (a.GenApiFloatGetValue)(n, v) })?),
            BOOLEAN => Value::Bool(self.out::<u8>(|v| unsafe { (a.GenApiBooleanGetValue)(n, v) })? != 0),
            STRING | ENUMERATION => {
                let mut len = 0;
                self.ok(unsafe { (a.GenApiNodeToString)(n, null_mut(), &mut len) })?;
                Value::Text(self.text(|b, len| unsafe { (a.GenApiNodeToString)(n, b, len) }).ok_or("the value could not be read")?)
            }
            _ => return Err("the setting has no value".into()),
        })
    }
    fn set(&self, n: H, v: &Value) -> Said<()> {
        let a = &self.api;
        let r = match (self.kind(n)?, v) {
            (INTEGER, Value::Int(v)) => unsafe { (a.GenApiIntegerSetValue)(n, *v) },
            (FLOAT, Value::Float(v)) => unsafe { (a.GenApiFloatSetValue)(n, *v) },
            (FLOAT, Value::Int(v)) => unsafe { (a.GenApiFloatSetValue)(n, *v as f64) },
            (BOOLEAN, Value::Bool(v)) => unsafe { (a.GenApiBooleanSetValue)(n, *v) },
            (STRING | ENUMERATION, Value::Text(t)) => {
                let t = c(t);
                unsafe { (a.GenApiNodeFromString)(n, t.as_ptr()) }
            }
            _ => return Err(format!("{v:?} is of the wrong kind for this setting")),
        };
        self.ok(r)
    }
    fn options(&self, n: H) -> Said<Vec<String>> {
        let a = &self.api;
        if self.kind(n)? != ENUMERATION {
            return Ok(vec![]);
        }
        let count: usize = self.out(|v| unsafe { (a.GenApiEnumerationGetNumEntries)(n, v) })?;
        let entries = (0..count).filter_map(|i| self.handle(|h| unsafe { (a.GenApiEnumerationGetEntryByIndex)(n, i, h) }).ok());
        Ok(entries.filter(|e| self.yes(|v| unsafe { (a.GenApiNodeIsAvailable)(*e, v) }))
            .filter_map(|e| self.text(|b, len| unsafe { (a.GenApiEnumerationEntryGetSymbolic)(e, b, len) })).collect())
    }
}

/// Where Pylon's C library may be, the best first: named by VS_PYLONC, beside
/// this program, where Pylon's installer puts it, on the PATH.
fn candidates() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = vec![];
    if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        dirs.extend([d.clone(), d.join("pylon")]);
    }
    if cfg!(windows) {
        for root in ["ProgramFiles", "ProgramW6432"].iter().filter_map(std::env::var_os) {
            let mut v: Vec<PathBuf> = std::fs::read_dir(Path::new(&root).join("Basler")).into_iter().flatten().flatten()
                .filter(|e| e.file_name().to_string_lossy().to_lowercase().starts_with("pylon")).map(|e| e.path().join("Runtime").join("x64")).collect();
            v.sort_by_key(|d| std::cmp::Reverse(libraries(d).first().map(|l| version(l))));
            dirs.extend(v);
        }
    } else {
        dirs.push("/opt/pylon/lib".into());
    }
    dirs.extend(std::env::var_os("PATH").iter().flat_map(std::env::split_paths));
    let mut seen = HashSet::new();
    let named = std::env::var_os("VS_PYLONC").filter(|p| !p.is_empty()).map(PathBuf::from);
    named.into_iter().chain(dirs.iter().flat_map(|d| libraries(d))).filter(|p| seen.insert(p.clone())).collect()
}
/// PylonC_v11.dll, PylonC_v7_1.dll... in a folder, the newest first.
fn libraries(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| {
        let n = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        if cfg!(windows) { n.starts_with("pylonc_v") && n.ends_with(".dll") } else { n == "libpylonc.so" || n == "libpylonc.dylib" }
    }).collect();
    v.sort_by_key(|p| std::cmp::Reverse(version(p)));
    v
}
fn version(p: &Path) -> Vec<u32> {
    let n = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    n.split(|c: char| !c.is_ascii_digit()).filter_map(|d| d.parse().ok()).collect()
}

struct Camera {
    p: Arc<Pylon>,
    dev: H,
    info: DeviceInfo,
    nodes: H,
    transport: H,
    stream: H,
    wait: H,
    converter: H,
    callback: H,
    open: bool,
    grabbing: bool,
    /// Pylon writes into these until they are taken back from it.
    buffers: Vec<(H, Vec<u8>)>,
}
// SAFETY: Pylon's handles may be used from any thread, one at a time.
unsafe impl Send for Camera {}

impl Camera {
    fn at(&self, of: Nodes, name: &str) -> Said<H> {
        let map = if of == Nodes::Camera { self.nodes } else { self.transport };
        self.p.node(map, name).ok_or_else(|| format!("Node {name} not found"))
    }
    /// What Pylon's InstantCamera does when it opens (its header
    /// AcquireContinuousConfiguration.h): free running, nothing compressed.
    fn free_running(&self) -> Said<()> {
        let p = &self.p;
        let writable = |n: &str| p.node(self.nodes, n).filter(|h| p.yes(|v| unsafe { (p.api.GenApiNodeIsWritable)(*h, v) }));
        let off = |n: &str| if let Some(h) = writable(n) { _ = p.set(h, &"Off".into()) };
        if let Some(sel) = writable("TriggerSelector") {
            let was = p.get(sel)?;
            for o in p.options(sel)? {
                p.set(sel, &o.into())?;
                off("TriggerMode");
            }
            p.set(sel, &was)?;
        }
        off("ImageCompressionMode");
        off("GenDCStreamingMode");
        let mode = p.node(self.nodes, "AcquisitionMode").ok_or("the camera has no AcquisitionMode")?;
        p.set(mode, &"Continuous".into())
    }
    fn set_up(&mut self) -> Said<()> {
        let (p, dev) = (self.p.clone(), self.dev);
        let a = &p.api;
        self.nodes = p.handle(|h| unsafe { (a.PylonDeviceGetNodeMap)(dev, h) })?;
        self.transport = p.handle(|h| unsafe { (a.PylonDeviceGetTLNodeMap)(dev, h) }).unwrap_or(null_mut());
        self.callback = p.handle(|h| unsafe { (a.PylonDeviceRegisterRemovalCallback)(dev, was_removed, h) }).unwrap_or(null_mut());
        if p.out::<usize>(|n| unsafe { (a.PylonDeviceGetNumStreamGrabberChannels)(dev, n) })? < 1 {
            return Err("The transport layer doesn't support image streams".into());
        }
        let stream = p.handle(|h| unsafe { (a.PylonDeviceGetStreamGrabber)(dev, 0, h) })?;
        p.ok(unsafe { (a.PylonStreamGrabberOpen)(stream) })?;
        self.stream = stream;
        self.wait = p.handle(|h| unsafe { (a.PylonStreamGrabberGetWaitObject)(stream, h) })?;
        self.free_running()?;
        // the largest packet the network takes, where the driver can try it
        if let Ok(map) = p.handle(|h| unsafe { (a.PylonStreamGrabberGetNodeMap)(stream, h) }) {
            if let Some(n) = p.node(map, "ProbePacketSize").filter(|n| p.yes(|v| unsafe { (a.GenApiNodeIsWritable)(*n, v) })) {
                unsafe { (a.GenApiCommandExecute)(n) };
            }
        }
        self.converter = p.handle(|h| unsafe { (a.PylonImageFormatConverterCreate)(h) })?;
        p.ok(unsafe { (a.PylonImageFormatConverterSetOutputPixelFormat)(self.converter, BGR8PACKED) })?;
        if let Ok(map) = p.handle(|h| unsafe { (a.PylonImageFormatConverterGetNodeMap)(self.converter, h) }) {
            if let Some(n) = p.node(map, "OutputBitAlignment") {
                let _ = p.set(n, &"MsbAligned".into());
            }
        }
        Ok(())
    }
    fn begin(&mut self) -> Said<()> {
        let (p, s) = (self.p.clone(), self.stream);
        let a = &p.api;
        let size: usize = p.out(|n| unsafe { (a.PylonStreamGrabberGetPayloadSize)(self.dev, s, n) })?;
        p.ok(unsafe { (a.PylonStreamGrabberSetMaxNumBuffer)(s, BUFFERS) })?;
        p.ok(unsafe { (a.PylonStreamGrabberSetMaxBufferSize)(s, size) })?;
        p.ok(unsafe { (a.PylonStreamGrabberPrepareGrab)(s) })?;
        for _ in 0..BUFFERS {
            let mut b = vec![0u8; size];
            let h = p.handle(|h| unsafe { (a.PylonStreamGrabberRegisterBuffer)(s, b.as_mut_ptr().cast(), size, h) })?;
            self.buffers.push((h, b));
            self.give_back(h)?;
        }
        p.ok(unsafe { (a.PylonStreamGrabberStartStreamingIfMandatory)(s) })?;
        p.ok(unsafe { (a.PylonDeviceExecuteCommandFeature)(self.dev, c"AcquisitionStart".as_ptr()) })
    }
    fn give_back(&self, buffer: H) -> Said<()> {
        self.p.ok(unsafe { (self.p.api.PylonStreamGrabberQueueBuffer)(self.stream, buffer, null_mut()) })
    }
    fn next(&self) -> Said<Option<GrabResult>> {
        // SAFETY: numbers and pointers, for which zeros are valid
        let mut r: GrabResult = unsafe { std::mem::zeroed() };
        let mut ready = 0u8;
        self.p.ok(unsafe { (self.p.api.PylonStreamGrabberRetrieveResult)(self.stream, &mut r, &mut ready) })?;
        Ok((ready != 0).then_some(r))
    }
    /// Each step goes on whether or not the one before worked: with the camera
    /// unplugged some cannot.
    fn end(&mut self) {
        let (a, s) = (&self.p.api, self.stream);
        unsafe {
            (a.PylonDeviceExecuteCommandFeature)(self.dev, c"AcquisitionStop".as_ptr());
            (a.PylonStreamGrabberStopStreamingIfMandatory)(s);
            (a.PylonStreamGrabberFlushBuffersToOutput)(s);
        }
        for _ in 0..=BUFFERS * 2 {
            if !matches!(self.next(), Ok(Some(_))) {
                break;
            }
        }
        for (h, b) in self.buffers.drain(..) {
            if unsafe { (a.PylonStreamGrabberDeregisterBuffer)(s, h) } != 0 {
                std::mem::forget(b); // it may still be written to
            }
        }
        unsafe { (a.PylonStreamGrabberFinishGrab)(s) };
        self.grabbing = false;
    }
    fn picture(&self, r: &GrabResult) -> Said<Grab> {
        if r.status != GRABBED {
            // the code of a frame with packets missing, in Pylon's words
            return Ok(Grab::Failed(match r.error_code {
                0xE100_0014 => "The buffer was incompletely grabbed".into(),
                e => format!("the camera delivered a frame that failed (error 0x{e:08X})"),
            }));
        }
        let (w, h) = (r.size_x.max(0) as usize, r.size_y.max(0) as usize);
        if w == 0 || h == 0 {
            return Ok(Grab::Failed("the camera delivered an empty frame".into()));
        }
        let mut out = vec![0u8; w * h * 3];
        self.p.ok(unsafe {
            (self.p.api.PylonImageFormatConverterConvert)(self.converter, out.as_mut_ptr().cast(), out.len(), r.data, r.payload_size as usize,
                r.pixel_type, w as u32, h as u32, r.padding_x.max(0) as usize, TOP_DOWN)
        })?;
        Ok(Grab::Frame(Mat::from_slice(h, w, 3, &out)))
    }
}

impl Device for Camera {
    fn open(&mut self) -> Said<()> {
        self.p.ok(unsafe { (self.p.api.PylonDeviceOpen)(self.dev, CONTROL_AND_STREAM) })?;
        self.open = true;
        self.set_up().inspect_err(|_| self.close())
    }
    fn is_open(&self) -> bool {
        self.open
    }
    fn close(&mut self) {
        if !self.open {
            return;
        }
        if self.grabbing {
            self.end();
        }
        let a = &self.p.api;
        unsafe {
            if !self.converter.is_null() {
                (a.PylonImageFormatConverterDestroy)(self.converter);
            }
            if !self.stream.is_null() {
                (a.PylonStreamGrabberClose)(self.stream);
            }
            if !self.callback.is_null() {
                (a.PylonDeviceDeregisterRemovalCallback)(self.dev, self.callback);
            }
            (a.PylonDeviceClose)(self.dev);
        }
        (self.nodes, self.transport, self.stream, self.wait) = (null_mut(), null_mut(), null_mut(), null_mut());
        (self.converter, self.callback, self.open) = (null_mut(), null_mut(), false);
    }
    fn destroy(&mut self) {
        self.close();
        if !self.dev.is_null() {
            unsafe { (self.p.api.PylonDestroyDevice)(self.dev) };
            // a new device may get the same handle
            if let Some(r) = REMOVED.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
                r.remove(&(self.dev as usize));
            }
            self.dev = null_mut();
        }
    }
    fn info(&self) -> DeviceInfo {
        self.info.clone()
    }
    fn has(&self, of: Nodes, name: &str) -> bool {
        self.at(of, name).is_ok()
    }
    fn writable(&self, of: Nodes, name: &str) -> bool {
        self.at(of, name).is_ok_and(|n| self.p.yes(|v| unsafe { (self.p.api.GenApiNodeIsWritable)(n, v) }))
    }
    fn readable(&self, of: Nodes, name: &str) -> bool {
        self.at(of, name).is_ok_and(|n| self.p.yes(|v| unsafe { (self.p.api.GenApiNodeIsReadable)(n, v) }))
    }
    fn get(&self, of: Nodes, name: &str) -> Said<Value> {
        self.p.get(self.at(of, name)?)
    }
    fn set(&mut self, of: Nodes, name: &str, v: Value) -> Said<()> {
        self.p.set(self.at(of, name)?, &v)
    }
    fn min(&self, of: Nodes, name: &str) -> Said<Value> {
        let (n, p) = (self.at(of, name)?, &self.p);
        match p.kind(n)? {
            INTEGER => p.out(|v| unsafe { (p.api.GenApiIntegerGetMin)(n, v) }).map(Value::Int),
            FLOAT => p.out(|v| unsafe { (p.api.GenApiFloatGetMin)(n, v) }).map(Value::Float),
            _ => Err(format!("{name} has no minimum")),
        }
    }
    fn max(&self, of: Nodes, name: &str) -> Said<Value> {
        let (n, p) = (self.at(of, name)?, &self.p);
        match p.kind(n)? {
            INTEGER => p.out(|v| unsafe { (p.api.GenApiIntegerGetMax)(n, v) }).map(Value::Int),
            FLOAT => p.out(|v| unsafe { (p.api.GenApiFloatGetMax)(n, v) }).map(Value::Float),
            _ => Err(format!("{name} has no maximum")),
        }
    }
    fn step(&self, of: Nodes, name: &str) -> Said<i64> {
        let n = self.at(of, name)?;
        self.p.out(|v| unsafe { (self.p.api.GenApiIntegerGetInc)(n, v) })
    }
    fn options(&self, of: Nodes, name: &str) -> Vec<String> {
        self.at(of, name).and_then(|n| self.p.options(n)).unwrap_or_default()
    }
    fn start_grabbing(&mut self) -> Said<()> {
        if self.stream.is_null() {
            return Err("the camera is closed".into());
        }
        if !self.grabbing {
            self.begin().inspect_err(|_| self.end())?;
            self.grabbing = true;
        }
        Ok(())
    }
    fn stop_grabbing(&mut self) -> Said<()> {
        if self.grabbing {
            self.end();
        }
        Ok(())
    }
    fn is_grabbing(&self) -> bool {
        self.grabbing && !self.removed()
    }
    fn removed(&self) -> bool {
        REMOVED.lock().unwrap_or_else(PoisonError::into_inner).as_ref().is_some_and(|r| r.contains(&(self.dev as usize)))
    }
    fn retrieve(&mut self, timeout_ms: u32) -> Said<Grab> {
        let end = Instant::now() + Duration::from_millis(timeout_ms.into());
        loop {
            let left = end.saturating_duration_since(Instant::now()).as_millis() as u32;
            let mut ready = 0u8;
            self.p.ok(unsafe { (self.p.api.PylonWaitObjectWait)(self.wait, left, &mut ready) })?;
            if ready == 0 {
                return Ok(Grab::Nothing);
            }
            // only the newest of those that came
            let (mut last, mut came) = (None, 0);
            while let Some(r) = self.next()? {
                came += 1;
                if let Some(old) = last.replace(r) {
                    self.give_back(old.buffer)?;
                }
                if came == BUFFERS {
                    break;
                }
            }
            let Some(r) = last else { continue };
            // All were full: the camera had nowhere to write, and the newest
            // of them is old. The next one is wanted.
            if came == BUFFERS {
                self.give_back(r.buffer)?;
                continue;
            }
            let got = self.picture(&r);
            self.give_back(r.buffer)?;
            return got;
        }
    }
}
impl Drop for Camera {
    fn drop(&mut self) {
        self.destroy();
    }
}

#[cfg(test)]
#[path = "pylonc_test.rs"]
mod tests;
