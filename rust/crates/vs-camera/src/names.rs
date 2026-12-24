//! Which ordinary camera has a number now. Windows numbers them anew when one
//! is pulled out.
#[cfg(not(windows))]
pub fn video_name(_index: usize) -> Option<String> {
    None
}
/// The device path of the camera DirectShow lists at this place, the order
/// OpenCV opens them by. Asked on a thread of its own: the caller's COM stays
/// as it is.
#[cfg(windows)]
pub fn video_name(index: usize) -> Option<String> {
    std::thread::spawn(move || {
        use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};
        // SAFETY: ended below on this same thread, after everything of COM is let go of
        unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok().ok()?;
        let name = path_of(index).ok().flatten();
        // SAFETY: the one of above
        unsafe { CoUninitialize() };
        name
    }).join().ok()?
}
#[cfg(windows)]
fn path_of(index: usize) -> windows::core::Result<Option<String>> {
    use windows::Win32::Media::DirectShow::ICreateDevEnum;
    use windows::Win32::Media::MediaFoundation::{CLSID_SystemDeviceEnum, CLSID_VideoInputDeviceCategory};
    use windows::Win32::System::Com::{CoCreateInstance, CoTaskMemFree, CreateBindCtx, CLSCTX_INPROC_SERVER};
    // SAFETY: COM is started on this thread; every pointer given is to a local
    // that outlives the call, and the text is freed once, after it was copied
    unsafe {
        let all: ICreateDevEnum = CoCreateInstance(&CLSID_SystemDeviceEnum, None, CLSCTX_INPROC_SERVER)?;
        let mut cameras = None;
        all.CreateClassEnumerator(&CLSID_VideoInputDeviceCategory, &mut cameras, 0)?;
        let Some(cameras) = cameras else { return Ok(None) }; // there is none
        if index > 0 {
            let _ = cameras.Skip(index as u32);
        }
        let mut one = [None];
        let _ = cameras.Next(&mut one, None);
        let Some(camera) = one[0].take() else { return Ok(None) };
        let text = camera.GetDisplayName(&CreateBindCtx(0)?, None)?;
        let name = text.to_string().ok();
        CoTaskMemFree(Some(text.0 as _));
        Ok(name)
    }
}
