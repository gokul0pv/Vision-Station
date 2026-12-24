//! Camera pictures for the windows.
use slint::{Image, Rgb8Pixel, Rgba8Pixel, SharedPixelBuffer};

/// Rows of `stride` bytes, blue first. Empty when the bytes do not suffice.
pub fn from_bgr(width: usize, height: usize, stride: usize, bytes: &[u8]) -> Image {
    if width == 0 || height == 0 || stride < width * 3 || bytes.len() < stride * (height - 1) + width * 3 {
        return Image::default();
    }
    let mut buf = SharedPixelBuffer::<Rgb8Pixel>::new(width as u32, height as u32);
    for (to, from) in buf.make_mut_slice().chunks_exact_mut(width).zip(bytes.chunks(stride)) {
        for (p, b) in to.iter_mut().zip(from.chunks_exact(3)) {
            *p = Rgb8Pixel { r: b[2], g: b[1], b: b[0] };
        }
    }
    Image::from_rgb8(buf)
}

/// One byte per pixel.
pub fn from_grey(width: usize, height: usize, stride: usize, bytes: &[u8]) -> Image {
    if width == 0 || height == 0 || stride < width || bytes.len() < stride * (height - 1) + width {
        return Image::default();
    }
    let mut buf = SharedPixelBuffer::<Rgb8Pixel>::new(width as u32, height as u32);
    for (to, from) in buf.make_mut_slice().chunks_exact_mut(width).zip(bytes.chunks(stride)) {
        for (p, v) in to.iter_mut().zip(from) {
            *p = Rgb8Pixel { r: *v, g: *v, b: *v };
        }
    }
    Image::from_rgb8(buf)
}

/// Red first, with transparency, without gaps between the rows.
pub fn from_rgba(width: usize, height: usize, bytes: &[u8]) -> Image {
    if width == 0 || height == 0 || bytes.len() < width * height * 4 {
        return Image::default();
    }
    Image::from_rgba8(SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&bytes[..width * height * 4], width as u32, height as u32))
}
