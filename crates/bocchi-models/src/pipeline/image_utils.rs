//! Utility for saving a pipeline output tensor as an image file.

use std::path::Path;

use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, BocchiError, Result};

/// Save a `[1, 3, H, W]` tensor (values in `[-1, 1]`) as a PNG or JPEG image.
///
/// The output format is auto-detected from the file extension:
/// `.png` for PNG, `.jpg`/`.jpeg` for JPEG.
///
/// The tensor is expected to be the direct output of the VAE decoder,
/// with values in the `[-1, 1]` range.
pub fn save_tensor_as_image<B: Backend>(
    tensor: &Tensor<B>,
    path: impl AsRef<Path>,
) -> Result<()> {
    let path = path.as_ref();
    let dims = tensor.shape().dims();

    if dims.len() != 4 || dims[0] != 1 || dims[1] != 3 {
        return Err(BocchiError::InvalidShape(format!(
            "Expected tensor shape [1, 3, H, W], got {:?}",
            dims
        )));
    }

    let h = dims[2];
    let w = dims[3];
    let data = tensor.to_vec_f32()?;

    // data is in CHW layout: [R0..RN, G0..GN, B0..BN] where N = H*W
    // Convert to HWC layout: [R0,G0,B0, R1,G1,B1, ...]
    let hw = h * w;
    let mut pixels = Vec::with_capacity(h * w * 3);

    for i in 0..hw {
        for c in 0..3usize {
            let val = data[c * hw + i];
            // Rescale [-1, 1] -> [0, 255]
            let byte = ((val + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0) as u8;
            pixels.push(byte);
        }
    }

    let img = image::RgbImage::from_raw(w as u32, h as u32, pixels).ok_or_else(|| {
        BocchiError::InvalidShape(format!(
            "Failed to create image from tensor with dims {h}x{w}"
        ))
    })?;

    img.save(path).map_err(|e| {
        BocchiError::BackendError(format!("Failed to save image to {}: {e}", path.display()))
    })?;

    Ok(())
}
