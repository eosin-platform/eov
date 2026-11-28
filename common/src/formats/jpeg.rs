//! JPEG decoding for eov's own readers (zune-jpeg, as the OME-TIFF reader
//! uses), so every format decodes JPEG the same way.

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

#[allow(unused_imports)]
pub(crate) use crate::ome_tiff::codec::with_tables;

/// What the three components of a colour JPEG hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JpegColour {
    /// As the JPEG says (JFIF and most files: YCbCr, converted to RGB;
    /// Adobe's transform flag and RGB component ids are honoured).
    Auto,
    /// YCbCr whatever the markers say: converted to RGB.
    YCbCr,
    /// RGB whatever the markers say: not converted.
    Rgb,
}

/// A decoded JPEG: `width` × `height` pixels of `components` interleaved
/// 8-bit samples (1: grey, 3: RGB).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodedJpeg {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub pixels: Vec<u8>,
}

/// Width and height a JPEG's frame header declares.
pub(crate) fn dimensions(data: &[u8]) -> std::result::Result<(u32, u32), String> {
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options());
    decoder
        .decode_headers()
        .map_err(|error| format!("JPEG: {error:?}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| "JPEG: no image information".to_string())?;
    Ok((u32::from(info.width), u32::from(info.height)))
}

fn options() -> DecoderOptions {
    DecoderOptions::default()
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
}

/// Decodes an 8-bit grey or colour JPEG (baseline or progressive).
pub(crate) fn decode(data: &[u8], colour: JpegColour) -> std::result::Result<DecodedJpeg, String> {
    let mut probe = JpegDecoder::new_with_options(ZCursor::new(data), options());
    probe
        .decode_headers()
        .map_err(|error| format!("JPEG: {error:?}"))?;
    let input = probe
        .input_colorspace()
        .ok_or_else(|| "JPEG: no colour space".to_string())?;
    let output = match (input.num_components(), colour, input) {
        (1, _, _) => ColorSpace::Luma,
        (3, JpegColour::Auto, ColorSpace::RGB) | (3, JpegColour::Rgb, ColorSpace::RGB) => {
            ColorSpace::RGB
        }
        (3, JpegColour::Auto | JpegColour::YCbCr, ColorSpace::YCbCr | ColorSpace::RGB) => {
            ColorSpace::RGB
        }
        // The components are RGB although the markers say YCbCr: take
        // them as they are.
        (3, JpegColour::Rgb, ColorSpace::YCbCr) => ColorSpace::YCbCr,
        (_, _, other) => return Err(format!("JPEG in the {other:?} colour space")),
    };
    // A JPEG that says RGB but holds YCbCr is converted by hand below.
    let convert_by_hand = colour == JpegColour::YCbCr && input == ColorSpace::RGB;
    let mut decoder = JpegDecoder::new_with_options(
        ZCursor::new(data),
        options().jpeg_set_out_colorspace(if convert_by_hand {
            ColorSpace::RGB
        } else {
            output
        }),
    );
    decoder
        .decode_headers()
        .map_err(|error| format!("JPEG: {error:?}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| "JPEG: no image information".to_string())?;
    let size = decoder
        .output_buffer_size()
        .ok_or_else(|| "JPEG: image too large".to_string())?;
    let mut pixels = vec![0u8; size];
    decoder
        .decode_into(&mut pixels)
        .map_err(|error| format!("JPEG: {error:?}"))?;
    let components = output.num_components() as u8;
    if pixels.len() != usize::from(info.width) * usize::from(info.height) * usize::from(components)
    {
        return Err(format!(
            "JPEG decoded to {} bytes for {} × {} × {components}",
            pixels.len(),
            info.width,
            info.height
        ));
    }
    if convert_by_hand {
        for px in pixels.as_chunks_mut::<3>().0 {
            *px = ycbcr_to_rgb(*px);
        }
    }
    Ok(DecodedJpeg {
        width: u32::from(info.width),
        height: u32::from(info.height),
        components,
        pixels,
    })
}

/// JFIF's YCbCr → RGB.
fn ycbcr_to_rgb([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let (y, cb, cr) = (f32::from(y), f32::from(cb) - 128.0, f32::from(cr) - 128.0);
    let clamp = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    [
        clamp(y + 1.402 * cr),
        clamp(y - 0.344_136 * cb - 0.714_136 * cr),
        clamp(y + 1.772 * cb),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(width: u16, height: u16, rgb: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95)
            .encode(
                rgb,
                width.into(),
                height.into(),
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();
        out
    }

    #[test]
    fn colour_jpegs_decode_to_rgb() {
        let rgb: Vec<u8> = (0..16 * 8).flat_map(|_| [200u8, 40, 90]).collect();
        let jpeg = encode(16, 8, &rgb);
        assert_eq!(dimensions(&jpeg).unwrap(), (16, 8));
        let decoded = decode(&jpeg, JpegColour::Auto).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.components),
            (16, 8, 3)
        );
        for px in decoded.pixels.as_chunks::<3>().0 {
            assert!(px[0].abs_diff(200) <= 4 && px[1].abs_diff(40) <= 4 && px[2].abs_diff(90) <= 4);
        }
        // Read as RGB, the YCbCr samples come out unconverted.
        let raw = decode(&jpeg, JpegColour::Rgb).unwrap();
        assert!(raw.pixels[0].abs_diff(200) > 20, "{:?}", &raw.pixels[..3]);
        assert!(decode(b"not a jpeg", JpegColour::Auto).is_err());
    }
}
