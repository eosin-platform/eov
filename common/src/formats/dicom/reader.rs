//! Reading the pixels of a DICOM series: frames decoded and pasted where
//! the layers of a level put them.

use super::series::{AssociatedData, Codec, Grid, Layer, LevelData, Part, cell};
use crate::formats::jp2k;
use crate::formats::jpeg;
use crate::formats::raster::{
    LevelRect, Plane, RasterReader, TileCache, blit_rgb, decoded_tile, grid_tiles,
};
use crate::imaging::RgbaImageData;
use crate::ome_tiff::codec::DecodedChunk;
use crate::ome_tiff::tiff::SampleType;
use crate::{Error, Result};
use std::sync::Arc;

impl Part {
    /// Decodes frame `index` of the file.
    fn decode(&self, index: u64) -> Result<DecodedChunk> {
        let invalid = |what: String| {
            Error::InvalidFormat(format!("frame {} of {}: {what}", index + 1, self.name))
        };
        let frame_index = self.index().map_err(invalid)?;
        let data = frame_index
            .read(&self.file, index)
            .map_err(invalid)?
            .ok_or_else(|| invalid("the file lacks it".into()))?;
        let (width, height) = self.tile;
        match self.codec {
            Codec::Jpeg(colour) => {
                // Before decoding: a JPEG may claim any size. The standard
                // requires frames of the tile size; writers that crop the
                // frames at the edges of the image are read too.
                let (jpeg_width, jpeg_height) = jpeg::dimensions(&data).map_err(invalid)?;
                if jpeg_width == 0 || jpeg_height == 0 || jpeg_width > width || jpeg_height > height
                {
                    return Err(invalid(format!(
                        "the JPEG is {jpeg_width} × {jpeg_height} pixels, the frames \
                         {width} × {height}"
                    )));
                }
                let decoded = jpeg::decode(&data, colour).map_err(invalid)?;
                if u16::from(decoded.components) != self.samples {
                    return Err(invalid(format!(
                        "the JPEG has {} components, the image {}",
                        decoded.components, self.samples
                    )));
                }
                Ok(decoded_tile(
                    decoded.width,
                    decoded.height,
                    self.samples,
                    SampleType::U8,
                    decoded.pixels,
                ))
            }
            Codec::Jpeg2000 => {
                // As for JPEG: a codestream may claim any size.
                let info = jp2k::info(&data).map_err(invalid)?;
                let (j2k_width, j2k_height) = (info.width, info.height);
                if j2k_width == 0 || j2k_height == 0 || j2k_width > width || j2k_height > height {
                    return Err(invalid(format!(
                        "the JPEG 2000 image is {j2k_width} × {j2k_height} pixels, the frames \
                         {width} × {height}"
                    )));
                }
                if info.components.len() != usize::from(self.samples)
                    || info
                        .components
                        .iter()
                        .any(|component| component.precision != 8 || component.signed)
                {
                    return Err(invalid(format!(
                        "the JPEG 2000 image has {} components (of {} bits), the image {} of 8",
                        info.components.len(),
                        info.components.first().map_or(0, |c| c.precision),
                        self.samples
                    )));
                }
                let image = jp2k::decode(&data, info.samples()).map_err(invalid)?;
                if !image.complete {
                    return Err(invalid("the JPEG 2000 data is cut short".into()));
                }
                let rgb = image.to_rgb8().map_err(invalid)?;
                let pixels = if self.samples == 1 {
                    rgb.iter().step_by(3).copied().collect()
                } else {
                    rgb
                };
                Ok(decoded_tile(
                    image.width,
                    image.height,
                    self.samples,
                    SampleType::U8,
                    pixels,
                ))
            }
            Codec::Raw { planar } => {
                let samples = usize::from(self.samples);
                let pixels = width as usize * height as usize;
                if data.len() != pixels * samples {
                    return Err(invalid(format!(
                        "{} bytes instead of {}",
                        data.len(),
                        pixels * samples
                    )));
                }
                let data = if planar && samples > 1 {
                    let mut interleaved = vec![0u8; data.len()];
                    for (sample, plane) in data.chunks_exact(pixels).enumerate() {
                        for (pixel, value) in plane.iter().enumerate() {
                            interleaved[pixel * samples + sample] = *value;
                        }
                    }
                    interleaved
                } else {
                    data
                };
                Ok(decoded_tile(
                    width,
                    height,
                    self.samples,
                    SampleType::U8,
                    data,
                ))
            }
        }
    }
}

/// Draws the frames of `layer` that touch `rect` into `out` (straight RGBA
/// of `rect`).
fn paint(cache: &TileCache, layer: &Layer, rect: LevelRect, out: &mut [u8]) -> Result<()> {
    let tile = layer.tile;
    match &layer.grid {
        Grid::Full { across, down, base } => {
            for (column, row) in grid_tiles(rect, tile.0, tile.1) {
                if column >= *across || row >= *down {
                    continue;
                }
                let frame = base + row * across + column;
                if let Some(chunk) = frame_chunk(cache, layer, frame)? {
                    blit_rgb(
                        &chunk,
                        (column * u64::from(tile.0)) as i64,
                        (row * u64::from(tile.1)) as i64,
                        rect,
                        out,
                    );
                }
            }
        }
        Grid::Sparse { stride, entries } => {
            let (tw, th) = (i64::from(tile.0), i64::from(tile.1));
            let left = (rect.x as i64) / tw - 1;
            let right = (rect.right() as i64 - 1) / tw;
            let top = (rect.y as i64) / th - 1;
            let bottom = (rect.bottom() as i64 - 1) / th;
            for row in top..=bottom {
                for column in left..=right {
                    let Some(cell) = cell(column * tw, row * th, tile, *stride) else {
                        continue;
                    };
                    let start = entries.partition_point(|entry| entry.cell < cell);
                    for entry in entries[start..]
                        .iter()
                        .take_while(|entry| entry.cell == cell)
                    {
                        let (x, y) = (i64::from(entry.x), i64::from(entry.y));
                        let touches = x < rect.right() as i64
                            && y < rect.bottom() as i64
                            && x + tw > rect.x as i64
                            && y + th > rect.y as i64;
                        if !touches {
                            continue;
                        }
                        if let Some(chunk) = frame_chunk(cache, layer, entry.frame)? {
                            blit_rgb(&chunk, x, y, rect, out);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Frame `frame` (counted over the image's parts), decoded; `None` when
/// the file lacks it.
fn frame_chunk(cache: &TileCache, layer: &Layer, frame: u64) -> Result<Option<Arc<DecodedChunk>>> {
    let index = layer.spans.partition_point(|span| span.first <= frame);
    let Some(span) = index
        .checked_sub(1)
        .and_then(|index| layer.spans.get(index))
    else {
        return Ok(None);
    };
    let local = frame - span.first;
    let part = &span.part;
    if local >= part.frames {
        return Ok(None);
    }
    let available = part
        .index()
        .map_err(|error| Error::InvalidFormat(format!("{}: {error}", part.name)))?
        .frames();
    if local >= available {
        return Ok(None);
    }
    let Ok(tile_index) = u32::try_from(local) else {
        return Ok(None);
    };
    cache
        .get_or_decode(part.id, tile_index, || part.decode(local))
        .map(Some)
}

/// The [`RasterReader`] of a DICOM series.
pub(crate) struct DicomReader {
    pub levels: Vec<LevelData>,
    pub associated: Vec<AssociatedData>,
    pub icc_profile: Option<Vec<u8>>,
    pub cache: TileCache,
}

impl RasterReader for DicomReader {
    fn read_rgb(&self, level: u32, plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let level = self
            .levels
            .get(level as usize)
            .ok_or_else(|| Error::InvalidFormat("no such level".into()))?;
        let Some(layers) = level
            .shown
            .get(plane.z as usize)
            .and_then(|shown| level.layers.get(*shown as usize))
        else {
            return Ok(());
        };
        // The first layer that covers the whole level (and those before it)
        // hides the layers after it; the rest are painted bottom up, the
        // first on top.
        let last = layers
            .iter()
            .position(|layer| matches!(layer.grid, Grid::Full { .. }))
            .map_or(layers.len(), |index| index + 1);
        for layer in layers.get(..last).unwrap_or_default().iter().rev() {
            paint(&self.cache, layer, rect, out)?;
        }
        Ok(())
    }

    fn read_associated_image(&self, name: &str) -> Result<RgbaImageData> {
        let image = self
            .associated
            .iter()
            .find(|image| image.name == name)
            .ok_or_else(|| Error::AssociatedImageNotFound(name.to_string()))?;
        let (Ok(width), Ok(height)) = (u32::try_from(image.width), u32::try_from(image.height))
        else {
            return Err(Error::InvalidFormat(format!(
                "the associated image {name:?} is too large"
            )));
        };
        let rect = LevelRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        let mut pixels = crate::wsi::pixels::try_alloc(rect.pixels() * 4)?;
        paint(&self.cache, &image.layer, rect, &mut pixels)?;
        Ok(RgbaImageData {
            width: width as usize,
            height: height as usize,
            pixels,
        })
    }

    fn icc_profile(&self) -> Result<Option<Vec<u8>>> {
        Ok(self.icc_profile.clone())
    }

    fn associated_image_icc_profile(&self, name: &str) -> Result<Option<Vec<u8>>> {
        Ok(self
            .associated
            .iter()
            .find(|image| image.name == name)
            .and_then(|image| image.icc_profile.clone()))
    }
}
