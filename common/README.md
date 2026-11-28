# eov-common

`eov-common` is a Rust library for working with pyramid-based whole-slide
images (WSI). It contains the reusable data and rendering primitives used by
the [eov WSI viewer](https://github.com/eosin-platform/eov), but it does not
include the desktop application or its UI.

## Features

- OpenSlide-backed access to WSI files through a small, safe in-house
  binding (no third-party binding crate; non-UTF-8 paths work on Unix).
- A built-in OME-TIFF reader behind the same `WsiFile` API, for brightfield
  RGB and for multichannel fluorescence and multiplexed immunofluorescence:
  TIFF and BigTIFF, pyramids as SubIFDs or separate images, tiles or
  strips, uncompressed, LZW, Deflate, PackBits, Zstandard and JPEG data,
  8-, 16- and 32-bit integer and 32- and 64-bit float samples, and the OME
  pixel size and objective. Multichannel reads are composited to RGB with a per-channel
  colour, display window and gamma (`channels` module), with defaults from
  the file and auto contrast. Pure Rust apart from the bundled Zstandard
  library; unreadable files fail to open with an `Error::Unsupported` that
  says why.
- One shared, thread-safe OpenSlide handle per slide (`WsiFile` is cheap to
  clone), one process-wide OpenSlide tile cache, and automatic, rate-limited
  recovery from OpenSlide's sticky errors: a corrupt tile fails on its own
  instead of disabling the slide (`WsiFile::health` reports what happened).
- Region and tile reads that composite OpenSlide's premultiplied pixels onto
  the slide's background colour, so gaps and areas outside the scan read as
  glass (`AlphaMode` keeps the alpha channel when needed).
- Full property map, associated images (label, macro, thumbnail), slide and
  associated-image ICC profiles, content bounds and scanned regions, and
  validated metadata (MPP, fractional objective power, scan date, stain).
- Thumbnails with bounded memory and I/O for every slide, including
  single-level ones.
- Synthetic low-resolution levels for slides without a deep enough pyramid.
- Tile coordinates, tile loading, and a thread-safe, byte-budgeted LRU tile
  cache with per-frame protection, pinning and per-file eviction.
- Viewport state and render-level calculations for bilinear, trilinear, and
  Lanczos filtering workflows; CPU samplers use the same pixel-centre
  convention as the GPU, and Lanczos is separable and anti-aliases when
  minifying.
- A format-aware `SlideIdentity` for keying per-slide data.
- RGBA image utilities, cropping, overlays, export settings, and image
  post-processing helpers.
- Stain normalization and color deconvolution primitives for histology images.
- Deterministic fixed-grid dataset patch extraction with optional CSV or JSON
  metadata.
- Writing slides (`convert`): pyramidal TIFF/BigTIFF (OpenSlide's generic
  tiled TIFF) and OME-TIFF (SubIFD pyramid) copies of a slide or a region, at
  full resolution, a stored level or a target pixel size, with JPEG or
  lossless Deflate tiles, the pixel size, objective power, stain and ICC
  profile, built in bounded memory and written atomically. Optional
  de-identification drops the label, macro and thumbnail images and keeps an
  allow-list of metadata only; it does not alter the image itself, so text
  or marks inside the scanned area remain.

The supported file formats are the formats available through
[OpenSlide](https://openslide.org/), including common formats such as SVS,
TIFF, NDPI, SCN, MRXS, BIF, CZI, and DICOM whole-slide images, and
OME-TIFF (`.ome.tif`, `.ome.tiff`, `.ome.btf`, or any TIFF whose first
image description is OME-XML), which eov-common reads itself. The backend
is chosen when a slide opens; other TIFFs go to OpenSlide. OME datasets
spread over several files, and planes beyond the first focal plane and
time point, are not read.

## Installation

Add the crate to your project:

```toml
[dependencies]
eov-common = "1.0"
```

`eov-common` links the OpenSlide C library directly. **OpenSlide 4.0 or
newer is required** (the crate uses the shared-cache and ICC-profile APIs
introduced in 4.0). The build script finds the library with `pkg-config`;
set `OPENSLIDE_LIB_DIR` to a directory containing the library (on Windows,
the `openslide.lib` import library) to override it. Rust 1.88 or newer is
required.

On Debian or Ubuntu releases that ship OpenSlide 4, the development package
is typically:

```bash
sudo apt-get install libopenslide-dev
```

See the [OpenSlide installation documentation](https://openslide.org/download/)
for other platforms and package managers.

## Quick Start

Open a slide, inspect its pyramid metadata, and read the first tile as RGBA
bytes:

```rust,no_run
use eov_common::WsiFile;

fn main() -> eov_common::Result<()> {
    let slide = WsiFile::open("slide.svs")?;
    let properties = slide.properties();

    println!(
        "{}: {}x{} ({} pyramid levels)",
        properties.filename,
        properties.width,
        properties.height,
        properties.levels.len(),
    );

    let rgba = slide.read_tile(0, 0, 0)?;
    println!("first tile: {} bytes", rgba.len());

    // A bounded thumbnail, whatever the slide's pyramid looks like.
    let thumbnail = slide.thumbnail(256)?;
    println!("thumbnail: {}x{}", thumbnail.width, thumbnail.height);

    Ok(())
}
```

`WsiFile::read_region` and `WsiFile::read_tile` return packed, opaque RGBA
pixel data. For viewer-style loading, pass a `WsiFile` to `TileManager` and
use `TileCache` to reuse decoded tiles. Give every worker thread a clone of
one `WsiFile` (or one shared `TileManager`) rather than opening the slide
again:

```rust,no_run
use eov_common::{TileCache, TileCoord, TileManager, WsiFile};
use std::sync::Arc;

fn load_first_tile(path: &str) -> eov_common::Result<()> {
    let cache = Arc::new(TileCache::new());
    let slide = WsiFile::open(path)?.with_synthetic_levels();
    let manager = TileManager::new(slide, 0).with_tile_cache(Arc::clone(&cache));
    let coord = TileCoord::new(0, 0, 0, 0, manager.tile_size_for_level(0));
    let tile = manager.load_tile_cached(coord)?;
    println!("tile {}x{} (+{} px border)", tile.width, tile.height, tile.border);
    Ok(())
}
```

### Multichannel slides

A multichannel slide reads as an RGB composite of its visible channels.
Change how the channels are drawn with `WsiFile::set_channel_display`; the
change applies to every clone of the slide. Tiles read before it show the
old display, so drop them from any cache:

```rust,no_run
use eov_common::channels::Palette;
use eov_common::{TileCache, WsiFile};

fn show_first_channel(
    slide: &WsiFile,
    cache: &TileCache,
    file_id: i32,
) -> eov_common::Result<()> {
    let (Some(set), Some(mut display)) = (slide.channels(), slide.channel_display()) else {
        return Ok(()); // a colour slide
    };
    for channel in &set.channels {
        let (min, max) = (channel.stats.min, channel.stats.max);
        println!("{}: {} (values {min}..{max})", channel.index, channel.name);
    }
    display.apply_palette(Palette::ColorBlindSafe);
    for (index, settings) in display.channels.iter_mut().enumerate() {
        settings.visible = index == 0;
    }
    slide.set_channel_display(display)?;
    cache.remove_file(file_id);
    let rgba = slide.read_region(0, 0, 0, 512, 512)?;
    println!("{} bytes of the first channel alone", rgba.len());
    Ok(())
}
```

### Writing slides

Copy a slide into a de-identified pyramidal TIFF that OpenSlide, QuPath and
libvips read (run it on a worker thread; `JobControl` reports progress in
tiles and cancels):

```rust,no_run
use eov_common::WsiFile;
use eov_common::convert::{ConvertOptions, SlideCompression, convert_slide};
use eov_common::job::JobControl;
use std::path::Path;

fn share(path: &str) -> Result<(), eov_common::convert::ConvertError> {
    let slide = WsiFile::open(path)?;
    let options = ConvertOptions {
        deidentify: true,
        compression: SlideCompression::Jpeg { quality: 90 },
        ..ConvertOptions::default()
    };
    let report = convert_slide(&slide, Path::new("case-01.tif"), &options, &JobControl::new())?;
    println!(
        "{} levels, {} bytes{}",
        report.plan.levels.len(),
        report.bytes,
        if report.bigtiff { ", BigTIFF" } else { "" }
    );
    Ok(())
}
```

De-identification covers metadata and associated images, not burned-in text
in the tissue image.

## Main API Areas

- [`WsiFile`](https://docs.rs/eov-common/latest/eov_common/struct.WsiFile.html)
	and [`WsiProperties`](https://docs.rs/eov-common/latest/eov_common/struct.WsiProperties.html)
	provide slide access and metadata; the `openslide` module is the raw
	binding.
- [`TileManager`](https://docs.rs/eov-common/latest/eov_common/struct.TileManager.html),
	[`TileData`](https://docs.rs/eov-common/latest/eov_common/struct.TileData.html),
	and [`TileCoord`](https://docs.rs/eov-common/latest/eov_common/struct.TileCoord.html)
	support tiled loading.
- [`TileCache`](https://docs.rs/eov-common/latest/eov_common/struct.TileCache.html)
	provides concurrent caching with tile-count and byte-size limits;
	`CacheBudget::for_display` sizes it for a display.
- The `channels` module describes the channels of multichannel slides
	(`ChannelSet`) and how they are drawn (`ChannelDisplay`, `Palette`,
	auto contrast).
- The `dataset` module provides fixed-grid patch extraction and metadata types
	for machine-learning workflows.
- The `convert` module writes pyramidal TIFF and OME-TIFF copies of slides
	(`convert_slide`, `plan_conversion`), optionally de-identified; the
	`export` module renders views and regions to PNG, JPEG and TIFF figures.
- The `imaging`, `postprocess`, `stain`, `overlay`, `render`, `blitter` and
	`viewport` modules provide reusable image and viewing primitives.

See the [API documentation](https://docs.rs/eov-common) for the complete
public interface.

## Benchmarks

```bash
cargo bench -p eov-common
```

The slide benchmarks use the repository's (git-ignored) `fixtures/`
directory and are skipped when it is missing; the blitter, cache and
viewport benchmarks run everywhere.

## Project

`eov-common` is part of the [eov workspace](https://github.com/eosin-platform/eov).
The repository README documents the desktop viewer, command-line interface,
packaging, and application-level features.

## License

Licensed under [MIT](https://github.com/eosin-platform/eov/blob/master/LICENSE-MIT),
[Apache-2.0](https://github.com/eosin-platform/eov/blob/master/LICENSE-APACHE-2.0),
or [GPLv3](https://github.com/eosin-platform/eov/blob/master/LICENSE-GPLv3), at
your option.

This crate links OpenSlide, which is licensed separately under the LGPL 2.1.
Its Philips iSyntax reader contains code derived from libisyntax and OpenJPEG
under the BSD 2-Clause licence (src/formats/isyntax/LICENSE-libisyntax.txt).
