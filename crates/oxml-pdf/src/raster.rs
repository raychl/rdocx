//! Page-to-image rendering using tiny-skia software rasterizer.

use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::io::Cursor;
use std::sync::Arc;

use jpeg_encoder::{ColorType as JpegColorType, Encoder as JpegEncoder};
use oxml_layout::{
    Effect, LayoutResult, LineCap, LineJoin, PageFrame, Paint as LayoutPaint, Path as LayoutPath,
    PathCommand, PositionedElement, Stroke as LayoutStroke,
};
use tiny_skia::{
    FillRule, Mask, Paint, PathBuilder, Pixmap, PixmapPaint, Stroke, StrokeDash, Transform,
};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// Image container and encoding options for raster output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RasterFormat {
    /// Encode each selected page as a PNG.
    Png {
        /// Leave unpainted pixels transparent instead of compositing on white.
        transparent_background: bool,
    },
    /// Encode each selected page as an opaque JPEG.
    Jpeg {
        /// JPEG quality from 1 through 100.
        quality: u8,
    },
    /// Encode selected pages into one opaque, uncompressed, multi-page TIFF.
    Tiff,
}

/// Options for raster image export.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterOptions {
    /// Dots per inch. Must be finite and positive.
    pub dpi: f64,
    /// Requested image container and format-specific options.
    pub format: RasterFormat,
}

/// Encoded raster output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RasterOutput {
    /// One image per selected page, used for PNG and JPEG.
    SeparatePages(Vec<Vec<u8>>),
    /// One multi-directory TIFF stream for every selected page.
    MultiPageTiff(Vec<u8>),
}

/// A reason a raster export request could not be completed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RasterError {
    /// DPI was NaN, infinite, zero, or negative.
    InvalidDpi,
    /// No page was selected.
    EmptyPageSelection,
    /// A selected zero-based page index does not exist.
    PageOutOfRange {
        page_index: usize,
        page_count: usize,
    },
    /// A selected zero-based page index appears more than once.
    DuplicatePage { page_index: usize },
    /// JPEG quality must be in the inclusive 1 through 100 range.
    InvalidJpegQuality { quality: u8 },
    /// The requested raster dimensions cannot be represented.
    InvalidDimensions,
    /// The rendered pixmap could not be encoded into the requested format.
    EncodeFailed { format: &'static str },
}

impl fmt::Display for RasterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDpi => formatter.write_str("raster DPI must be finite and positive"),
            Self::EmptyPageSelection => formatter.write_str("at least one raster page is required"),
            Self::PageOutOfRange {
                page_index,
                page_count,
            } => write!(
                formatter,
                "raster page index {page_index} is out of range for {page_count} pages"
            ),
            Self::DuplicatePage { page_index } => {
                write!(
                    formatter,
                    "raster page index {page_index} was selected more than once"
                )
            }
            Self::InvalidJpegQuality { quality } => {
                write!(formatter, "JPEG quality {quality} is outside 1 through 100")
            }
            Self::InvalidDimensions => {
                formatter.write_str("raster dimensions are invalid for the requested format")
            }
            Self::EncodeFailed { format } => write!(formatter, "{format} raster encoding failed"),
        }
    }
}

impl Error for RasterError {}

/// Rendered page pixels without an encoded image container.
///
/// `rgb` is packed RGB888 (`width * height * 3`, stride `width * 3`) and matches
/// [`render_page_to_png`] after decoding to RGB for the same layout, page and DPI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbPage {
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
    /// Packed RGB888 pixels, row-major, stride `width * 3`.
    pub rgb: Vec<u8>,
}

/// Render a single page to packed RGB888 pixels without PNG encoding.
///
/// Same geometry and antialiasing as [`render_page_to_png`], skipping the PNG
/// encoder, the PNG decoder and the intermediate byte array.
pub fn render_page_to_rgb(layout: &LayoutResult, page_index: usize, dpi: f64) -> Option<RgbPage> {
    render_page_to_rgb_inner(layout, page_index, dpi, None)
}

/// Render a single page to packed RGB888 pixels, reusing resampled images
/// retained in `images` across calls.
///
/// The result is byte-for-byte identical to [`render_page_to_rgb`]. Pass the
/// same cache for consecutive pages so an image painted on many pages at the
/// same device size, such as a slide master background, is decoded and
/// tent-resampled once.
pub fn render_page_to_rgb_with_cache(
    layout: &LayoutResult,
    page_index: usize,
    dpi: f64,
    images: &mut RasterImageCache,
) -> Option<RgbPage> {
    render_page_to_rgb_inner(layout, page_index, dpi, Some(images))
}

fn render_page_to_rgb_inner(
    layout: &LayoutResult,
    page_index: usize,
    dpi: f64,
    cache: Option<&mut RasterImageCache>,
) -> Option<RgbPage> {
    let page = layout.pages.get(page_index)?;
    let mut images = RasterImageMemo::new(&layout.fonts);
    let pixmap =
        render_page_to_pixmap_with_background(page, &layout.fonts, dpi, false, &mut images, cache)?;
    let width = pixmap.width();
    let height = pixmap.height();
    // Decode-side semantics of `render_page_to_png`: tiny-skia's `encode_png`
    // demultiplies with `PremultipliedColorU8::demultiply`, exactly what the
    // caller's PNG decoder sees; a straight-alpha pixel is then flattened over
    // white (`(c * a + 255 * (255 - a)) / 255`). Reproducing both keeps this
    // entry point pixel-identical to decoding the PNG.
    let rgba = pixmap.take_demultiplied();
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for px in rgba.chunks_exact(4) {
        let a = px[3] as u32;
        if a == 255 {
            rgb.extend_from_slice(&px[..3]);
        } else if a == 0 {
            rgb.extend_from_slice(&[255, 255, 255]);
        } else {
            let inv = 255 - a;
            for c in &px[..3] {
                rgb.push(((*c as u32 * a + 255 * inv) / 255) as u8);
            }
        }
    }
    Some(RgbPage { width, height, rgb })
}

/// Render a single page to PNG bytes.
///
/// # Arguments
/// * `layout` - The layout result containing all pages and font data
/// * `page_index` - 0-based page index to render
/// * `dpi` - Dots per inch (72 = 1:1 with points, 150 = 2x, 300 = 4.17x)
pub fn render_page_to_png(layout: &LayoutResult, page_index: usize, dpi: f64) -> Option<Vec<u8>> {
    let page = layout.pages.get(page_index)?;
    let mut images = RasterImageMemo::new(&layout.fonts);
    let pixmap =
        render_page_to_pixmap_with_background(page, &layout.fonts, dpi, false, &mut images, None)?;
    pixmap.encode_png().ok()
}

/// Render all pages to PNG bytes.
pub fn render_all_pages(layout: &LayoutResult, dpi: f64) -> Vec<Vec<u8>> {
    let window = crate::two_job_window();
    let mut memo = RasterImageMemo::new(&layout.fonts);
    let mut images = Vec::new();
    let mut page_index = 0;
    while let Some(page) = layout.pages.get(page_index) {
        let later = layout
            .pages
            .get(page_index + 1)
            .filter(|later| window && direct_raster_page(page) && direct_raster_page(later));
        if later.is_none() {
            images.extend(legacy_png_job(layout, page_index, dpi, &mut memo));
            #[cfg(test)]
            crate::fx305_consumed("legacy", page_index);
            page_index += 1;
            continue;
        }
        // An omitted earlier page is normal progress, not an error.
        match legacy_png_pair(layout, page_index, dpi, &mut memo) {
            Some((earlier, later)) => {
                images.extend(earlier);
                #[cfg(test)]
                crate::fx305_consumed("legacy", page_index);
                let later = later.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
                images.extend(later);
            }
            None => {
                // Worker creation failed before either page job started.
                images.extend(legacy_png_job(layout, page_index, dpi, &mut memo));
                #[cfg(test)]
                crate::fx305_consumed("legacy", page_index);
                images.extend(legacy_png_job(layout, page_index + 1, dpi, &mut memo));
            }
        }
        #[cfg(test)]
        crate::fx305_consumed("legacy", page_index + 1);
        page_index += 2;
    }
    images
}

/// The legacy all-pages operation for one page, `None` when it is omitted.
fn legacy_png_job<'a>(
    layout: &'a LayoutResult,
    page_index: usize,
    dpi: f64,
    images: &mut RasterImageMemo<'a>,
) -> Option<Vec<u8>> {
    #[cfg(test)]
    let job = crate::fx305_job("legacy", page_index);
    let page = layout.pages.get(page_index)?;
    let pixmap =
        render_page_to_pixmap_with_background(page, &layout.fonts, dpi, false, images, None);
    #[cfg(test)]
    if let Some(pixmap) = &pixmap {
        job.workspace(pixmap.data().len());
    }
    let png = pixmap.and_then(|pixmap| pixmap.encode_png().ok());
    #[cfg(test)]
    job.done(png.as_ref().map_or(0, Vec::capacity));
    png
}

/// Render two adjacent legacy pages, the later on the one worker.
///
/// `None` means the worker was not created and neither job started. An
/// earlier panic resumes only after the join. The later outcome stays captured
/// until the caller has kept or omitted the earlier page.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[allow(clippy::type_complexity)]
fn legacy_png_pair<'a>(
    layout: &'a LayoutResult,
    earlier: usize,
    dpi: f64,
    images: &mut RasterImageMemo<'a>,
) -> Option<(Option<Vec<u8>>, std::thread::Result<Option<Vec<u8>>>)> {
    #[cfg(test)]
    let probe = crate::fx305_pair_probe();
    let (earlier, later) = std::thread::scope(|scope| {
        let worker = crate::worker_builder()?
            .spawn_scoped(scope, move || {
                #[cfg(test)]
                let _probe = crate::fx305_install_worker(probe);
                // A worker page owns a fresh memo dropped with its job.
                legacy_png_job(
                    layout,
                    earlier + 1,
                    dpi,
                    &mut RasterImageMemo::new(&layout.fonts),
                )
            })
            .ok()?;
        let earlier = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            legacy_png_job(layout, earlier, dpi, images)
        }));
        Some((earlier, worker.join()))
    })?;
    let earlier = earlier.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
    Some((earlier, later))
}

#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
#[allow(clippy::type_complexity)]
fn legacy_png_pair(
    _: &LayoutResult,
    _: usize,
    _: f64,
    _: &mut RasterImageMemo<'_>,
) -> Option<(Option<Vec<u8>>, std::thread::Result<Option<Vec<u8>>>)> {
    None
}

/// Render selected zero-based pages to the requested raster image format.
pub fn render_pages(
    layout: &LayoutResult,
    page_indices: &[usize],
    options: RasterOptions,
) -> Result<RasterOutput, RasterError> {
    validate_request(layout, page_indices, options)?;
    let mut memo = RasterImageMemo::new(&layout.fonts);

    match options.format {
        RasterFormat::Png { .. } | RasterFormat::Jpeg { .. } => {
            let window = crate::two_job_window();
            let mut images = Vec::new();
            let mut position = 0;
            while let Some(&page_index) = page_indices.get(position) {
                // Validated indices exist. Pairs follow caller order.
                let later = page_indices.get(position + 1).copied().filter(|&later| {
                    window
                        && direct_raster_page(&layout.pages[page_index])
                        && direct_raster_page(&layout.pages[later])
                });
                let Some(later_index) = later else {
                    images.push(page_image_job(layout, page_index, options, &mut memo)?);
                    #[cfg(test)]
                    crate::fx305_consumed("raster", page_index);
                    position += 1;
                    continue;
                };
                match page_image_pair(layout, page_index, later_index, options, &mut memo) {
                    Some((earlier, later)) => {
                        images.push(earlier?);
                        #[cfg(test)]
                        crate::fx305_consumed("raster", page_index);
                        let later =
                            later.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
                        images.push(later?);
                    }
                    None => {
                        // Worker creation failed before either page job started.
                        images.push(page_image_job(layout, page_index, options, &mut memo)?);
                        #[cfg(test)]
                        crate::fx305_consumed("raster", page_index);
                        images.push(page_image_job(layout, later_index, options, &mut memo)?);
                    }
                }
                #[cfg(test)]
                crate::fx305_consumed("raster", later_index);
                position += 2;
            }
            Ok(RasterOutput::SeparatePages(images))
        }
        RasterFormat::Tiff => encode_tiff(layout, page_indices, options.dpi, &mut memo)
            .map(RasterOutput::MultiPageTiff),
    }
}

/// One selected page's complete rendering and PNG or JPEG encoding.
fn page_image_job<'a>(
    layout: &'a LayoutResult,
    page_index: usize,
    options: RasterOptions,
    images: &mut RasterImageMemo<'a>,
) -> Result<Vec<u8>, RasterError> {
    #[cfg(test)]
    let job = crate::fx305_job("raster", page_index);
    let image = match options.format {
        RasterFormat::Png {
            transparent_background,
        } => {
            let pixmap = render_selected_pixmap(
                layout,
                page_index,
                options.dpi,
                transparent_background,
                images,
            )?;
            #[cfg(test)]
            job.workspace(pixmap.data().len());
            pixmap
                .encode_png()
                .map_err(|_| RasterError::EncodeFailed { format: "PNG" })
        }
        RasterFormat::Jpeg { quality } => {
            let pixmap = render_selected_pixmap(layout, page_index, options.dpi, false, images)?;
            #[cfg(test)]
            job.workspace(pixmap.data().len());
            encode_jpeg(&pixmap, quality)
        }
        RasterFormat::Tiff => unreachable!("TIFF keeps its sequential container encoder"),
    };
    #[cfg(test)]
    job.done(image.as_ref().map_or(0, Vec::capacity));
    image
}

/// Render and encode two selected pages, the later on the one worker.
///
/// `None` means the worker was not created and neither job started. An
/// earlier panic resumes only after the join. The later outcome stays captured
/// until the caller has kept the earlier image.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
#[allow(clippy::type_complexity)]
fn page_image_pair<'a>(
    layout: &'a LayoutResult,
    earlier: usize,
    later: usize,
    options: RasterOptions,
    images: &mut RasterImageMemo<'a>,
) -> Option<(
    Result<Vec<u8>, RasterError>,
    std::thread::Result<Result<Vec<u8>, RasterError>>,
)> {
    #[cfg(test)]
    let probe = crate::fx305_pair_probe();
    let (earlier, later) = std::thread::scope(|scope| {
        let worker = crate::worker_builder()?
            .spawn_scoped(scope, move || {
                #[cfg(test)]
                let _probe = crate::fx305_install_worker(probe);
                // A worker page owns a fresh memo dropped with its job.
                page_image_job(
                    layout,
                    later,
                    options,
                    &mut RasterImageMemo::new(&layout.fonts),
                )
            })
            .ok()?;
        let earlier = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            page_image_job(layout, earlier, options, images)
        }));
        Some((earlier, worker.join()))
    })?;
    let earlier = earlier.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
    Some((earlier, later))
}

#[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
#[allow(clippy::type_complexity)]
fn page_image_pair(
    _: &LayoutResult,
    _: usize,
    _: usize,
    _: RasterOptions,
    _: &mut RasterImageMemo<'_>,
) -> Option<(
    Result<Vec<u8>, RasterError>,
    std::thread::Result<Result<Vec<u8>, RasterError>>,
)> {
    None
}

/// Whether a page lies wholly in the direct raster job domain.
///
/// The page has no background and only filled rectangles, lines, text runs and
/// empty or sniffed PNG/JPEG images. Groups, marked content, paths, other
/// images and any other element keep the complete sequential route.
fn direct_raster_page(page: &PageFrame) -> bool {
    page.background.is_none()
        && page.elements.iter().all(|element| match element {
            PositionedElement::FilledRect { .. }
            | PositionedElement::Line { .. }
            | PositionedElement::Text(_)
            | PositionedElement::MultilingualText(_) => true,
            PositionedElement::Image { data, .. } => {
                data.is_empty()
                    || matches!(
                        oxml_media::ImageFormat::sniff(data),
                        Some(oxml_media::ImageFormat::Png | oxml_media::ImageFormat::Jpeg)
                    )
            }
            _ => false,
        })
}

fn validate_request(
    layout: &LayoutResult,
    page_indices: &[usize],
    options: RasterOptions,
) -> Result<(), RasterError> {
    if !options.dpi.is_finite() || options.dpi <= 0.0 {
        return Err(RasterError::InvalidDpi);
    }
    if page_indices.is_empty() {
        return Err(RasterError::EmptyPageSelection);
    }
    if let RasterFormat::Jpeg { quality } = options.format
        && !(1..=100).contains(&quality)
    {
        return Err(RasterError::InvalidJpegQuality { quality });
    }
    let page_count = layout.pages.len();
    let mut seen = HashSet::with_capacity(page_indices.len());
    for &page_index in page_indices {
        if page_index >= page_count {
            return Err(RasterError::PageOutOfRange {
                page_index,
                page_count,
            });
        }
        if !seen.insert(page_index) {
            return Err(RasterError::DuplicatePage { page_index });
        }
    }
    Ok(())
}

fn render_selected_pixmap<'a>(
    layout: &'a LayoutResult,
    page_index: usize,
    dpi: f64,
    transparent_background: bool,
    images: &mut RasterImageMemo<'a>,
) -> Result<Pixmap, RasterError> {
    let page = layout
        .pages
        .get(page_index)
        .ok_or(RasterError::InvalidDimensions)?;
    render_page_to_pixmap_with_background(
        page,
        &layout.fonts,
        dpi,
        transparent_background,
        images,
        None,
    )
    .ok_or(RasterError::InvalidDimensions)
}

fn encode_jpeg(pixmap: &Pixmap, quality: u8) -> Result<Vec<u8>, RasterError> {
    let width = u16::try_from(pixmap.width()).map_err(|_| RasterError::InvalidDimensions)?;
    let height = u16::try_from(pixmap.height()).map_err(|_| RasterError::InvalidDimensions)?;
    let rgb = opaque_rgb(pixmap);
    let mut output = Vec::new();
    JpegEncoder::new(&mut output, quality)
        .encode(&rgb, width, height, JpegColorType::Rgb)
        .map_err(|_| RasterError::EncodeFailed { format: "JPEG" })?;
    Ok(output)
}

fn encode_tiff<'a>(
    layout: &'a LayoutResult,
    page_indices: &[usize],
    dpi: f64,
    images: &mut RasterImageMemo<'a>,
) -> Result<Vec<u8>, RasterError> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut encoder = tiff::encoder::TiffEncoder::new(&mut cursor)
            .map_err(|_| RasterError::EncodeFailed { format: "TIFF" })?;
        for &page_index in page_indices {
            let pixmap = render_selected_pixmap(layout, page_index, dpi, false, images)?;
            let rgb = opaque_rgb(&pixmap);
            encoder
                .write_image::<tiff::encoder::colortype::RGB8>(
                    pixmap.width(),
                    pixmap.height(),
                    &rgb,
                )
                .map_err(|_| RasterError::EncodeFailed { format: "TIFF" })?;
        }
    }
    Ok(cursor.into_inner())
}

fn opaque_rgb(pixmap: &Pixmap) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(pixmap.width() as usize * pixmap.height() as usize * 3);
    for pixel in pixmap.pixels() {
        let alpha = pixel.alpha();
        rgb.push(pixel.red().saturating_add(255 - alpha));
        rgb.push(pixel.green().saturating_add(255 - alpha));
        rgb.push(pixel.blue().saturating_add(255 - alpha));
    }
    rgb
}

/// Render a page to a Pixmap.
#[cfg(test)]
fn render_page_to_pixmap(
    page: &PageFrame,
    fonts: &[oxml_layout::FontData],
    dpi: f64,
) -> Option<Pixmap> {
    render_page_to_pixmap_with_background(
        page,
        fonts,
        dpi,
        false,
        &mut RasterImageMemo::new(fonts),
        None,
    )
}

fn render_page_to_pixmap_with_background<'a>(
    page: &'a PageFrame,
    fonts: &[oxml_layout::FontData],
    dpi: f64,
    transparent_background: bool,
    images: &mut RasterImageMemo<'a>,
    cache: Option<&mut RasterImageCache>,
) -> Option<Pixmap> {
    let scale = dpi / 72.0; // points to pixels
    let width = (page.width * scale).ceil() as u32;
    let height = (page.height * scale).ceil() as u32;

    let mut pixmap = Pixmap::new(width, height)?;

    if !transparent_background {
        pixmap.fill(tiny_skia::Color::WHITE);
    }

    let transform = Transform::from_scale(scale as f32, scale as f32);

    if let Some(background) = &page.background {
        let path = LayoutPath::rect(oxml_layout::Rect {
            x: 0.0,
            y: 0.0,
            width: page.width,
            height: page.height,
        });
        render_path(&mut pixmap, &path, Some(background), None, transform, None);
    }
    let mut cache = cache;
    render_elements(
        &mut pixmap,
        fonts,
        &page.elements,
        transform,
        None,
        None,
        images,
        &mut cache,
    );

    Some(pixmap)
}

fn render_elements<'a>(
    pixmap: &mut Pixmap,
    fonts: &[oxml_layout::FontData],
    elements: &'a [PositionedElement],
    transform: Transform,
    mask: Option<&Mask>,
    clip_meta: Option<&ClipMeta>,
    images: &mut RasterImageMemo<'a>,
    cache: &mut Option<&mut RasterImageCache>,
) {
    for element in elements {
        match element {
            PositionedElement::FilledRect { rect, color } => {
                let Some(rect) = tiny_skia::Rect::from_xywh(
                    rect.x as f32,
                    rect.y as f32,
                    rect.width as f32,
                    rect.height as f32,
                ) else {
                    continue;
                };
                let mut paint = solid_paint(*color);
                paint.anti_alias = false;
                pixmap.fill_rect(rect, &paint, transform, mask);
            }
            PositionedElement::Line {
                start,
                end,
                width,
                color,
                dash_pattern,
            } => {
                let mut builder = PathBuilder::new();
                builder.move_to(start.x as f32, start.y as f32);
                builder.line_to(end.x as f32, end.y as f32);
                let Some(path) = builder.finish() else {
                    continue;
                };
                let dash = dash_pattern
                    .and_then(|(on, off)| StrokeDash::new(vec![on as f32, off as f32], 0.0));
                let stroke = Stroke {
                    width: *width as f32,
                    dash,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &solid_paint(*color), &stroke, transform, mask);
            }
            PositionedElement::Text(glyph_run) => {
                if let Some(font_data) = fonts.iter().find(|font| font.id == glyph_run.font_id) {
                    render_glyph_run(pixmap, glyph_run, font_data, transform, mask);
                }
            }
            PositionedElement::MultilingualText(glyph_run) => {
                if glyph_run.is_valid()
                    && let Some(font_data) = fonts.iter().find(|font| font.id == glyph_run.font_id)
                {
                    render_positioned_glyph_run(
                        pixmap,
                        &glyph_run.legacy_projection(),
                        font_data,
                        transform,
                        mask,
                        &glyph_run.x_offsets,
                        &glyph_run.y_offsets,
                        &glyph_run.y_advances,
                    );
                }
            }
            PositionedElement::Image {
                rect,
                data,
                content_type,
                ..
            } => {
                if !data.is_empty() {
                    render_image(
                        pixmap,
                        rect,
                        data,
                        content_type,
                        transform,
                        mask,
                        images,
                        cache.as_deref_mut(),
                    );
                }
            }
            PositionedElement::LinkAnnotation { .. } => {}
            PositionedElement::Path(element) => render_path(
                pixmap,
                &element.path,
                element.fill.as_ref(),
                element.stroke.as_ref(),
                transform,
                mask,
            ),
            PositionedElement::Group(group) => {
                let child_transform = transform.pre_concat(layout_transform(group.transform));
                let mut child_mask_owned: Option<Mask> = None;
                let mut child_clip_owned: Option<ClipMeta> = None;
                if let Some(clip) = group.clip.as_ref() {
                    let Some(path) = build_path(clip) else {
                        continue;
                    };
                    let rule = fill_rule(clip.fill_rule);
                    let transformed = if child_transform.is_identity() {
                        Some(path)
                    } else {
                        path.transform(child_transform)
                    };
                    let fingerprint = transformed
                        .as_ref()
                        .map(|path| clip_fingerprint(path, rule));
                    let square_parent = match (&fingerprint, mask, clip_meta) {
                        (Some(fingerprint), Some(_), Some(parent)) => {
                            parent.pristine && &parent.fingerprint == fingerprint
                        }
                        _ => false,
                    };
                    let mut child_mask = match mask {
                        Some(parent) => parent.clone(),
                        None => {
                            let Some(mask) = Mask::new(pixmap.width(), pixmap.height()) else {
                                continue;
                            };
                            mask
                        }
                    };
                    {
                        match &transformed {
                            Some(path) => {
                                if mask.is_some() {
                                    let squared = if square_parent {
                                        if let Some(fingerprint) = fingerprint.as_ref() {
                                            let width = pixmap.width() as usize;
                                            let height = pixmap.height() as usize;
                                            let (bx0, by0, bx1, by1) = fingerprint.bounds;
                                            let bx0 = bx0.clamp(0, width as i64) as usize;
                                            let bx1 = bx1.clamp(0, width as i64) as usize;
                                            let by0 = by0.clamp(0, height as i64) as usize;
                                            let by1 = by1.clamp(0, height as i64) as usize;
                                            let data = child_mask.data_mut();
                                            for y in by0..by1 {
                                                let row =
                                                    &mut data[y * width + bx0..y * width + bx1];
                                                for byte in row {
                                                    if *byte != 0 && *byte != 255 {
                                                        *byte = premultiply_mask_byte(*byte, *byte);
                                                    }
                                                }
                                            }
                                        }
                                        true
                                    } else {
                                        intersect_mask_with_path(&mut child_mask, path, rule)
                                    };
                                    if !squared {
                                        child_mask.intersect_path(
                                            path,
                                            rule,
                                            true,
                                            Transform::identity(),
                                        );
                                    }
                                } else {
                                    child_mask.fill_path(path, rule, true, Transform::identity());
                                }
                            }
                            None => child_mask.data_mut().fill(0),
                        }
                    }
                    let pristine = mask.is_none();
                    child_mask_owned = Some(child_mask);
                    child_clip_owned = fingerprint.map(|fingerprint| ClipMeta {
                        fingerprint,
                        pristine,
                    });
                }
                let child_mask_ref = child_mask_owned.as_ref().or(mask);
                let child_clip_meta = if child_mask_owned.is_some() {
                    child_clip_owned.as_ref()
                } else {
                    child_clip_owned.as_ref().or(clip_meta)
                };
                let opacity = if group.opacity.is_finite() {
                    group.opacity.clamp(0.0, 1.0) as f32
                } else {
                    1.0
                };
                if opacity == 0.0 {
                    continue;
                }
                if opacity == 1.0 && group.effects.is_empty() {
                    render_elements(
                        pixmap,
                        fonts,
                        &group.children,
                        child_transform,
                        child_mask_ref,
                        child_clip_meta,
                        images,
                        cache,
                    );
                } else if let Some(mut layer) = Pixmap::new(pixmap.width(), pixmap.height()) {
                    // The Gaussian silhouette and its foreground form one clipped layer.
                    let clip_composited = group
                        .effects
                        .iter()
                        .any(|effect| matches!(effect, Effect::GaussianRectShadow { .. }));
                    let (foreground_mask, effect_mask, composited_mask) = if clip_composited {
                        (None, None, child_mask_ref)
                    } else {
                        (child_mask_ref, mask, None)
                    };
                    render_elements(
                        &mut layer,
                        fonts,
                        &group.children,
                        child_transform,
                        foreground_mask,
                        child_clip_meta,
                        images,
                        cache,
                    );
                    let layer_region = group_content_region(
                        &group.children,
                        child_transform,
                        pixmap.width(),
                        pixmap.height(),
                    );
                    let layer_bounds = match layer_region {
                        Some(Some(region)) => alpha_bounds_region(&layer, Some(region)),
                        Some(None) => None,
                        None => alpha_bounds(&layer),
                    };
                    if group.effects.is_empty() {
                        if let Some(bounds) = layer_bounds {
                            draw_pixmap_bounded(
                                pixmap,
                                0,
                                0,
                                layer.as_ref(),
                                &PixmapPaint {
                                    opacity,
                                    ..PixmapPaint::default()
                                },
                                Transform::identity(),
                                None,
                                Some(bounds),
                            );
                        }
                    } else if let Some(mut composited) =
                        Pixmap::new(pixmap.width(), pixmap.height())
                    {
                        let effect_bounds = render_group_effects(
                            &mut composited,
                            &layer,
                            layer_bounds,
                            &group.effects,
                            child_transform,
                            effect_mask,
                        );
                        if let Some(bounds) = layer_bounds {
                            draw_pixmap_bounded(
                                &mut composited,
                                0,
                                0,
                                layer.as_ref(),
                                &PixmapPaint::default(),
                                Transform::identity(),
                                None,
                                Some(bounds),
                            );
                        }
                        apply_linear_opacity_masks(
                            &mut composited,
                            &group.effects,
                            child_transform,
                        );
                        if let Some(bounds) = union_bounds(layer_bounds, effect_bounds) {
                            draw_pixmap_bounded(
                                pixmap,
                                0,
                                0,
                                composited.as_ref(),
                                &PixmapPaint {
                                    opacity,
                                    ..PixmapPaint::default()
                                },
                                Transform::identity(),
                                composited_mask,
                                Some(bounds),
                            );
                        }
                    }
                }
            }
            PositionedElement::MarkedContent { children, .. } => {
                render_elements(
                    pixmap, fonts, children, transform, mask, clip_meta, images, cache,
                );
            }
            _ => {}
        }
    }
}

// Render one mask per effect, not one copy of the children. The mask shader
// uses only alpha, then multiplies the complete premultiplied painted group.
fn apply_linear_opacity_masks(pixmap: &mut Pixmap, effects: &[Effect], transform: Transform) {
    for effect in effects {
        let Effect::LinearOpacityMask {
            bounds,
            start,
            end,
            stops,
        } = effect
        else {
            continue;
        };
        if !effect.linear_opacity_mask_is_valid() {
            pixmap.data_mut().fill(0);
            return;
        }
        let rect = tiny_skia::Rect::from_xywh(
            bounds.x as f32,
            bounds.y as f32,
            bounds.width as f32,
            bounds.height as f32,
        );
        let shader = tiny_skia::LinearGradient::new(
            tiny_skia::Point::from_xy(start.x as f32, start.y as f32),
            tiny_skia::Point::from_xy(end.x as f32, end.y as f32),
            stops
                .iter()
                .map(|stop| {
                    tiny_skia::GradientStop::new(
                        stop.offset as f32,
                        tiny_skia::Color::from_rgba(1.0, 1.0, 1.0, stop.color.a as f32).unwrap(),
                    )
                })
                .collect(),
            tiny_skia::SpreadMode::Pad,
            Transform::identity(),
        );
        let Some((rect, shader)) = rect.zip(shader) else {
            pixmap.data_mut().fill(0);
            return;
        };
        let Some(mut alpha) = Pixmap::new(pixmap.width(), pixmap.height()) else {
            pixmap.data_mut().fill(0);
            return;
        };
        let paint = Paint {
            shader,
            anti_alias: true,
            ..Paint::default()
        };
        alpha.fill_rect(rect, &paint, transform, None);
        for (pixel, mask) in pixmap
            .data_mut()
            .chunks_exact_mut(4)
            .zip(alpha.data().chunks_exact(4))
        {
            for component in pixel {
                *component = ((u16::from(*component) * u16::from(mask[3]) + 127) / 255) as u8;
            }
        }
    }
}

fn union_bounds(a: Option<PixelBounds>, b: Option<PixelBounds>) -> Option<PixelBounds> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3))),
        (a, None) => a,
        (None, b) => b,
    }
}

/// Paint `effects` into `pixmap` and return the conservative bounds of the
/// pixels they painted, in `pixmap` coordinates.
fn render_group_effects(
    pixmap: &mut Pixmap,
    layer: &Pixmap,
    layer_bounds: Option<PixelBounds>,
    effects: &[Effect],
    transform: Transform,
    mask: Option<&Mask>,
) -> Option<PixelBounds> {
    let mut painted: Option<PixelBounds> = None;
    for effect in effects {
        if let Effect::GaussianRectShadow {
            bounds,
            dx,
            dy,
            blur,
            color,
            rotate_with_shape,
        } = effect
        {
            render_gaussian_rectangle(
                pixmap,
                *bounds,
                (*dx, *dy),
                *blur,
                *color,
                *rotate_with_shape,
                transform,
            );
            if pixmap.width() > 0 && pixmap.height() > 0 {
                painted = union_bounds(
                    painted,
                    Some((
                        0,
                        0,
                        pixmap.width() as usize - 1,
                        pixmap.height() as usize - 1,
                    )),
                );
            }
        } else if let Effect::OuterShadow {
            dx,
            dy,
            blur,
            color,
        } = effect
        {
            let Some((left, top, right, bottom)) = layer_bounds else {
                continue;
            };
            let (scale_x, scale_y) = transform.get_scale();
            let scale = ((scale_x + scale_y) * 0.5).max(0.0);
            let blur_radius = ((*blur as f32 * scale).max(0.0).ceil() as usize)
                .min(layer.width().max(layer.height()) as usize);
            let source_width = right - left + 1;
            let source_height = bottom - top + 1;
            let width = source_width.saturating_add(blur_radius.saturating_mul(2));
            let height = source_height.saturating_add(blur_radius.saturating_mul(2));
            let Some(pixel_count) = width.checked_mul(height) else {
                continue;
            };
            let mut alpha = vec![0_u8; pixel_count];
            for y in 0..source_height {
                let source_start = ((top + y) * layer.width() as usize + left) * 4;
                let source = &layer.data()[source_start..source_start + source_width * 4];
                let target_start = (y + blur_radius) * width + blur_radius;
                for (target, pixel) in alpha[target_start..target_start + source_width]
                    .iter_mut()
                    .zip(source.chunks_exact(4))
                {
                    *target = pixel[3];
                }
            }
            box_blur_alpha(&mut alpha, width, height, blur_radius);

            let (Ok(shadow_width), Ok(shadow_height)) =
                (u32::try_from(width), u32::try_from(height))
            else {
                continue;
            };
            let Some(mut shadow) = Pixmap::new(shadow_width, shadow_height) else {
                continue;
            };
            let color_alpha = color.a.clamp(0.0, 1.0);
            for (pixel, source_alpha) in shadow.data_mut().chunks_exact_mut(4).zip(alpha) {
                let alpha = (f64::from(source_alpha) * color_alpha).round() as u8;
                pixel[0] = (color.r.clamp(0.0, 1.0) * f64::from(alpha)).round() as u8;
                pixel[1] = (color.g.clamp(0.0, 1.0) * f64::from(alpha)).round() as u8;
                pixel[2] = (color.b.clamp(0.0, 1.0) * f64::from(alpha)).round() as u8;
                pixel[3] = alpha;
            }

            let mut origin = tiny_skia::Point::from_xy(0.0, 0.0);
            let mut offset = tiny_skia::Point::from_xy(*dx as f32, *dy as f32);
            transform.map_point(&mut origin);
            transform.map_point(&mut offset);
            let shadow_left =
                left as i32 - blur_radius as i32 + (offset.x - origin.x).round() as i32;
            let shadow_top = top as i32 - blur_radius as i32 + (offset.y - origin.y).round() as i32;
            draw_pixmap(
                pixmap,
                shadow_left,
                shadow_top,
                shadow.as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                mask,
            );
            let zx0 = i64::from(shadow_left).max(0);
            let zy0 = i64::from(shadow_top).max(0);
            let zx1 =
                (i64::from(shadow_left) + width as i64 - 1).min(i64::from(pixmap.width()) - 1);
            let zy1 =
                (i64::from(shadow_top) + height as i64 - 1).min(i64::from(pixmap.height()) - 1);
            if zx0 <= zx1 && zy0 <= zy1 {
                painted = union_bounds(
                    painted,
                    Some((zx0 as usize, zy0 as usize, zx1 as usize, zy1 as usize)),
                );
            }
        }
    }
    painted
}

#[inline]
fn row_has_nonzero(row: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64 and `row` is a valid slice.
        unsafe { row_has_nonzero_sse2(row) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut accumulator = 0u128;
        let mut chunks = row.chunks_exact(16);
        for chunk in &mut chunks {
            accumulator |= u128::from_ne_bytes(chunk.try_into().unwrap());
        }
        for &byte in chunks.remainder() {
            accumulator |= u128::from(byte);
        }
        accumulator != 0
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn row_has_nonzero_sse2(row: &[u8]) -> bool {
    use std::arch::x86_64::*;
    unsafe {
        let ptr = row.as_ptr();
        let length = row.len();
        let zero = _mm_setzero_si128();
        let mut a0 = zero;
        let mut a1 = zero;
        let mut a2 = zero;
        let mut a3 = zero;
        let mut index = 0usize;
        while index + 64 <= length {
            a0 = _mm_or_si128(a0, _mm_loadu_si128(ptr.add(index) as *const __m128i));
            a1 = _mm_or_si128(a1, _mm_loadu_si128(ptr.add(index + 16) as *const __m128i));
            a2 = _mm_or_si128(a2, _mm_loadu_si128(ptr.add(index + 32) as *const __m128i));
            a3 = _mm_or_si128(a3, _mm_loadu_si128(ptr.add(index + 48) as *const __m128i));
            index += 64;
        }
        let mut acc = _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3));
        while index + 16 <= length {
            acc = _mm_or_si128(acc, _mm_loadu_si128(ptr.add(index) as *const __m128i));
            index += 16;
        }
        if _mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) != 0xFFFF {
            return true;
        }
        while index < length {
            if *ptr.add(index) != 0 {
                return true;
            }
            index += 1;
        }
        false
    }
}

fn alpha_bounds_region(
    layer: &Pixmap,
    region: Option<(usize, usize, usize, usize)>,
) -> Option<(usize, usize, usize, usize)> {
    let width = layer.width() as usize;
    let height = layer.height() as usize;
    if width == 0 || height == 0 {
        return None;
    }
    let (rx0, ry0, rx1, ry1) = match region {
        Some((x0, y0, x1, y1)) => {
            if x0 >= width || y0 >= height {
                return None;
            }
            (x0, y0, x1.min(width - 1), y1.min(height - 1))
        }
        None => (0, 0, width - 1, height - 1),
    };
    if rx0 > rx1 || ry0 > ry1 {
        return None;
    }
    let data = layer.data();
    let stride = width * 4;
    let start_col = rx0 * 4;
    let end_col = (rx1 + 1) * 4;
    let mut top = None;
    let mut bottom = 0usize;
    let mut left = width;
    let mut right = 0usize;
    for y in ry0..=ry1 {
        let row = &data[y * stride + start_col..y * stride + end_col];
        // Premultiplied pixels have no color above their alpha, so any
        // nonzero byte marks a row with paint.
        if !row_has_nonzero(row) {
            continue;
        }
        if top.is_none() {
            top = Some(y);
        }
        bottom = y;
        let mut row_left = rx1;
        for (index, pixel) in row.chunks_exact(4).enumerate() {
            if (pixel[0] | pixel[1] | pixel[2] | pixel[3]) != 0 {
                row_left = rx0 + index;
                break;
            }
        }
        let mut row_right = rx0;
        for (index, pixel) in row.chunks_exact(4).enumerate().rev() {
            if (pixel[0] | pixel[1] | pixel[2] | pixel[3]) != 0 {
                row_right = rx0 + index;
                break;
            }
        }
        left = left.min(row_left);
        right = right.max(row_right);
    }
    top.map(|top| (left, top, right, bottom))
}

fn alpha_bounds(layer: &Pixmap) -> Option<(usize, usize, usize, usize)> {
    alpha_bounds_region(layer, None)
}

/// True when every byte of `mask` in the half-open pixel box is 255. A fully
/// opaque clip equals no clip, so the masked pipeline can be skipped.
pub(crate) fn clip_mask_opaque_over(mask: &Mask, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
    let width = mask.width() as i32;
    let height = mask.height() as i32;
    let x0 = x0.max(0);
    let y0 = y0.max(0);
    let x1 = x1.min(width);
    let y1 = y1.min(height);
    if x0 >= x1 || y0 >= y1 {
        return true;
    }
    let data = mask.data();
    let width = width as usize;
    let (x0, x1) = (x0 as usize, x1 as usize);
    for y in y0 as usize..y1 as usize {
        let row = &data[y * width + x0..y * width + x1];
        if row.iter().any(|&byte| byte != 255) {
            return false;
        }
    }
    true
}

/// Returns `clip` only when it can affect a fill/stroke of `path`.
///
/// A mask that is fully opaque over the path's pixel bounds behaves like no
/// mask for the raster pipeline, except for opaque `SourceOver` paints:
/// tiny-skia strength-reduces those to `Source` when no mask is present,
/// which changes coverage rounding on anti-aliased edges. Keep the mask in
/// that case so output stays bit-identical.
pub(crate) fn clip_for_path<'a>(
    clip: Option<&'a Mask>,
    path: &tiny_skia::Path,
    paint: &tiny_skia::Paint,
    margin: f32,
) -> Option<&'a Mask> {
    let mask = clip?;
    if paint.blend_mode == tiny_skia::BlendMode::SourceOver && paint.shader.is_opaque() {
        return Some(mask);
    }
    let bounds = path.bounds();
    let (left, top, right, bottom) = (bounds.left(), bounds.top(), bounds.right(), bounds.bottom());
    if ![left, top, right, bottom]
        .into_iter()
        .all(|value| value.is_finite() && value.abs() < 1.0e7)
    {
        return Some(mask);
    }
    let x0 = (left - margin).floor() as i32;
    let y0 = (top - margin).floor() as i32;
    let x1 = (right + margin).ceil() as i32;
    let y1 = (bottom + margin).ceil() as i32;
    if clip_mask_opaque_over(mask, x0, y0, x1, y1) {
        None
    } else {
        Some(mask)
    }
}

/// Identifies a clip mask's pixel-space geometry so nested groups repeating the
/// same clip path can share the ancestor mask instead of intersecting again.
#[derive(Clone, PartialEq, Eq)]
struct ClipFingerprint {
    even_odd: bool,
    data: Vec<u32>,
    /// Conservative half-open pixel box touched by the clip coverage.
    bounds: (i64, i64, i64, i64),
}

struct ClipMeta {
    fingerprint: ClipFingerprint,
    /// The mask is the clip's own coverage (not yet intersected with an
    /// ancestor), so intersecting it with the same clip squares each byte.
    pristine: bool,
}

fn clip_fingerprint(path: &tiny_skia::Path, rule: FillRule) -> ClipFingerprint {
    let mut data = Vec::with_capacity(path.points().len() * 2 + path.verbs().len());
    for segment in path.segments() {
        match segment {
            tiny_skia::PathSegment::MoveTo(point) => {
                data.push(1);
                data.push(point.x.to_bits());
                data.push(point.y.to_bits());
            }
            tiny_skia::PathSegment::LineTo(point) => {
                data.push(2);
                data.push(point.x.to_bits());
                data.push(point.y.to_bits());
            }
            tiny_skia::PathSegment::QuadTo(c1, to) => {
                data.push(3);
                data.push(c1.x.to_bits());
                data.push(c1.y.to_bits());
                data.push(to.x.to_bits());
                data.push(to.y.to_bits());
            }
            tiny_skia::PathSegment::CubicTo(c1, c2, to) => {
                data.push(4);
                data.push(c1.x.to_bits());
                data.push(c1.y.to_bits());
                data.push(c2.x.to_bits());
                data.push(c2.y.to_bits());
                data.push(to.x.to_bits());
                data.push(to.y.to_bits());
            }
            tiny_skia::PathSegment::Close => data.push(5),
        }
    }
    let bounds = path.bounds();
    let (left, top, right, bottom) = (bounds.left(), bounds.top(), bounds.right(), bounds.bottom());
    let finite = [left, top, right, bottom].into_iter().all(f32::is_finite);
    let pixel_box = if finite {
        (
            f64::from(left.floor()) as i64 - 1,
            f64::from(top.floor()) as i64 - 1,
            f64::from(right.ceil()) as i64 + 1,
            f64::from(bottom.ceil()) as i64 + 1,
        )
    } else {
        (i64::MIN, i64::MIN, i64::MAX, i64::MAX)
    };
    ClipFingerprint {
        even_odd: matches!(rule, FillRule::EvenOdd),
        data,
        bounds: pixel_box,
    }
}

#[inline]
fn premultiply_mask_byte(dst: u8, src: u8) -> u8 {
    let product = u32::from(dst) * u32::from(src) + 128;
    ((product + (product >> 8)) >> 8) as u8
}

/// Intersects `mask` with the coverage of `path`, which must already be in
/// pixmap coordinates. Matches `Mask::intersect_path` byte for byte while only
/// rasterizing and blending the path's pixel bounds; returns false when the
/// general tiny-skia path should be used instead.
fn intersect_mask_with_path(mask: &mut Mask, path: &tiny_skia::Path, rule: FillRule) -> bool {
    let width = i64::from(mask.width());
    let height = i64::from(mask.height());
    if width <= 0 || height <= 0 {
        return true;
    }
    let bounds = path.bounds();
    let (left, top, right, bottom) = (bounds.left(), bounds.top(), bounds.right(), bounds.bottom());
    if ![left, top, right, bottom].into_iter().all(f32::is_finite) {
        return false;
    }
    if bounds.width() <= 1.0 / 4096.0
        || bounds.height() <= 1.0 / 4096.0
        || left.abs() > 1.0e7
        || top.abs() > 1.0e7
        || right.abs() > 1.0e7
        || bottom.abs() > 1.0e7
    {
        return false;
    }
    let ix0 = (f64::from(left.floor()) as i64).clamp(0, width);
    let ix1 = (f64::from(right.ceil()) as i64).clamp(0, width);
    let iy0 = (f64::from(top.floor()) as i64).clamp(0, height);
    let iy1 = (f64::from(bottom.ceil()) as i64).clamp(0, height);
    if ix0 >= ix1 || iy0 >= iy1 {
        mask.data_mut().fill(0);
        return true;
    }
    let local_width = (ix1 - ix0) as u32;
    let local_height = (iy1 - iy0) as u32;
    let Some(mut local) = Mask::new(local_width, local_height) else {
        return false;
    };
    let shift = Transform::from_translate(-(ix0 as f32), -(iy0 as f32));
    let Some(shifted) = path.clone().transform(shift) else {
        return false;
    };
    local.fill_path(&shifted, rule, true, Transform::identity());
    let width = width as usize;
    let height = height as usize;
    let (ix0, ix1) = (ix0 as usize, ix1 as usize);
    let (iy0, iy1) = (iy0 as usize, iy1 as usize);
    let local_width = local_width as usize;
    let data = mask.data_mut();
    if iy0 > 0 {
        data[..iy0 * width].fill(0);
    }
    if iy1 < height {
        data[iy1 * width..].fill(0);
    }
    let local_data = local.data();
    for y in iy0..iy1 {
        let row = &mut data[y * width..(y + 1) * width];
        if ix0 > 0 {
            row[..ix0].fill(0);
        }
        if ix1 < width {
            row[ix1..].fill(0);
        }
        let local_row = &local_data[(y - iy0) * local_width..(y - iy0 + 1) * local_width];
        for (dst, &src) in row[ix0..ix1].iter_mut().zip(local_row.iter()) {
            if src == 0 {
                *dst = 0;
            } else if src != 255 {
                *dst = premultiply_mask_byte(*dst, src);
            }
        }
    }
    true
}

struct ContentBounds {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    any: bool,
    unbounded: bool,
}

impl ContentBounds {
    fn new() -> Self {
        Self {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
            any: false,
            unbounded: false,
        }
    }

    fn add_point(&mut self, x: f64, y: f64) {
        if !x.is_finite() || !y.is_finite() {
            self.unbounded = true;
            return;
        }
        self.any = true;
        self.min_x = self.min_x.min(x);
        self.min_y = self.min_y.min(y);
        self.max_x = self.max_x.max(x);
        self.max_y = self.max_y.max(y);
    }

    fn add_local_rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, transform: Transform) {
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
            self.unbounded = true;
            return;
        }
        let (sx, kx, ky, sy, tx, ty) = (
            f64::from(transform.sx),
            f64::from(transform.kx),
            f64::from(transform.ky),
            f64::from(transform.sy),
            f64::from(transform.tx),
            f64::from(transform.ty),
        );
        let (min_x, max_x) = (x0.min(x1), x0.max(x1));
        let (min_y, max_y) = (y0.min(y1), y0.max(y1));
        for (x, y) in [
            (min_x, min_y),
            (max_x, min_y),
            (max_x, max_y),
            (min_x, max_y),
        ] {
            self.add_point(sx * x + kx * y + tx, ky * x + sy * y + ty);
        }
    }
}

fn add_element_content_bounds(
    bounds: &mut ContentBounds,
    element: &PositionedElement,
    transform: Transform,
) {
    if bounds.unbounded {
        return;
    }
    match element {
        PositionedElement::FilledRect { rect, .. } => {
            bounds.add_local_rect(
                rect.x,
                rect.y,
                rect.x + rect.width,
                rect.y + rect.height,
                transform,
            );
        }
        PositionedElement::Line {
            start, end, width, ..
        } => {
            let margin = width.abs() + 1.0;
            bounds.add_local_rect(
                start.x.min(end.x) - margin,
                start.y.min(end.y) - margin,
                start.x.max(end.x) + margin,
                start.y.max(end.y) + margin,
                transform,
            );
        }
        PositionedElement::Text(run) => {
            let advance: f64 = run.advances.iter().sum();
            if !run.font_size.is_finite() || !advance.is_finite() {
                bounds.unbounded = true;
                return;
            }
            let margin = run.font_size.abs().max(1.0) * 2.0;
            bounds.add_local_rect(
                run.origin.x - margin,
                run.origin.y - margin,
                run.origin.x + advance + margin,
                run.origin.y + margin,
                transform,
            );
        }
        PositionedElement::MultilingualText(run) => {
            if !run.is_valid() {
                return;
            }
            let count = run.glyph_ids.len();
            let margin = run.font_size.abs().max(1.0);
            let mut x = run.origin.x;
            let mut y = run.origin.y;
            for index in 0..count {
                let position_x = x + run.x_offsets.get(index).copied().unwrap_or(0.0);
                let position_y = y - run.y_offsets.get(index).copied().unwrap_or(0.0);
                bounds.add_local_rect(
                    position_x - margin,
                    position_y - margin * 1.5,
                    position_x + margin * 2.0,
                    position_y + margin * 1.5,
                    transform,
                );
                x += run.x_advances.get(index).copied().unwrap_or(0.0);
                y -= run.y_advances.get(index).copied().unwrap_or(0.0);
            }
        }
        PositionedElement::Image { rect, .. } => {
            bounds.add_local_rect(
                rect.x,
                rect.y,
                rect.x + rect.width,
                rect.y + rect.height,
                transform,
            );
        }
        PositionedElement::LinkAnnotation { .. } => {}
        PositionedElement::Path(element) => {
            let Some(local) = element.path.bounds() else {
                return;
            };
            let stroke_margin = element
                .stroke
                .as_ref()
                .map_or(0.0, |stroke| stroke.width.abs() * 4.0 + 2.0);
            bounds.add_local_rect(
                local.x - stroke_margin,
                local.y - stroke_margin,
                local.x + local.width + stroke_margin,
                local.y + local.height + stroke_margin,
                transform,
            );
        }
        PositionedElement::Group(group) => {
            if !group.effects.is_empty() {
                bounds.unbounded = true;
                return;
            }
            let child_transform = transform.pre_concat(layout_transform(group.transform));
            for child in &group.children {
                add_element_content_bounds(bounds, child, child_transform);
                if bounds.unbounded {
                    return;
                }
            }
        }
        PositionedElement::MarkedContent { children, .. } => {
            for child in children {
                add_element_content_bounds(bounds, child, transform);
                if bounds.unbounded {
                    return;
                }
            }
        }
        _ => {
            bounds.unbounded = true;
        }
    }
}

/// Conservative pixel box covering a group's children, or None when the caller
/// must scan the whole layer. `Some(None)` means the group paints nothing.
fn group_content_region(
    elements: &[PositionedElement],
    transform: Transform,
    width: u32,
    height: u32,
) -> Option<Option<(usize, usize, usize, usize)>> {
    if width == 0 || height == 0 {
        return Some(None);
    }
    let mut bounds = ContentBounds::new();
    for element in elements {
        add_element_content_bounds(&mut bounds, element, transform);
        if bounds.unbounded {
            return None;
        }
    }
    if !bounds.any {
        return Some(None);
    }
    let max_x = i64::from(width) - 1;
    let max_y = i64::from(height) - 1;
    let x0 = (bounds.min_x.floor() as i64 - 2).clamp(0, max_x);
    let x1 = (bounds.max_x.ceil() as i64 + 2).clamp(0, max_x);
    let y0 = (bounds.min_y.floor() as i64 - 2).clamp(0, max_y);
    let y1 = (bounds.max_y.ceil() as i64 + 2).clamp(0, max_y);
    if x0 > x1 || y0 > y1 {
        return Some(None);
    }
    Some(Some((x0 as usize, y0 as usize, x1 as usize, y1 as usize)))
}

fn render_gaussian_rectangle(
    pixmap: &mut Pixmap,
    bounds: oxml_layout::Rect,
    offset: (f64, f64),
    blur: f64,
    color: oxml_layout::Color,
    rotate_with_shape: bool,
    transform: Transform,
) {
    let a = f64::from(transform.sx);
    let b = f64::from(transform.ky);
    let c = f64::from(transform.kx);
    let d = f64::from(transform.sy);
    let scale = a.hypot(b);
    let cross_scale = c.hypot(d);
    let [right, bottom] = [bounds.x + bounds.width, bounds.y + bounds.height];
    if ![
        a,
        b,
        c,
        d,
        scale,
        cross_scale,
        bounds.x,
        bounds.y,
        right,
        bottom,
        offset.0,
        offset.1,
        blur,
        color.r,
        color.g,
        color.b,
        color.a,
    ]
    .into_iter()
    .all(f64::is_finite)
        || bounds.width <= 0.0
        || bounds.height <= 0.0
        || blur < 0.0
        || scale == 0.0
        || (scale - cross_scale).abs() > scale * 1e-6
        || (a * c + b * d).abs() > scale * scale * 1e-6
    {
        return;
    }
    let (dx, dy) = if rotate_with_shape {
        (a * offset.0 + c * offset.1, b * offset.0 + d * offset.1)
    } else {
        (scale * offset.0, scale * offset.1)
    };
    let e = f64::from(transform.tx) + dx;
    let f = f64::from(transform.ty) + dy;
    let radius = blur * scale;
    let physical = oxml_layout::Transform { a, b, c, d, e, f }.transform_rect_bbox(bounds);
    let edges = [
        physical.x - radius,
        physical.y - radius,
        physical.x + physical.width + radius,
        physical.y + physical.height + radius,
    ];
    if !edges.into_iter().all(f64::is_finite) || !e.is_finite() || !f.is_finite() {
        return;
    }
    let color_u8 = |value: f64| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    let sigma = blur / 3.0;
    if radius == 0.0 || sigma == 0.0 {
        let Some(rect) = tiny_skia::Rect::from_xywh(
            bounds.x as f32,
            bounds.y as f32,
            bounds.width as f32,
            bounds.height as f32,
        ) else {
            return;
        };
        let mut paint = Paint {
            anti_alias: true,
            ..Paint::default()
        };
        paint.set_color_rgba8(
            color_u8(color.r),
            color_u8(color.g),
            color_u8(color.b),
            color_u8(color.a),
        );
        pixmap.fill_rect(
            rect,
            &paint,
            Transform::from_row(
                transform.sx,
                transform.ky,
                transform.kx,
                transform.sy,
                e as f32,
                f as f32,
            ),
            None,
        );
        return;
    }

    let left_px = edges[0].floor().clamp(0.0, f64::from(pixmap.width())) as usize;
    let top_px = edges[1].floor().clamp(0.0, f64::from(pixmap.height())) as usize;
    let right_px = edges[2].ceil().clamp(0.0, f64::from(pixmap.width())) as usize;
    let bottom_px = edges[3].ceil().clamp(0.0, f64::from(pixmap.height())) as usize;
    let stride = pixmap.width() as usize;
    let determinant = a * d - b * c;
    if determinant == 0.0 || !determinant.is_finite() {
        return;
    }
    let alpha = color.a.clamp(0.0, 1.0);
    let rgb = [color.r, color.g, color.b].map(|channel| channel.clamp(0.0, 1.0));
    let pixels = pixmap.data_mut();
    for y in top_px..bottom_px {
        let cy = y as f64 + 0.5;
        for x in left_px..right_px {
            let cx = x as f64 + 0.5;
            if cx < edges[0] || cx >= edges[2] || cy < edges[1] || cy >= edges[3] {
                continue;
            }
            let local_x = (d * (cx - e) - c * (cy - f)) / determinant;
            let local_y = (a * (cy - f) - b * (cx - e)) / determinant;
            let coverage_x = Effect::gaussian_edge_cdf((right - local_x) / sigma)
                - Effect::gaussian_edge_cdf((bounds.x - local_x) / sigma);
            let coverage_y = Effect::gaussian_edge_cdf((bottom - local_y) / sigma)
                - Effect::gaussian_edge_cdf((bounds.y - local_y) / sigma);
            let index = y * stride + x;
            let opacity = (coverage_x * coverage_y * alpha).clamp(0.0, 1.0);
            let source_alpha = color_u8(opacity);
            if source_alpha == 0 {
                continue;
            }
            let pixel = &mut pixels[index * 4..index * 4 + 4];
            let keep = 255 - u16::from(source_alpha);
            for (i, dst) in pixel.iter_mut().enumerate() {
                let src = if i < 3 {
                    (rgb[i] * f64::from(source_alpha)).round() as u16
                } else {
                    u16::from(source_alpha)
                };
                *dst = (src + (u16::from(*dst) * keep + 127) / 255).min(255) as u8;
            }
        }
    }
}

fn box_blur_alpha(alpha: &mut [u8], width: usize, height: usize, radius: usize) {
    if radius == 0 || width == 0 || height == 0 {
        return;
    }
    let mut horizontal = vec![0_u8; alpha.len()];
    let mut prefix = vec![0_u64; width.max(height) + 1];
    let diameter = radius.saturating_mul(2).saturating_add(1) as u64;

    for y in 0..height {
        let row = &alpha[y * width..(y + 1) * width];
        let target = &mut horizontal[y * width..(y + 1) * width];
        prefix[0] = 0;
        for (index, value) in row.iter().enumerate() {
            prefix[index + 1] = prefix[index] + u64::from(*value);
        }
        for (x, target) in target.iter_mut().enumerate() {
            let left = x.saturating_sub(radius);
            let right = (x + radius + 1).min(width);
            *target = ((prefix[right] - prefix[left]) / diameter) as u8;
        }
    }

    for x in 0..width {
        prefix[0] = 0;
        for y in 0..height {
            prefix[y + 1] = prefix[y] + u64::from(horizontal[y * width + x]);
        }
        for y in 0..height {
            let top = y.saturating_sub(radius);
            let bottom = (y + radius + 1).min(height);
            alpha[y * width + x] = ((prefix[bottom] - prefix[top]) / diameter) as u8;
        }
    }
}

fn render_path(
    pixmap: &mut Pixmap,
    path: &LayoutPath,
    fill: Option<&LayoutPaint>,
    stroke: Option<&LayoutStroke>,
    transform: Transform,
    mask: Option<&Mask>,
) {
    let built = build_path(path);
    let Some(path_geometry) = built else {
        return;
    };
    let fill_texture = fill.and_then(grid_texture);
    if let Some(paint) =
        fill.and_then(|paint| raster_paint_with_texture(paint, fill_texture.as_ref()))
    {
        let paint_mask =
            fill.and_then(|paint| gradient_domain_mask(pixmap, paint, transform, mask));
        let fast_filled = paint_mask.is_none()
            && mask.is_none()
            && fill.is_some_and(|paint| {
                try_fill_linear_gradient_fast(
                    pixmap,
                    &path_geometry,
                    path.fill_rule,
                    paint,
                    transform,
                )
            });
        if !fast_filled {
            pixmap.fill_path(
                &path_geometry,
                &paint,
                fill_rule(path.fill_rule),
                transform,
                paint_mask.as_ref().or(mask),
            );
        }
    }
    let stroke_texture = stroke.and_then(|stroke| grid_texture(&stroke.paint));
    if let Some(stroke) = stroke
        && let Some(paint) = raster_paint_with_texture(&stroke.paint, stroke_texture.as_ref())
    {
        let paint_mask = gradient_domain_mask(pixmap, &stroke.paint, transform, mask);
        let stroke = raster_stroke(stroke);
        pixmap.stroke_path(
            &path_geometry,
            &paint,
            &stroke,
            transform,
            paint_mask.as_ref().or(mask),
        );
    }
}

fn build_path(path: &LayoutPath) -> Option<tiny_skia::Path> {
    let mut builder = PathBuilder::new();
    for command in &path.commands {
        match command {
            PathCommand::MoveTo(point) => builder.move_to(point.x as f32, point.y as f32),
            PathCommand::LineTo(point) => builder.line_to(point.x as f32, point.y as f32),
            PathCommand::CurveTo { c1, c2, to } => builder.cubic_to(
                c1.x as f32,
                c1.y as f32,
                c2.x as f32,
                c2.y as f32,
                to.x as f32,
                to.y as f32,
            ),
            PathCommand::Close => builder.close(),
        }
    }
    builder.finish()
}

#[derive(Clone, Copy)]
struct FastGradientSample {
    pos: f32,
    color: [f32; 4],
}

struct FastLinearGradient {
    ts: Transform,
    t_values: Vec<f32>,
    factors: Vec<[f32; 4]>,
    biases: Vec<[f32; 4]>,
}

/// Byte-exact fast path for opaque pad-mode linear gradients whose `draw_pixmap`-free
/// tiny-skia pipeline would otherwise execute the general multi-stop gradient stage
/// (a per-pixel linear scan over every stop). This replicates tiny-skia's lowp
/// pipeline (seed -> transform -> gradient lookup -> coverage blend with the existing
/// destination) while using a binary search for the stop index, and obtains the exact
/// anti-aliasing coverage from tiny-skia's own mask rasterizer.
fn try_fill_linear_gradient_fast(
    pixmap: &mut Pixmap,
    path: &tiny_skia::Path,
    rule: oxml_layout::FillRule,
    paint: &LayoutPaint,
    transform: Transform,
) -> bool {
    let LayoutPaint::Linear {
        start,
        end,
        stops,
        extend,
    } = paint
    else {
        return false;
    };
    if *extend != (true, true) {
        return false;
    }
    let pixmap_w = pixmap.width();
    let pixmap_h = pixmap.height();
    // tiny-skia tiles large targets, which shifts shader coordinate rounding.
    if pixmap_w > 8191 || pixmap_h > 8191 {
        return false;
    }

    let local_bounds = path.bounds();
    let limit = 8.0e37_f32;
    if !(local_bounds.left() >= -limit
        && local_bounds.top() >= -limit
        && local_bounds.right() <= limit
        && local_bounds.bottom() <= limit)
    {
        return false;
    }
    if local_bounds.width().abs() <= 1.0 / 4096.0 || local_bounds.height().abs() <= 1.0 / 4096.0 {
        return false;
    }

    let start_x = start.x as f32;
    let start_y = start.y as f32;
    let end_x = end.x as f32;
    let end_y = end.y as f32;
    let vx = end_x - start_x;
    let vy = end_y - start_y;
    let mag2 = vx * vx + vy * vy;
    let mag = if mag2.is_finite() {
        mag2.sqrt()
    } else {
        let xx = f64::from(vx);
        let yy = f64::from(vy);
        (xx * xx + yy * yy).sqrt() as f32
    };
    if !mag.is_finite() || mag.abs() <= 1.0 / 32768.0 {
        return false;
    }
    let inv_len = 1.0_f32 / mag;
    let unit_x = vx * inv_len;
    let unit_y = vy * inv_len;
    let sin = -unit_y;
    let cos = unit_x;
    let cos_inv = 1.0 - cos;
    let unit_tx = sin * start_y + cos_inv * start_x;
    let unit_ty = (-sin) * start_x + cos_inv * start_y;
    let mut unit_ts = Transform::from_row(cos, sin, -sin, cos, unit_tx, unit_ty);
    unit_ts = unit_ts.post_translate(-start_x, -start_y);
    unit_ts = unit_ts.post_scale(inv_len, inv_len);
    let Some(inv_ts) = transform.invert() else {
        return false;
    };
    let ts = inv_ts.post_concat(unit_ts);

    let mut raw: Vec<(f64, oxml_layout::Color)> = stops
        .iter()
        .map(|stop| {
            let offset = if stop.offset.is_nan() {
                0.0
            } else {
                stop.offset.clamp(0.0, 1.0)
            };
            (offset, stop.color)
        })
        .collect();
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut dedup: Vec<(f64, oxml_layout::Color)> = Vec::with_capacity(raw.len());
    for stop in raw {
        if let Some(previous) = dedup.last_mut()
            && previous.0 == stop.0
        {
            *previous = stop;
        } else {
            dedup.push(stop);
        }
    }
    if dedup.len() <= 2 {
        return false;
    }
    let mut samples: Vec<FastGradientSample> = Vec::with_capacity(dedup.len());
    for (offset, color) in dedup {
        let skia = skia_color(color);
        if !skia.is_opaque() {
            return false;
        }
        let pos = offset as f32;
        if !pos.is_finite() {
            return false;
        }
        samples.push(FastGradientSample {
            pos,
            color: [skia.red(), skia.green(), skia.blue(), skia.alpha()],
        });
    }
    if samples[0].pos != 0.0 {
        let first = samples[0];
        samples.insert(
            0,
            FastGradientSample {
                pos: 0.0,
                color: first.color,
            },
        );
    }
    if samples[samples.len() - 1].pos != 1.0 {
        let last = samples[samples.len() - 1];
        samples.push(FastGradientSample {
            pos: 1.0,
            color: last.color,
        });
    }
    // Replicate tiny-skia's pinning/clamping of gradient stop positions.
    let mut prev = 0.0_f32;
    for i in 1..samples.len() {
        let current = if i + 1 == samples.len() {
            1.0
        } else {
            1.0_f32.min(samples[i].pos).max(prev)
        };
        samples[i].pos = current;
        prev = current;
    }

    let len = samples.len();
    let first_stop = if samples[0].color != samples[1].color {
        0
    } else {
        1
    };
    let last_stop = if samples[len - 2].color != samples[len - 1].color {
        len - 1
    } else {
        len - 2
    };

    let mut t_values: Vec<f32> = Vec::with_capacity(len + 1);
    let mut factors: Vec<[f32; 4]> = Vec::with_capacity(len + 1);
    let mut biases: Vec<[f32; 4]> = Vec::with_capacity(len + 1);
    t_values.push(0.0);
    factors.push([0.0; 4]);
    biases.push(samples[first_stop].color);
    let mut t_l = samples[first_stop].pos;
    let mut c_l = samples[first_stop].color;
    for i in first_stop..last_stop {
        let t_r = samples[i + 1].pos;
        let c_r = samples[i + 1].color;
        if t_l < t_r {
            let dt = t_r - t_l;
            let f = [
                (c_r[0] - c_l[0]) / dt,
                (c_r[1] - c_l[1]) / dt,
                (c_r[2] - c_l[2]) / dt,
                (c_r[3] - c_l[3]) / dt,
            ];
            let b = [
                c_l[0] - f[0] * t_l,
                c_l[1] - f[1] * t_l,
                c_l[2] - f[2] * t_l,
                c_l[3] - f[3] * t_l,
            ];
            factors.push(f);
            biases.push(b);
            t_values.push(t_l.clamp(0.0, 1.0));
        }
        t_l = t_r;
        c_l = c_r;
    }
    factors.push([0.0; 4]);
    biases.push(c_l);
    t_values.push(t_l.clamp(0.0, 1.0));
    let gradient = FastLinearGradient {
        ts,
        t_values,
        factors,
        biases,
    };

    let Some(transformed) = path.clone().transform(transform) else {
        return false;
    };
    let bounds = transformed.bounds();
    if !(bounds.left().is_finite()
        && bounds.top().is_finite()
        && bounds.right().is_finite()
        && bounds.bottom().is_finite())
    {
        return false;
    }
    let x0 = (bounds.left().floor() as i64 - 1).clamp(0, i64::from(pixmap_w) - 1) as u32;
    let y0 = (bounds.top().floor() as i64 - 1).clamp(0, i64::from(pixmap_h) - 1) as u32;
    let x1 = (bounds.right().ceil() as i64 + 1).clamp(0, i64::from(pixmap_w)) as u32;
    let y1 = (bounds.bottom().ceil() as i64 + 1).clamp(0, i64::from(pixmap_h)) as u32;
    if x0 >= x1 || y0 >= y1 {
        return true;
    }
    let Some(mut mask) = Mask::new(pixmap_w, pixmap_h) else {
        return false;
    };
    mask.fill_path(&transformed, fill_rule(rule), true, Transform::identity());
    let coverage = mask.data();
    let width = pixmap_w as usize;
    let data = pixmap.data_mut();
    let thresholds = &gradient.t_values[1..];
    let ts = gradient.ts;
    if !(ts.sx.is_finite() && ts.kx.is_finite() && ts.tx.is_finite()) {
        return false;
    }
    let positive = ts.sx >= 0.0;
    for py in y0..y1 {
        let row_offset = py as usize * width;
        let yf = py as f32 + 0.5;
        let inner_y = yf * ts.kx + ts.tx;
        // Along a row `t` moves monotonically, so the stop segment index only
        // advances (or retreats) instead of repeating a binary search.
        let mut idx = if positive { 0 } else { thresholds.len() };
        for px in x0..x1 {
            let cov = coverage[row_offset + px as usize];
            if cov == 0 {
                continue;
            }
            let xf = px as f32 + 0.5;
            let t = xf * ts.sx + inner_y;
            let current_idx = if t.is_nan() {
                0
            } else {
                if positive {
                    while idx < thresholds.len() && t >= thresholds[idx] {
                        idx += 1;
                    }
                } else {
                    while idx > 0 && t < thresholds[idx - 1] {
                        idx -= 1;
                    }
                }
                idx
            };
            let f = gradient.factors[current_idx];
            let b = gradient.biases[current_idx];
            let r = ((t * f[0] + b[0]).max(0.0).min(1.0) * 255.0 + 0.5) as u32;
            let g = ((t * f[1] + b[1]).max(0.0).min(1.0) * 255.0 + 0.5) as u32;
            let bl = ((t * f[2] + b[2]).max(0.0).min(1.0) * 255.0 + 0.5) as u32;
            let a = ((t * f[3] + b[3]) * 255.0 + 0.5) as u32;
            let offset = (row_offset + px as usize) * 4;
            if cov == 255 {
                data[offset] = r as u8;
                data[offset + 1] = g as u8;
                data[offset + 2] = bl as u8;
                data[offset + 3] = a as u8;
                continue;
            }
            let c = ((f32::from(cov) * (1.0_f32 / 255.0)) * 255.0 + 0.5) as u32;
            let inv_c = 255 - c;
            let dr = u32::from(data[offset]);
            let dg = u32::from(data[offset + 1]);
            let db = u32::from(data[offset + 2]);
            let da = u32::from(data[offset + 3]);
            data[offset] = ((dr * inv_c + r * c + 255) >> 8) as u8;
            data[offset + 1] = ((dg * inv_c + g * c + 255) >> 8) as u8;
            data[offset + 2] = ((db * inv_c + bl * c + 255) >> 8) as u8;
            data[offset + 3] = ((da * inv_c + a * c + 255) >> 8) as u8;
        }
    }
    true
}

fn fill_rule(rule: oxml_layout::FillRule) -> FillRule {
    match rule {
        oxml_layout::FillRule::NonZero => FillRule::Winding,
        oxml_layout::FillRule::EvenOdd => FillRule::EvenOdd,
    }
}

fn grid_texture(paint: &LayoutPaint) -> Option<Pixmap> {
    let LayoutPaint::Grid {
        bounds,
        columns,
        rows,
        colors,
    } = paint
    else {
        return None;
    };
    oxml_layout::Paint::grid(*bounds, *columns, *rows, colors.clone())?;
    let mut pixmap = Pixmap::new(u32::from(*columns), u32::from(*rows))?;
    for (pixel, color) in pixmap.pixels_mut().iter_mut().zip(colors) {
        let a = (color.a * 255.0).round() as u8;
        *pixel = tiny_skia::PremultipliedColorU8::from_rgba(
            (color.r * f64::from(a)).round() as u8,
            (color.g * f64::from(a)).round() as u8,
            (color.b * f64::from(a)).round() as u8,
            a,
        )?;
    }
    Some(pixmap)
}

fn raster_paint_with_texture<'a>(
    paint: &LayoutPaint,
    texture: Option<&'a Pixmap>,
) -> Option<Paint<'a>> {
    if let LayoutPaint::Grid {
        bounds,
        columns,
        rows,
        ..
    } = paint
    {
        let texture = texture?;
        let transform = Transform::from_row(
            (bounds.width / f64::from(*columns)) as f32,
            0.0,
            0.0,
            (bounds.height / f64::from(*rows)) as f32,
            bounds.x as f32,
            bounds.y as f32,
        );
        return Some(Paint {
            shader: tiny_skia::Pattern::new(
                texture.as_ref(),
                tiny_skia::SpreadMode::Repeat,
                tiny_skia::FilterQuality::Nearest,
                1.0,
                transform,
            ),
            ..Paint::default()
        });
    }
    raster_paint(paint)
}

fn raster_paint(paint: &LayoutPaint) -> Option<Paint<'static>> {
    match paint {
        LayoutPaint::Solid(color) => Some(solid_paint(*color)),
        LayoutPaint::Linear {
            start, end, stops, ..
        } => {
            let shader = tiny_skia::LinearGradient::new(
                tiny_skia::Point::from_xy(start.x as f32, start.y as f32),
                tiny_skia::Point::from_xy(end.x as f32, end.y as f32),
                gradient_stops(stops),
                tiny_skia::SpreadMode::Pad,
                Transform::identity(),
            )?;
            Some(Paint {
                shader,
                ..Paint::default()
            })
        }
        LayoutPaint::Radial {
            center,
            radius,
            focal,
            stops,
            ..
        } => {
            let shader = tiny_skia::RadialGradient::new(
                tiny_skia::Point::from_xy(focal.x as f32, focal.y as f32),
                0.0,
                tiny_skia::Point::from_xy(center.x as f32, center.y as f32),
                *radius as f32,
                gradient_stops(stops),
                tiny_skia::SpreadMode::Pad,
                Transform::identity(),
            )?;
            Some(Paint {
                shader,
                ..Paint::default()
            })
        }
        LayoutPaint::Tile { .. } | LayoutPaint::Grid { .. } => None,
    }
}

fn gradient_domain_mask(
    pixmap: &Pixmap,
    paint: &LayoutPaint,
    transform: Transform,
    parent: Option<&Mask>,
) -> Option<Mask> {
    let path = match paint {
        LayoutPaint::Linear {
            start, end, extend, ..
        } if *extend != (true, true) => linear_domain_path(
            pixmap.width(),
            pixmap.height(),
            *start,
            *end,
            *extend,
            transform,
        )?,
        LayoutPaint::Radial {
            center,
            radius,
            extend,
            ..
        } if !extend.1 => build_path(&LayoutPath::ellipse(oxml_layout::Rect {
            x: center.x - radius,
            y: center.y - radius,
            width: radius * 2.0,
            height: radius * 2.0,
        }))?,
        _ => return None,
    };
    let mut domain = match parent {
        Some(parent) => parent.clone(),
        None => Mask::new(pixmap.width(), pixmap.height())?,
    };
    if parent.is_some() {
        domain.intersect_path(&path, FillRule::Winding, true, transform);
    } else {
        domain.fill_path(&path, FillRule::Winding, true, transform);
    }
    Some(domain)
}

fn linear_domain_path(
    width: u32,
    height: u32,
    start: oxml_layout::Point,
    end: oxml_layout::Point,
    extend: (bool, bool),
    transform: Transform,
) -> Option<tiny_skia::Path> {
    let inverse = transform.invert()?;
    let mut corners = [
        tiny_skia::Point::from_xy(0.0, 0.0),
        tiny_skia::Point::from_xy(width as f32, 0.0),
        tiny_skia::Point::from_xy(width as f32, height as f32),
        tiny_skia::Point::from_xy(0.0, height as f32),
    ];
    inverse.map_points(&mut corners);

    let dx = (end.x - start.x) as f32;
    let dy = (end.y - start.y) as f32;
    let length_squared = dx * dx + dy * dy;
    if !length_squared.is_finite() || length_squared <= f32::EPSILON {
        return None;
    }
    let length = length_squared.sqrt();
    let normal_x = -dy / length;
    let normal_y = dx / length;
    let mut min_t = f32::INFINITY;
    let mut max_t = f32::NEG_INFINITY;
    let mut min_normal = f32::INFINITY;
    let mut max_normal = f32::NEG_INFINITY;
    for corner in corners {
        let x = corner.x - start.x as f32;
        let y = corner.y - start.y as f32;
        let t = (x * dx + y * dy) / length_squared;
        let normal = x * normal_x + y * normal_y;
        min_t = min_t.min(t);
        max_t = max_t.max(t);
        min_normal = min_normal.min(normal);
        max_normal = max_normal.max(normal);
    }
    let min_t = if extend.0 { min_t - 1.0 } else { 0.0 };
    let max_t = if extend.1 { max_t + 1.0 } else { 1.0 };
    let min_normal = min_normal - 1.0;
    let max_normal = max_normal + 1.0;
    let point = |t: f32, normal: f32| {
        tiny_skia::Point::from_xy(
            start.x as f32 + dx * t + normal_x * normal,
            start.y as f32 + dy * t + normal_y * normal,
        )
    };
    let mut builder = PathBuilder::new();
    let first = point(min_t, min_normal);
    builder.move_to(first.x, first.y);
    for corner in [
        point(max_t, min_normal),
        point(max_t, max_normal),
        point(min_t, max_normal),
    ] {
        builder.line_to(corner.x, corner.y);
    }
    builder.close();
    builder.finish()
}

fn gradient_stops(stops: &[oxml_layout::GradientStop]) -> Vec<tiny_skia::GradientStop> {
    let mut normalized: Vec<(f64, oxml_layout::Color)> = stops
        .iter()
        .map(|stop| {
            let offset = if stop.offset.is_nan() {
                0.0
            } else {
                stop.offset.clamp(0.0, 1.0)
            };
            (offset, stop.color)
        })
        .collect();
    normalized.sort_by(|left, right| left.0.total_cmp(&right.0));

    let mut deduplicated: Vec<(f64, oxml_layout::Color)> = Vec::with_capacity(normalized.len());
    for stop in normalized {
        if let Some(previous) = deduplicated.last_mut()
            && previous.0 == stop.0
        {
            *previous = stop;
        } else {
            deduplicated.push(stop);
        }
    }

    deduplicated
        .into_iter()
        .map(|(offset, color)| tiny_skia::GradientStop::new(offset as f32, skia_color(color)))
        .collect()
}

fn solid_paint(color: oxml_layout::Color) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(
        (color.r.clamp(0.0, 1.0) * 255.0) as u8,
        (color.g.clamp(0.0, 1.0) * 255.0) as u8,
        (color.b.clamp(0.0, 1.0) * 255.0) as u8,
        (color.a.clamp(0.0, 1.0) * 255.0) as u8,
    );
    paint
}

fn skia_color(color: oxml_layout::Color) -> tiny_skia::Color {
    tiny_skia::Color::from_rgba(
        color.r.clamp(0.0, 1.0) as f32,
        color.g.clamp(0.0, 1.0) as f32,
        color.b.clamp(0.0, 1.0) as f32,
        color.a.clamp(0.0, 1.0) as f32,
    )
    .unwrap_or(tiny_skia::Color::TRANSPARENT)
}

fn raster_stroke(stroke: &LayoutStroke) -> Stroke {
    Stroke {
        width: stroke.width as f32,
        line_cap: match stroke.cap {
            LineCap::Butt => tiny_skia::LineCap::Butt,
            LineCap::Round => tiny_skia::LineCap::Round,
            LineCap::Square => tiny_skia::LineCap::Square,
        },
        line_join: match stroke.join {
            LineJoin::Miter => tiny_skia::LineJoin::Miter,
            LineJoin::Round => tiny_skia::LineJoin::Round,
            LineJoin::Bevel => tiny_skia::LineJoin::Bevel,
        },
        dash: stroke.dash.as_ref().and_then(|dash| {
            StrokeDash::new(dash.iter().map(|value| *value as f32).collect(), 0.0)
        }),
        ..Stroke::default()
    }
}

fn layout_transform(transform: oxml_layout::Transform) -> Transform {
    Transform::from_row(
        transform.a as f32,
        transform.b as f32,
        transform.c as f32,
        transform.d as f32,
        transform.e as f32,
        transform.f as f32,
    )
}

/// Render a glyph run by extracting glyph outlines from the font.
fn render_glyph_run(
    pixmap: &mut Pixmap,
    glyph_run: &oxml_layout::GlyphRun,
    font_data: &oxml_layout::FontData,
    transform: Transform,
    mask: Option<&Mask>,
) {
    render_positioned_glyph_run(pixmap, glyph_run, font_data, transform, mask, &[], &[], &[]);
}

#[allow(clippy::too_many_arguments)]
fn render_positioned_glyph_run(
    pixmap: &mut Pixmap,
    glyph_run: &oxml_layout::GlyphRun,
    font_data: &oxml_layout::FontData,
    transform: Transform,
    mask: Option<&Mask>,
    x_offsets: &[f64],
    y_offsets: &[f64],
    y_advances: &[f64],
) {
    let face_opt = crate::font::instanced_face(font_data);
    let Some(face) = face_opt else {
        return;
    };

    let upem = face.units_per_em() as f64;
    let scale = glyph_run.font_size / upem;

    let mut paint = Paint::default();
    paint.set_color_rgba8(
        (glyph_run.color.r * 255.0) as u8,
        (glyph_run.color.g * 255.0) as u8,
        (glyph_run.color.b * 255.0) as u8,
        (glyph_run.color.a * 255.0) as u8,
    );
    paint.anti_alias = true;

    let mut x = glyph_run.origin.x;
    let mut y = glyph_run.origin.y;

    for (i, &glyph_id) in glyph_run.glyph_ids.iter().enumerate() {
        let gid = ttf_parser::GlyphId(glyph_id);

        // Build path from glyph outline
        let mut builder = GlyphPathBuilder::new();
        let outlined = face.outline_glyph(gid, &mut builder);
        let outlined_path = if outlined.is_some() {
            builder.finish()
        } else {
            None
        };
        if let Some(path) = outlined_path {
            // Transform: translate to glyph position, scale from font units to points,
            // and flip Y (font coordinates are Y-up, pixmap is Y-down)
            let position_x = x + x_offsets.get(i).copied().unwrap_or(0.0);
            let position_y = y - y_offsets.get(i).copied().unwrap_or(0.0);
            let glyph_transform = if font_data.synthetic_italic {
                transform
                    .pre_translate(glyph_run.origin.x as f32, glyph_run.origin.y as f32)
                    .pre_concat(Transform::from_row(1.0, 0.0, -0.212_556_56, 1.0, 0.0, 0.0))
                    .pre_translate(
                        (position_x - glyph_run.origin.x) as f32,
                        (position_y - glyph_run.origin.y) as f32,
                    )
            } else {
                transform.pre_translate(position_x as f32, position_y as f32)
            };
            let outline_transform = glyph_transform.pre_scale(scale as f32, -(scale as f32));
            if let Some(transformed_path) = path.clone().transform(outline_transform) {
                let effective_mask = clip_for_path(mask, &transformed_path, &paint, 2.0);
                pixmap.fill_path(
                    &transformed_path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    effective_mask,
                );
            }
            if font_data.synthetic_bold
                && let Some(path) =
                    path.transform(Transform::from_scale(scale as f32, scale as f32))
            {
                // Round joins use a fixed path-unit tolerance in tiny-skia.
                // Stroke in points so the tolerance matches other painted paths.
                let stroke = Stroke {
                    width: glyph_run.font_size as f32 * font_data.synthetic_bold_stroke_em,
                    line_cap: tiny_skia::LineCap::Round,
                    line_join: tiny_skia::LineJoin::Round,
                    ..Stroke::default()
                };
                let stroke_transform = glyph_transform.pre_scale(1.0, -1.0);
                let effective_mask =
                    path.clone()
                        .transform(stroke_transform)
                        .map_or(mask, |bounds_path| {
                            clip_for_path(mask, &bounds_path, &paint, stroke.width * 8.0 + 4.0)
                        });
                pixmap.stroke_path(&path, &paint, &stroke, stroke_transform, effective_mask);
            }
        }

        if i < glyph_run.advances.len() {
            x += glyph_run.advances[i];
        }
        y -= y_advances.get(i).copied().unwrap_or(0.0);
    }
}

/// Convert a glyph outline to a tiny-skia Path.
struct GlyphPathBuilder {
    pb: PathBuilder,
}

impl GlyphPathBuilder {
    fn new() -> Self {
        GlyphPathBuilder {
            pb: PathBuilder::new(),
        }
    }

    fn finish(self) -> Option<tiny_skia::Path> {
        self.pb.finish()
    }
}

impl ttf_parser::OutlineBuilder for GlyphPathBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        self.pb.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.pb.line_to(x, y);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.pb.quad_to(x1, y1, x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.pb.cubic_to(x1, y1, x2, y2, x, y);
    }

    fn close(&mut self) {
        self.pb.close();
    }
}

/// Snaps an axis-aligned image destination to whole device pixels, the way
/// the reference PDF rasterizer expands image rectangles to integer bounds.
/// The snapped rectangle is not clipped to the page: resampling must keep the
/// image scale before the canvas clips the painted pixels.
fn snapped_image_rect(
    rect: &oxml_layout::Rect,
    transform: Transform,
) -> Option<(i32, i32, u32, u32)> {
    if transform.kx != 0.0 || transform.ky != 0.0 || transform.sx <= 0.0 || transform.sy <= 0.0 {
        return None;
    }
    let x0 = transform.sx * rect.x as f32 + transform.tx;
    let y0 = transform.sy * rect.y as f32 + transform.ty;
    let x1 = transform.sx * (rect.x + rect.width) as f32 + transform.tx;
    let y1 = transform.sy * (rect.y + rect.height) as f32 + transform.ty;
    if ![x0, y0, x1, y1].into_iter().all(f32::is_finite) {
        return None;
    }
    let left = x0.floor();
    let top = y0.floor();
    let right = x1.ceil();
    let bottom = y1.ceil();
    let width = right - left;
    let height = bottom - top;
    if width < 1.0 || height < 1.0 || width > 65_535.0 || height > 65_535.0 {
        return None;
    }
    Some((left as i32, top as i32, width as u32, height as u32))
}

/// Triangle filter weights for one axis of a separable image resample. The
/// support is one destination pixel on each side, so upscaling is bilinear
/// and downscaling widens the tent over the covered source pixels.
#[cfg(test)]
fn tent_weights(src: usize, dst: usize) -> Vec<Vec<(u32, f32)>> {
    let scale = src as f32 / dst as f32;
    let radius = scale.max(1.0);
    let mut out = Vec::with_capacity(dst);
    for index in 0..dst {
        let center = (index as f32 + 0.5) * scale;
        let low = (center - radius - 0.5).floor() as isize + 1;
        let high = (center + radius - 0.5).ceil() as isize - 1;
        let mut taps = Vec::new();
        let mut sum = 0.0f32;
        for k in low..=high {
            if k < 0 || k >= src as isize {
                continue;
            }
            let distance = ((k as f32 + 0.5) - center).abs() / radius;
            if distance >= 1.0 {
                continue;
            }
            let weight = 1.0 - distance;
            taps.push((k as u32, weight));
            sum += weight;
        }
        if taps.is_empty() {
            let nearest = ((center - 0.5).round() as isize).clamp(0, src as isize - 1) as u32;
            taps.push((nearest, 1.0));
        } else {
            for (_, weight) in taps.iter_mut() {
                *weight /= sum;
            }
        }
        out.push(taps);
    }
    out
}

/// Flat per-output-index tap table: `taps[offsets[i]..offsets[i + 1]]`.
struct TentWeights {
    offsets: Vec<u32>,
    taps: Vec<(u32, f32)>,
}

impl TentWeights {
    fn build(src: usize, dst: usize) -> Self {
        let scale = src as f32 / dst as f32;
        let radius = scale.max(1.0);
        let mut offsets = Vec::with_capacity(dst + 1);
        let mut taps = Vec::with_capacity(dst * 2);
        for index in 0..dst {
            offsets.push(taps.len() as u32);
            let center = (index as f32 + 0.5) * scale;
            let low = (center - radius - 0.5).floor() as isize + 1;
            let high = (center + radius - 0.5).ceil() as isize - 1;
            let start = taps.len();
            let mut sum = 0.0f32;
            for k in low..=high {
                if k < 0 || k >= src as isize {
                    continue;
                }
                let distance = ((k as f32 + 0.5) - center).abs() / radius;
                if distance >= 1.0 {
                    continue;
                }
                let weight = 1.0 - distance;
                taps.push((k as u32, weight));
                sum += weight;
            }
            if taps.len() == start {
                let nearest = ((center - 0.5).round() as isize).clamp(0, src as isize - 1) as u32;
                taps.push((nearest, 1.0));
            } else {
                for (_, weight) in taps[start..].iter_mut() {
                    *weight /= sum;
                }
            }
        }
        offsets.push(taps.len() as u32);
        Self { offsets, taps }
    }

    #[inline(always)]
    fn get(&self, index: usize) -> &[(u32, f32)] {
        let start = self.offsets[index] as usize;
        let end = self.offsets[index + 1] as usize;
        &self.taps[start..end]
    }
}

/// Accumulate one source row's horizontal tent taps into four f32 channels.
/// Each channel adds `byte * weight` in tap order so results match the scalar
/// reference bit for bit.
#[cfg(target_arch = "x86_64")]
#[inline]
fn accumulate_taps(row: &[u8], taps: &[(u32, f32)], out: &mut [f32]) {
    // SAFETY: `taps` reference pixels inside `row`, and `out` holds 4 floats.
    unsafe { accumulate_taps_sse2(row.as_ptr(), taps, out.as_mut_ptr()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn accumulate_taps_sse2(row: *const u8, taps: &[(u32, f32)], out: *mut f32) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let mut accumulator = _mm_setzero_ps();
    for &(sx, weight) in taps {
        let raw = unsafe { std::ptr::read_unaligned(row.add(sx as usize * 4) as *const i32) };
        let bytes = _mm_cvtsi32_si128(raw);
        let lanes = _mm_cvtepi32_ps(_mm_unpacklo_epi16(_mm_unpacklo_epi8(bytes, zero), zero));
        accumulator = _mm_add_ps(accumulator, _mm_mul_ps(lanes, _mm_set1_ps(weight)));
    }
    unsafe { _mm_storeu_ps(out, accumulator) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn accumulate_taps(row: &[u8], taps: &[(u32, f32)], out: &mut [f32]) {
    // SAFETY: `taps` reference pixels inside `row`, and `out` holds 4 floats.
    unsafe { accumulate_taps_neon(row.as_ptr(), taps, out.as_mut_ptr()) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_taps_neon(row: *const u8, taps: &[(u32, f32)], out: *mut f32) {
    use std::arch::aarch64::*;
    let mut accumulator = vdupq_n_f32(0.0);
    for &(sx, weight) in taps {
        let raw = unsafe { std::ptr::read_unaligned(row.add(sx as usize * 4) as *const u32) };
        let bytes = vreinterpret_u8_u32(vdup_n_u32(raw));
        let lanes = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(bytes))));
        accumulator = vaddq_f32(accumulator, vmulq_f32(lanes, vdupq_n_f32(weight)));
    }
    unsafe { vst1q_f32(out, accumulator) };
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn accumulate_taps(row: &[u8], taps: &[(u32, f32)], out: &mut [f32]) {
    let mut acc = [0.0f32; 4];
    for &(sx, weight) in taps {
        let base = sx as usize * 4;
        for channel in 0..4 {
            acc[channel] += f32::from(row[base + channel]) * weight;
        }
    }
    out.copy_from_slice(&acc);
}

/// Output rows processed together when the tent filter keeps its horizontal
/// pass in cache.
const TENT_BAND_ROWS: usize = 48;

/// Copy an opaque cached image onto the page, clipped to the page bounds.
///
/// Drawing the same pixels through `draw_pixmap` at the same integer offset
/// composites each opaque premultiplied source pixel over the destination,
/// which replaces the destination byte for byte; copying the rows directly
/// skips the generic shader pipeline for a common full-page background.
fn copy_opaque_pixmap(dst: &mut Pixmap, left: i32, top: i32, src: &Pixmap) {
    let sw = i64::from(src.width());
    let sh = i64::from(src.height());
    let dw = i64::from(dst.width());
    let dh = i64::from(dst.height());
    let x0 = i64::from(left).max(0);
    let y0 = i64::from(top).max(0);
    let x1 = (i64::from(left) + sw).min(dw);
    let y1 = (i64::from(top) + sh).min(dh);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let src_width = src.width() as usize;
    let dst_width = dst.width() as usize;
    let src_data = src.data();
    let dst_data = dst.data_mut();
    let row_bytes = (x1 - x0) as usize * 4;
    for y in y0..y1 {
        let sy = (y - i64::from(top)) as usize;
        let sx = (x0 - i64::from(left)) as usize;
        let dx = x0 as usize;
        let src_offset = (sy * src_width + sx) * 4;
        let dst_offset = (y as usize * dst_width + dx) * 4;
        dst_data[dst_offset..dst_offset + row_bytes]
            .copy_from_slice(&src_data[src_offset..src_offset + row_bytes]);
    }
}

/// Inclusive pixel bounds `(left, top, right, bottom)`.
type PixelBounds = (usize, usize, usize, usize);

/// Composite a premultiplied source pixmap over a destination at an integer
/// offset through the exact arithmetic of tiny-skia's high-precision
/// `Pattern` + `SourceOverRgba` rect pipeline, without its per-stage
/// scheduling and gather overhead.
///
/// `bounds` restricts the source pixels considered, letting a caller that
/// already knows the painted region skip the rest of a mostly transparent
/// source. Returns false for requests that need tiny-skia's general pipeline.
#[allow(clippy::too_many_arguments)]
fn draw_pixmap_fast_source_over(
    dst: &mut Pixmap,
    x: i32,
    y: i32,
    src: tiny_skia::PixmapRef<'_>,
    paint: &PixmapPaint,
    transform: Transform,
    mask: Option<&Mask>,
    bounds: Option<PixelBounds>,
) -> bool {
    if !transform.is_identity()
        || paint.blend_mode != tiny_skia::BlendMode::SourceOver
        || paint.quality != tiny_skia::FilterQuality::Nearest
        || !(0.0..=1.0).contains(&paint.opacity)
    {
        return false;
    }
    if let Some(mask) = mask
        && (mask.width() != dst.width() || mask.height() != dst.height())
    {
        return false;
    }
    let opacity = paint.opacity;
    if opacity == 0.0 || src.width() == 0 || src.height() == 0 {
        return true;
    }
    let src_width = i64::from(src.width());
    let src_height = i64::from(src.height());
    let dst_width = i64::from(dst.width());
    let dst_height = i64::from(dst.height());
    let (sx_min, sy_min, sx_max, sy_max) = match bounds {
        Some((left, top, right, bottom)) => {
            let left = (left as i64).clamp(0, src_width - 1);
            let top = (top as i64).clamp(0, src_height - 1);
            let right = (right as i64).clamp(0, src_width - 1);
            let bottom = (bottom as i64).clamp(0, src_height - 1);
            (left, top, right, bottom)
        }
        None => (0, 0, src_width - 1, src_height - 1),
    };
    if sx_min > sx_max || sy_min > sy_max {
        return true;
    }
    // Clip the source range to the pixels that land inside the destination.
    let sx0 = sx_min.max(-i64::from(x));
    let sx1 = sx_max.min(dst_width - 1 - i64::from(x));
    let sy0 = sy_min.max(-i64::from(y));
    let sy1 = sy_max.min(dst_height - 1 - i64::from(y));
    if sx0 > sx1 || sy0 > sy1 {
        return true;
    }
    let columns = (sx1 - sx0 + 1) as usize;
    let stride = src.width() as usize * 4;
    let dst_stride = dst.width() as usize * 4;
    let dst_width = dst.width() as usize;
    let src_data = src.data();
    let dst_data = dst.data_mut();
    if let Some(mask) = mask {
        let mask_data = mask.data();
        for sy in sy0..=sy1 {
            let source_offset = sy as usize * stride + sx0 as usize * 4;
            let target_pixel =
                (sy + i64::from(y)) as usize * dst_width + (sx0 + i64::from(x)) as usize;
            let target_offset = target_pixel * 4;
            blend_row_masked_fast(
                &src_data[source_offset..source_offset + columns * 4],
                &mask_data[target_pixel..target_pixel + columns],
                &mut dst_data[target_offset..target_offset + columns * 4],
                columns,
                opacity,
            );
        }
    } else {
        for sy in sy0..=sy1 {
            let source_offset = sy as usize * stride + sx0 as usize * 4;
            let target_offset =
                (sy + i64::from(y)) as usize * dst_stride + (sx0 + i64::from(x)) as usize * 4;
            blend_row_fast(
                &src_data[source_offset..source_offset + columns * 4],
                &mut dst_data[target_offset..target_offset + columns * 4],
                columns,
                opacity,
            );
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
fn blend_row_masked_fast(src: &[u8], mask: &[u8], dst: &mut [u8], columns: usize, opacity: f32) {
    // SAFETY: the caller passes rows of at least `columns * 4` bytes and
    // `columns` mask bytes.
    unsafe {
        blend_row_masked_sse2(
            src.as_ptr(),
            mask.as_ptr(),
            dst.as_mut_ptr(),
            columns,
            opacity,
        )
    };
}

/// Exact `mask_byte / 255.0` values used by tiny-skia's MaskU8 stage, so a
/// per-pixel divide in the masked compositor becomes a table load.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn mask_norm_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| i as f32 / 255.0))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn blend_row_masked_sse2(
    src: *const u8,
    mask: *const u8,
    dst: *mut u8,
    columns: usize,
    opacity: f32,
) {
    use std::arch::x86_64::*;
    let factor = _mm_set1_ps(1.0 / 255.0);
    let op = _mm_set1_ps(opacity);
    let one = _mm_set1_ps(1.0);
    let zero = _mm_setzero_ps();
    let scale = _mm_set1_ps(255.0);
    let zero_i = _mm_setzero_si128();
    let norm = mask_norm_table();
    for index in 0..columns {
        let mask_byte = unsafe { std::ptr::read(mask.add(index)) };
        if mask_byte == 0 {
            continue;
        }
        let offset = index * 4;
        let source = unsafe { std::ptr::read_unaligned(src.add(offset) as *const i32) };
        let target = unsafe { std::ptr::read_unaligned(dst.add(offset) as *const i32) };
        let source_bytes = _mm_cvtsi32_si128(source);
        let target_bytes = _mm_cvtsi32_si128(target);
        let source_lanes = _mm_cvtepi32_ps(_mm_unpacklo_epi16(
            _mm_unpacklo_epi8(source_bytes, zero_i),
            zero_i,
        ));
        let target_lanes = _mm_cvtepi32_ps(_mm_unpacklo_epi16(
            _mm_unpacklo_epi8(target_bytes, zero_i),
            zero_i,
        ));
        // tiny-skia's MaskU8 stage divides by 255.0 after Pattern opacity.
        let mask_norm = _mm_set1_ps(norm[mask_byte as usize]);
        let source_scaled = _mm_mul_ps(_mm_mul_ps(_mm_mul_ps(source_lanes, factor), op), mask_norm);
        let alpha = _mm_shuffle_ps::<0xFF>(source_scaled, source_scaled);
        let inverse = _mm_sub_ps(one, alpha);
        let target_scaled = _mm_mul_ps(target_lanes, factor);
        let blended = _mm_add_ps(_mm_mul_ps(target_scaled, inverse), source_scaled);
        let clamped = _mm_min_ps(_mm_max_ps(blended, zero), one);
        let rounded = _mm_cvtps_epi32(_mm_mul_ps(clamped, scale));
        let packed = _mm_packs_epi32(rounded, rounded);
        let packed = _mm_packus_epi16(packed, packed);
        unsafe {
            std::ptr::write_unaligned(dst.add(offset) as *mut i32, _mm_cvtsi128_si32(packed))
        };
    }
}

#[cfg(target_arch = "aarch64")]
fn blend_row_masked_fast(src: &[u8], mask: &[u8], dst: &mut [u8], columns: usize, opacity: f32) {
    // SAFETY: the caller passes rows of at least `columns * 4` bytes and
    // `columns` mask bytes.
    unsafe {
        blend_row_masked_neon(
            src.as_ptr(),
            mask.as_ptr(),
            dst.as_mut_ptr(),
            columns,
            opacity,
        )
    };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blend_row_masked_neon(
    src: *const u8,
    mask: *const u8,
    dst: *mut u8,
    columns: usize,
    opacity: f32,
) {
    use std::arch::aarch64::*;
    let factor = vdupq_n_f32(1.0 / 255.0);
    let op = vdupq_n_f32(opacity);
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let scale = vdupq_n_f32(255.0);
    let norm = mask_norm_table();
    for index in 0..columns {
        let mask_byte = std::ptr::read(mask.add(index));
        if mask_byte == 0 {
            continue;
        }
        let offset = index * 4;
        let source = std::ptr::read_unaligned(src.add(offset) as *const u32);
        let target = std::ptr::read_unaligned(dst.add(offset) as *const u32);
        let source_bytes = vreinterpret_u8_u32(vdup_n_u32(source));
        let target_bytes = vreinterpret_u8_u32(vdup_n_u32(target));
        let source_lanes = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(source_bytes))));
        let target_lanes = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(target_bytes))));
        let mask_norm = vdupq_n_f32(norm[mask_byte as usize]);
        let source_scaled = vmulq_f32(vmulq_f32(vmulq_f32(source_lanes, factor), op), mask_norm);
        let alpha = vdupq_laneq_f32::<3>(source_scaled);
        let inverse = vsubq_f32(one, alpha);
        let target_scaled = vmulq_f32(target_lanes, factor);
        let blended = vaddq_f32(vmulq_f32(target_scaled, inverse), source_scaled);
        let clamped = vminq_f32(vmaxq_f32(blended, zero), one);
        let rounded = vcvtnq_s32_f32(vmulq_f32(clamped, scale));
        let narrowed16 = vreinterpret_u16_s16(vmovn_s32(rounded));
        let narrowed = vmovn_u16(vcombine_u16(narrowed16, narrowed16));
        let output = vget_lane_u32::<0>(vreinterpret_u32_u8(narrowed));
        std::ptr::write_unaligned(dst.add(offset) as *mut u32, output);
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn blend_row_masked_fast(src: &[u8], mask: &[u8], dst: &mut [u8], columns: usize, opacity: f32) {
    const FACTOR: f32 = 1.0 / 255.0;
    for index in 0..columns {
        let mask_byte = mask[index];
        if mask_byte == 0 {
            continue;
        }
        let offset = index * 4;
        let mask_norm = f32::from(mask_byte) / 255.0;
        let alpha = f32::from(src[offset + 3]) * FACTOR * opacity * mask_norm;
        let inverse = 1.0 - alpha;
        for channel in 0..4 {
            let source = f32::from(src[offset + channel]) * FACTOR * opacity * mask_norm;
            let target = f32::from(dst[offset + channel]) * FACTOR;
            let blended = (target * inverse + source).max(0.0).min(1.0);
            dst[offset + channel] = (blended * 255.0).round_ties_even() as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn blend_row_fast(src: &[u8], dst: &mut [u8], columns: usize, opacity: f32) {
    // SAFETY: the caller passes rows of at least `columns * 4` bytes.
    unsafe { blend_row_sse2(src.as_ptr(), dst.as_mut_ptr(), columns, opacity) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn blend_row_sse2(src: *const u8, dst: *mut u8, columns: usize, opacity: f32) {
    use std::arch::x86_64::*;
    let factor = _mm_set1_ps(1.0 / 255.0);
    let op = _mm_set1_ps(opacity);
    let one = _mm_set1_ps(1.0);
    let zero = _mm_setzero_ps();
    let scale = _mm_set1_ps(255.0);
    let zero_i = _mm_setzero_si128();
    for index in 0..columns {
        let offset = index * 4;
        // SAFETY: both rows are valid for `columns * 4` bytes.
        let source = unsafe { std::ptr::read_unaligned(src.add(offset) as *const i32) };
        let target = unsafe { std::ptr::read_unaligned(dst.add(offset) as *const i32) };
        let source_bytes = _mm_cvtsi32_si128(source);
        let target_bytes = _mm_cvtsi32_si128(target);
        let source_lanes = _mm_cvtepi32_ps(_mm_unpacklo_epi16(
            _mm_unpacklo_epi8(source_bytes, zero_i),
            zero_i,
        ));
        let target_lanes = _mm_cvtepi32_ps(_mm_unpacklo_epi16(
            _mm_unpacklo_epi8(target_bytes, zero_i),
            zero_i,
        ));
        let alpha = _mm_shuffle_ps::<0xFF>(source_lanes, source_lanes);
        let scaled_alpha = _mm_mul_ps(_mm_mul_ps(alpha, factor), op);
        let inverse = _mm_sub_ps(one, scaled_alpha);
        let source_premultiplied = _mm_mul_ps(_mm_mul_ps(source_lanes, factor), op);
        let target_premultiplied = _mm_mul_ps(target_lanes, factor);
        let blended = _mm_add_ps(
            _mm_mul_ps(target_premultiplied, inverse),
            source_premultiplied,
        );
        let clamped = _mm_min_ps(_mm_max_ps(blended, zero), one);
        let rounded = _mm_cvtps_epi32(_mm_mul_ps(clamped, scale));
        let packed = _mm_packs_epi32(rounded, rounded);
        let packed = _mm_packus_epi16(packed, packed);
        unsafe {
            std::ptr::write_unaligned(dst.add(offset) as *mut i32, _mm_cvtsi128_si32(packed))
        };
    }
}

#[cfg(target_arch = "aarch64")]
fn blend_row_fast(src: &[u8], dst: &mut [u8], columns: usize, opacity: f32) {
    // SAFETY: the caller passes rows of at least `columns * 4` bytes.
    unsafe { blend_row_neon(src.as_ptr(), dst.as_mut_ptr(), columns, opacity) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blend_row_neon(src: *const u8, dst: *mut u8, columns: usize, opacity: f32) {
    use std::arch::aarch64::*;
    let factor = vdupq_n_f32(1.0 / 255.0);
    let op = vdupq_n_f32(opacity);
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let scale = vdupq_n_f32(255.0);
    for index in 0..columns {
        let offset = index * 4;
        // SAFETY: both rows are valid for `columns * 4` bytes.
        let source = std::ptr::read_unaligned(src.add(offset) as *const u32);
        let target = std::ptr::read_unaligned(dst.add(offset) as *const u32);
        let source_bytes = vreinterpret_u8_u32(vdup_n_u32(source));
        let target_bytes = vreinterpret_u8_u32(vdup_n_u32(target));
        let source_lanes = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(source_bytes))));
        let target_lanes = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(target_bytes))));
        let alpha = vdupq_laneq_f32::<3>(source_lanes);
        let scaled_alpha = vmulq_f32(vmulq_f32(alpha, factor), op);
        let inverse = vsubq_f32(one, scaled_alpha);
        let source_premultiplied = vmulq_f32(vmulq_f32(source_lanes, factor), op);
        let target_premultiplied = vmulq_f32(target_lanes, factor);
        let blended = vaddq_f32(
            vmulq_f32(target_premultiplied, inverse),
            source_premultiplied,
        );
        let clamped = vminq_f32(vmaxq_f32(blended, zero), one);
        let rounded = vcvtnq_s32_f32(vmulq_f32(clamped, scale));
        let narrowed16 = vreinterpret_u16_s16(vmovn_s32(rounded));
        let narrowed = vmovn_u16(vcombine_u16(narrowed16, narrowed16));
        let output = vget_lane_u32::<0>(vreinterpret_u32_u8(narrowed));
        std::ptr::write_unaligned(dst.add(offset) as *mut u32, output);
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn blend_row_fast(src: &[u8], dst: &mut [u8], columns: usize, opacity: f32) {
    const FACTOR: f32 = 1.0 / 255.0;
    for index in 0..columns {
        let offset = index * 4;
        let alpha = f32::from(src[offset + 3]) * FACTOR * opacity;
        let inverse = 1.0 - alpha;
        for channel in 0..4 {
            let source = f32::from(src[offset + channel]) * FACTOR * opacity;
            let target = f32::from(dst[offset + channel]) * FACTOR;
            let blended = (target * inverse + source).max(0.0).min(1.0);
            dst[offset + channel] = (blended * 255.0).round_ties_even() as u8;
        }
    }
}

/// Blend `src` onto `dst` at an integer offset, using the byte-exact fast path
/// when possible and tiny-skia otherwise.
fn draw_pixmap(
    dst: &mut Pixmap,
    x: i32,
    y: i32,
    src: tiny_skia::PixmapRef<'_>,
    paint: &PixmapPaint,
    transform: Transform,
    mask: Option<&Mask>,
) {
    if !draw_pixmap_fast_source_over(dst, x, y, src, paint, transform, mask, None) {
        dst.draw_pixmap(x, y, src, paint, transform, mask);
    }
}

/// Blend `src` onto `dst` at an integer offset, considering only `bounds` of
/// the source when the byte-exact fast path applies.
#[allow(clippy::too_many_arguments)]
fn draw_pixmap_bounded(
    dst: &mut Pixmap,
    x: i32,
    y: i32,
    src: tiny_skia::PixmapRef<'_>,
    paint: &PixmapPaint,
    transform: Transform,
    mask: Option<&Mask>,
    bounds: Option<PixelBounds>,
) {
    let applied = match bounds {
        Some(bounds) => {
            draw_pixmap_fast_source_over(dst, x, y, src, paint, transform, mask, Some(bounds))
        }
        None => draw_pixmap_fast_source_over(dst, x, y, src, paint, transform, mask, None),
    };
    if !applied {
        dst.draw_pixmap(x, y, src, paint, transform, mask);
    }
}

/// Resamples a premultiplied RGBA pixmap with a separable tent filter.
fn scale_pixmap_tent(src: &Pixmap, dst_w: u32, dst_h: u32) -> Option<Pixmap> {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let source = src.data();
    let x_weights = TentWeights::build(sw, dw);
    let y_weights = TentWeights::build(sh, dh);
    let mut pixmap = Pixmap::new(dst_w, dst_h)?;
    let target = pixmap.data_mut();
    // Resample output rows in bands: each band keeps only the horizontal
    // rows its vertical taps read, so the float intermediate stays cache
    // resident instead of covering every source row at once. Every output
    // pixel performs the same operations in the same order as a full pass.
    let mut horizontal: Vec<f32> = Vec::new();
    let mut final_row = vec![0.0f32; dw * 4];
    for band_start in (0..dh).step_by(TENT_BAND_ROWS) {
        let band_end = (band_start + TENT_BAND_ROWS).min(dh);
        let mut sy_min = usize::MAX;
        let mut sy_max = 0usize;
        for y in band_start..band_end {
            for &(sy, _) in y_weights.get(y) {
                let sy = sy as usize;
                sy_min = sy_min.min(sy);
                sy_max = sy_max.max(sy);
            }
        }
        if sy_min > sy_max {
            continue;
        }
        let band_rows = sy_max - sy_min + 1;
        horizontal.resize(band_rows * dw * 4, 0.0);
        for sy in sy_min..=sy_max {
            let src_row = &source[sy * sw * 4..(sy + 1) * sw * 4];
            let row_offset = (sy - sy_min) * dw * 4;
            let dst_row = &mut horizontal[row_offset..row_offset + dw * 4];
            for x in 0..dw {
                accumulate_taps(src_row, x_weights.get(x), &mut dst_row[x * 4..x * 4 + 4]);
            }
        }
        for y in band_start..band_end {
            let taps = y_weights.get(y);
            let (first_sy, first_weight) = taps[0];
            let row_offset = (first_sy as usize - sy_min) * dw * 4;
            vertical_scale(
                &horizontal[row_offset..row_offset + dw * 4],
                &mut final_row,
                first_weight,
            );
            for &(sy, weight) in &taps[1..] {
                let row_offset = (sy as usize - sy_min) * dw * 4;
                vertical_accumulate(
                    &horizontal[row_offset..row_offset + dw * 4],
                    &mut final_row,
                    weight,
                );
            }
            let out_row = &mut target[y * dw * 4..(y + 1) * dw * 4];
            convert_tent_row(&final_row, out_row, dw);
        }
    }
    Some(pixmap)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn vertical_scale(src: &[f32], dst: &mut [f32], weight: f32) {
    // SAFETY: both slices hold `dst.len()` floats and SSE2 is baseline on x86_64.
    unsafe { vertical_scale_sse2(src.as_ptr(), dst.as_mut_ptr(), dst.len(), weight) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vertical_scale_sse2(src: *const f32, dst: *mut f32, len: usize, weight: f32) {
    use std::arch::x86_64::*;
    let w = _mm_set1_ps(weight);
    let mut i = 0;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` and both pointers are valid for `len` floats.
        unsafe {
            let value = _mm_mul_ps(_mm_loadu_ps(src.add(i)), w);
            _mm_storeu_ps(dst.add(i), value);
        }
        i += 4;
    }
    while i < len {
        // SAFETY: `i < len`.
        unsafe { *dst.add(i) = *src.add(i) * weight };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn vertical_accumulate(src: &[f32], dst: &mut [f32], weight: f32) {
    // SAFETY: both slices hold `dst.len()` floats and SSE2 is baseline on x86_64.
    unsafe { vertical_accumulate_sse2(src.as_ptr(), dst.as_mut_ptr(), dst.len(), weight) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vertical_accumulate_sse2(src: *const f32, dst: *mut f32, len: usize, weight: f32) {
    use std::arch::x86_64::*;
    let w = _mm_set1_ps(weight);
    let mut i = 0;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` and both pointers are valid for `len` floats.
        unsafe {
            let value = _mm_add_ps(
                _mm_loadu_ps(dst.add(i)),
                _mm_mul_ps(_mm_loadu_ps(src.add(i)), w),
            );
            _mm_storeu_ps(dst.add(i), value);
        }
        i += 4;
    }
    while i < len {
        // SAFETY: `i < len`.
        unsafe { *dst.add(i) += *src.add(i) * weight };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn convert_tent_row(final_row: &[f32], out_row: &mut [u8], pixels: usize) {
    // SAFETY: `final_row` holds `pixels * 4` floats and `out_row` `pixels * 4` bytes.
    unsafe { convert_tent_row_sse2(final_row.as_ptr(), out_row.as_mut_ptr(), pixels) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn convert_tent_row_sse2(final_row: *const f32, out_row: *mut u8, pixels: usize) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let max_value = _mm_set1_ps(255.0);
    let half = _mm_set1_ps(0.5);
    let one = _mm_set1_epi32(1);
    for x in 0..pixels {
        // SAFETY: pixel `x` covers indices `x * 4 .. x * 4 + 4`.
        unsafe {
            let raw = _mm_loadu_ps(final_row.add(x * 4));
            let clamped = _mm_min_ps(_mm_max_ps(raw, zero), max_value);
            let truncated = _mm_cvttps_epi32(clamped);
            let truncated_f = _mm_cvtepi32_ps(truncated);
            let fraction = _mm_sub_ps(clamped, truncated_f);
            let ge_half = _mm_cmpge_ps(fraction, half);
            let increment = _mm_and_si128(_mm_castps_si128(ge_half), one);
            let rounded = _mm_add_epi32(truncated, increment);
            let alpha = _mm_shuffle_epi32::<0xFF>(rounded);
            let clipped = _mm_min_epi32(rounded, alpha);
            let packed16 = _mm_packs_epi32(clipped, clipped);
            let packed8 = _mm_packus_epi16(packed16, packed16);
            std::ptr::write_unaligned(
                out_row.add(x * 4) as *mut u32,
                _mm_cvtsi128_si32(packed8) as u32,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn vertical_scale(src: &[f32], dst: &mut [f32], weight: f32) {
    // SAFETY: both slices hold `dst.len()` floats and NEON is baseline on aarch64.
    unsafe { vertical_scale_neon(src.as_ptr(), dst.as_mut_ptr(), dst.len(), weight) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vertical_scale_neon(src: *const f32, dst: *mut f32, len: usize, weight: f32) {
    use std::arch::aarch64::*;
    let w = vdupq_n_f32(weight);
    let mut i = 0;
    while i + 4 <= len {
        unsafe {
            let value = vmulq_f32(vld1q_f32(src.add(i)), w);
            vst1q_f32(dst.add(i), value);
        }
        i += 4;
    }
    while i < len {
        unsafe { *dst.add(i) = *src.add(i) * weight };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn vertical_accumulate(src: &[f32], dst: &mut [f32], weight: f32) {
    // SAFETY: both slices hold `dst.len()` floats and NEON is baseline on aarch64.
    unsafe { vertical_accumulate_neon(src.as_ptr(), dst.as_mut_ptr(), dst.len(), weight) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vertical_accumulate_neon(src: *const f32, dst: *mut f32, len: usize, weight: f32) {
    use std::arch::aarch64::*;
    let w = vdupq_n_f32(weight);
    let mut i = 0;
    while i + 4 <= len {
        unsafe {
            let value = vaddq_f32(vld1q_f32(dst.add(i)), vmulq_f32(vld1q_f32(src.add(i)), w));
            vst1q_f32(dst.add(i), value);
        }
        i += 4;
    }
    while i < len {
        unsafe { *dst.add(i) += *src.add(i) * weight };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn convert_tent_row(final_row: &[f32], out_row: &mut [u8], pixels: usize) {
    // SAFETY: `final_row` holds `pixels * 4` floats and `out_row` `pixels * 4` bytes.
    unsafe { convert_tent_row_neon(final_row.as_ptr(), out_row.as_mut_ptr(), pixels) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_tent_row_neon(final_row: *const f32, out_row: *mut u8, pixels: usize) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let max_value = vdupq_n_f32(255.0);
    let half = vdupq_n_f32(0.5);
    let one = vdupq_n_u32(1);
    for x in 0..pixels {
        unsafe {
            let raw = vld1q_f32(final_row.add(x * 4));
            let clamped = vminq_f32(vmaxq_f32(raw, zero), max_value);
            let truncated = vcvtq_s32_f32(clamped);
            let truncated_f = vcvtq_f32_s32(truncated);
            let fraction = vsubq_f32(clamped, truncated_f);
            let ge_half = vcgeq_f32(fraction, half);
            let increment = vreinterpretq_s32_u32(vandq_u32(ge_half, one));
            let rounded = vaddq_s32(truncated, increment);
            let alpha = vdupq_laneq_s32::<3>(rounded);
            let clipped = vminq_s32(rounded, alpha);
            let narrowed16 = vreinterpret_u16_s16(vmovn_s32(clipped));
            let narrowed8 = vmovn_u16(vcombine_u16(narrowed16, narrowed16));
            std::ptr::write_unaligned(
                out_row.add(x * 4) as *mut u32,
                vget_lane_u32::<0>(vreinterpret_u32_u8(narrowed8)),
            );
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn vertical_scale(src: &[f32], dst: &mut [f32], weight: f32) {
    for (out, &value) in dst.iter_mut().zip(src.iter()) {
        *out = value * weight;
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn vertical_accumulate(src: &[f32], dst: &mut [f32], weight: f32) {
    for (out, &value) in dst.iter_mut().zip(src.iter()) {
        *out += value * weight;
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn convert_tent_row(final_row: &[f32], out_row: &mut [u8], pixels: usize) {
    for x in 0..pixels {
        let base = x * 4;
        let alpha = final_row[base + 3].clamp(0.0, 255.0).round() as u8;
        for channel in 0..3 {
            out_row[base + channel] =
                (final_row[base + channel].clamp(0.0, 255.0).round() as u8).min(alpha);
        }
        out_row[base + 3] = alpha;
    }
}

/// Render an image onto the pixmap.
#[allow(clippy::too_many_arguments)]
fn render_image<'a>(
    pixmap: &mut Pixmap,
    rect: &oxml_layout::Rect,
    data: &'a Arc<[u8]>,
    content_type: &'a str,
    transform: Transform,
    mask: Option<&Mask>,
    images: &mut RasterImageMemo<'a>,
    mut cache: Option<&mut RasterImageCache>,
) {
    let route = crate::image::image_decode_route(data, content_type);
    let nominal_width = rect.width as f32 * transform.sx;
    let nominal_height = rect.height as f32 * transform.sy;
    let snapped_target =
        snapped_image_rect(rect, transform).filter(|&(_, _, target_w, target_h)| {
            u64::from(target_w)
                .checked_mul(u64::from(target_h))
                .is_some_and(|area| area <= 16 * 1024 * 1024)
        });
    if let Some(cache) = cache.as_deref_mut()
        && let Some((left, top, target_w, target_h)) = snapped_target
        && let Some((scaled, opaque)) = cache.get(
            data,
            content_type,
            route,
            nominal_width,
            nominal_height,
            target_w,
            target_h,
        )
    {
        if opaque && mask.is_none() {
            copy_opaque_pixmap(pixmap, left, top, &scaled);
        } else {
            draw_pixmap(
                pixmap,
                left,
                top,
                (*scaled).as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                mask,
            );
        }
        return;
    }
    let Some(img_pixmap) = images.image(data, content_type) else {
        return;
    };
    let (width, height) = (img_pixmap.width(), img_pixmap.height());
    let near_native = (nominal_width - width as f32).abs() <= 1.0
        && (nominal_height - height as f32).abs() <= 1.0;
    let snapped = (!near_native).then_some(snapped_target).flatten();

    if let Some((left, top, target_w, target_h)) = snapped {
        if target_w == width && target_h == height {
            draw_pixmap(
                pixmap,
                left,
                top,
                (*img_pixmap).as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                mask,
            );
            return;
        }
        let dv_scaled = scale_pixmap_tent(img_pixmap.as_ref(), target_w, target_h);
        if let Some(scaled) = dv_scaled {
            let scaled = Arc::new(scaled);
            let opaque = scaled.data().chunks_exact(4).all(|px| px[3] == 255);
            if let Some(cache) = cache {
                cache.insert(
                    data,
                    content_type,
                    route,
                    width,
                    height,
                    target_w,
                    target_h,
                    opaque,
                    Arc::clone(&scaled),
                );
            }
            if opaque && mask.is_none() {
                copy_opaque_pixmap(pixmap, left, top, &scaled);
            } else {
                draw_pixmap(
                    pixmap,
                    left,
                    top,
                    (*scaled).as_ref(),
                    &PixmapPaint::default(),
                    Transform::identity(),
                    mask,
                );
            }
            return;
        }
    }

    // Calculate the transform to position and scale the image. Prepared
    // pixels never have a zero dimension.
    let sx = rect.width as f32 / width as f32;
    let sy = rect.height as f32 / height as f32;

    let img_transform = transform
        .pre_translate(rect.x as f32, rect.y as f32)
        .pre_scale(sx, sy);

    let pattern = tiny_skia::Pattern::new(
        (*img_pixmap).as_ref(),
        tiny_skia::SpreadMode::Pad,
        tiny_skia::FilterQuality::Bilinear,
        1.0,
        Transform::identity(),
    );

    let paint = Paint {
        shader: pattern,
        ..Paint::default()
    };

    let fill_rect = tiny_skia::Rect::from_xywh(0.0, 0.0, width as f32, height as f32);
    if let Some(fill_rect) = fill_rect {
        pixmap.fill_rect(fill_rect, &paint, img_transform, mask);
    }
}

/// The current decode and RGBA conversion of one image, factored from its
/// paint. A zero decoded dimension is refused after conversion, as before.
fn prepare_image_pixmap(
    data: &[u8],
    route: crate::image::ImageDecodeRoute,
    fonts: &[oxml_layout::FontData],
) -> Option<Pixmap> {
    let decoded = crate::image::decode_selected_image(data, route, fonts)?;

    // Create a pixmap from the decoded image data
    let img_pixmap = if decoded.is_jpeg {
        decode_jpeg_pixmap(data, decoded.width, decoded.height)
    } else if decoded.color_space == "DeviceRGB" {
        let pixels = decoded.data.len() / 3;
        let mut rgba;
        if let Some(alpha) = &decoded.alpha {
            let count = pixels.min(alpha.len());
            rgba = vec![0u8; count * 4];
            for ((out, rgb), &a) in rgba
                .chunks_exact_mut(4)
                .zip(decoded.data[..count * 3].chunks_exact(3))
                .zip(alpha[..count].iter())
            {
                let color = tiny_skia::ColorU8::from_rgba(rgb[0], rgb[1], rgb[2], a).premultiply();
                out[0] = color.red();
                out[1] = color.green();
                out[2] = color.blue();
                out[3] = color.alpha();
            }
        } else {
            rgba = vec![0u8; pixels * 4];
            for (out, rgb) in rgba.chunks_exact_mut(4).zip(decoded.data.chunks_exact(3)) {
                out[0] = rgb[0];
                out[1] = rgb[1];
                out[2] = rgb[2];
                out[3] = 255;
            }
        }
        let size = tiny_skia::IntSize::from_wh(decoded.width, decoded.height);
        size.and_then(|s| Pixmap::from_vec(rgba, s))
    } else if decoded.color_space == "DeviceGray" {
        let mut rgba = vec![0u8; decoded.data.len() * 4];
        for (out, &gray) in rgba.chunks_exact_mut(4).zip(decoded.data.iter()) {
            out[0] = gray;
            out[1] = gray;
            out[2] = gray;
            out[3] = 255;
        }
        let size = tiny_skia::IntSize::from_wh(decoded.width, decoded.height);
        size.and_then(|s| Pixmap::from_vec(rgba, s))
    } else {
        return None;
    };

    let img_pixmap = img_pixmap?;
    // A zero dimension from a malformed image would make an infinite scale.
    if decoded.width == 0 || decoded.height == 0 {
        return None;
    }
    Some(img_pixmap)
}

/// One public raster operation's most recent successful image preparation.
/// A hit needs the same MIME, route and immutable bytes. A failure is never
/// stored and leaves the earlier success in place.
struct RasterImageMemo<'a> {
    recent: Option<RasterImageEntry<'a>>,
    fonts: &'a [oxml_layout::FontData],
}

/// Largest single snapped target retained by [`RasterImageCache`], in pixels.
const MAX_CACHED_SCALED_PIXELS: u64 = 4 * 1024 * 1024;

/// Total snapped target budget retained by [`RasterImageCache`], in pixels.
const MAX_CACHED_SCALED_TOTAL_PIXELS: u64 = 8 * 1024 * 1024;

/// Cross-page cache of tent-resampled image pixels for repeated raster calls.
///
/// Images painted on many pages at the same device size (a slide master
/// background, a document watermark) otherwise repeat their source decode and
/// separable tent resample on every page. Entries retain only the resampled
/// RGBA pixels, keyed by source bytes, content type, decode route and target
/// size; the most recently used entries are kept within a bounded budget.
/// Pixels are identical to rendering without the cache.
#[derive(Default)]
pub struct RasterImageCache {
    entries: Vec<CachedScaledImage>,
}

struct CachedScaledImage {
    source: Arc<[u8]>,
    content_type: String,
    route: crate::image::ImageDecodeRoute,
    source_width: u32,
    source_height: u32,
    target_width: u32,
    target_height: u32,
    pixels: Arc<Pixmap>,
    opaque: bool,
}

impl RasterImageCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop every cached image.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn get(
        &mut self,
        source: &Arc<[u8]>,
        content_type: &str,
        route: crate::image::ImageDecodeRoute,
        nominal_width: f32,
        nominal_height: f32,
        target_width: u32,
        target_height: u32,
    ) -> Option<(Arc<Pixmap>, bool)> {
        let index = self.entries.iter().position(|entry| {
            entry.route == route
                && entry.content_type.as_str() == content_type
                && entry.target_width == target_width
                && entry.target_height == target_height
                && (Arc::ptr_eq(&entry.source, source) || entry.source.as_ref() == source.as_ref())
        })?;
        // The uncached path paints near-native images with a bilinear pattern
        // instead of a snapped resample, so those calls must not hit.
        let source_width = self.entries[index].source_width;
        let source_height = self.entries[index].source_height;
        let near_native = (nominal_width - source_width as f32).abs() <= 1.0
            && (nominal_height - source_height as f32).abs() <= 1.0;
        if near_native {
            return None;
        }
        let pixels = Arc::clone(&self.entries[index].pixels);
        let opaque = self.entries[index].opaque;
        if index + 1 != self.entries.len() {
            let entry = self.entries.remove(index);
            self.entries.push(entry);
        }
        Some((pixels, opaque))
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        source: &Arc<[u8]>,
        content_type: &str,
        route: crate::image::ImageDecodeRoute,
        source_width: u32,
        source_height: u32,
        target_width: u32,
        target_height: u32,
        opaque: bool,
        pixels: Arc<Pixmap>,
    ) {
        let area = u64::from(target_width) * u64::from(target_height);
        if area == 0 || area > MAX_CACHED_SCALED_PIXELS {
            return;
        }
        self.entries.retain(|entry| {
            !(entry.route == route
                && entry.content_type.as_str() == content_type
                && entry.target_width == target_width
                && entry.target_height == target_height
                && (Arc::ptr_eq(&entry.source, source) || entry.source.as_ref() == source.as_ref()))
        });
        let mut total: u64 = self
            .entries
            .iter()
            .map(|entry| u64::from(entry.target_width) * u64::from(entry.target_height))
            .sum();
        while let Some(first) = self.entries.first() {
            if total + area <= MAX_CACHED_SCALED_TOTAL_PIXELS {
                break;
            }
            total -= u64::from(first.target_width) * u64::from(first.target_height);
            self.entries.remove(0);
        }
        self.entries.push(CachedScaledImage {
            source: Arc::clone(source),
            content_type: content_type.to_owned(),
            route,
            source_width,
            source_height,
            target_width,
            target_height,
            pixels,
            opaque,
        });
    }
}

struct RasterImageEntry<'a> {
    source: &'a Arc<[u8]>,
    content_type: &'a str,
    route: crate::image::ImageDecodeRoute,
    pixels: Arc<Pixmap>,
}

impl<'a> RasterImageMemo<'a> {
    fn new(fonts: &'a [oxml_layout::FontData]) -> Self {
        Self {
            recent: None,
            fonts,
        }
    }

    fn image(&mut self, data: &'a Arc<[u8]>, content_type: &'a str) -> Option<Arc<Pixmap>> {
        let route = crate::image::image_decode_route(data, content_type);
        if let Some(entry) = &self.recent
            && entry.route == route
            && entry.content_type == content_type
            && (Arc::ptr_eq(entry.source, data) || **entry.source == **data)
        {
            return Some(Arc::clone(&entry.pixels));
        }
        #[cfg(test)]
        fx301_raster_count(|counts| counts.preparations += 1);
        let pixels = Arc::new(prepare_image_pixmap(data, route, self.fonts)?);
        #[cfg(test)]
        fx301_raster_count(|counts| {
            counts.live_bytes += pixels.data().len();
            counts.peak_live_bytes = counts.peak_live_bytes.max(counts.live_bytes);
        });
        self.recent = Some(RasterImageEntry {
            source: data,
            content_type,
            route,
            pixels: Arc::clone(&pixels),
        });
        Some(pixels)
    }
}

#[cfg(test)]
impl Drop for RasterImageEntry<'_> {
    fn drop(&mut self) {
        let bytes = self.pixels.data().len();
        fx301_raster_count(|counts| counts.live_bytes = counts.live_bytes.saturating_sub(bytes));
    }
}

/// Raster memo observations of one installed F-X305 probe, which caller and
/// worker jobs of one test share.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fx301RasterCounts {
    pub(crate) preparations: usize,
    pub(crate) live_bytes: usize,
    pub(crate) peak_live_bytes: usize,
}

#[cfg(test)]
static FX301_RASTER_COUNTS: std::sync::Mutex<Vec<(usize, Fx301RasterCounts)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
fn fx301_raster_count(update: impl FnOnce(&mut Fx301RasterCounts)) {
    let Some(probe) = crate::fx305_probe() else {
        return;
    };
    let key = Arc::as_ptr(&probe) as usize;
    let mut counts = FX301_RASTER_COUNTS.lock().unwrap();
    // Only a probe registered by an F-X301 control records, so another test's
    // probe, or a later probe at a reused address, never pollutes a count.
    if let Some(index) = counts.iter().position(|(owner, _)| *owner == key) {
        update(&mut counts[index].1);
    }
}

/// Start recording observations under `probe` while it is alive.
#[cfg(test)]
pub(crate) fn fx301_register_raster_counts(probe: &crate::Fx305Probe) {
    let key = std::ptr::from_ref(probe) as usize;
    let mut counts = FX301_RASTER_COUNTS.lock().unwrap();
    counts.retain(|(owner, _)| *owner != key);
    counts.push((key, Fx301RasterCounts::default()));
}

/// Take and clear the observations recorded under `probe`.
#[cfg(test)]
pub(crate) fn fx301_take_raster_counts(probe: &crate::Fx305Probe) -> Fx301RasterCounts {
    let key = std::ptr::from_ref(probe) as usize;
    let mut counts = FX301_RASTER_COUNTS.lock().unwrap();
    counts
        .iter()
        .position(|(owner, _)| *owner == key)
        .map(|index| counts.swap_remove(index).1)
        .unwrap_or_default()
}

pub(crate) fn decode_jpeg_pixmap(data: &[u8], width: u32, height: u32) -> Option<Pixmap> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let rgba = decoder.decode().ok()?;
    let (decoded_width, decoded_height) = decoder.dimensions()?;
    if decoded_width != width as usize || decoded_height != height as usize {
        return None;
    }
    let size = tiny_skia::IntSize::from_wh(width, height)?;
    Pixmap::from_vec(rgba, size)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::{
        RasterFormat, RasterOptions, RasterOutput, decode_jpeg_pixmap, render_page_to_pixmap,
        render_pages,
    };
    use oxml_layout::{
        Color, Effect, FillRule, GradientStop, GroupElement, LayoutResult, MediaId, PageFrame,
        Paint, Path, PathCommand, PathElement, Point, PositionedElement, Rect, Stroke, Transform,
    };

    // Source-built, two-glyph TrueType font. A is a known rectangle, with
    // unchanged600-unit advance and an optional single ital/slnt gvar tuple.
    // Independent hb-subset14.4 instances prove the selected top points shift
    // by140units. No production outline renderer generates the expected path.
    fn fx195_axis_font(axis: Option<[u8; 4]>) -> Vec<u8> {
        let mut head = vec![0; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5f0f_3cf5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        for (offset, value) in [(36, 50i16), (38, 0), (40, 590), (42, 700), (50, 1)] {
            head[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
        }
        let mut hhea = vec![0; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        for (offset, value) in [(4, 800i16), (6, -200), (10, 600), (18, 1), (34, 2)] {
            hhea[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
        }
        let mut maxp = vec![0; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        for (offset, value) in [(4, 2u16), (6, 4), (8, 1)] {
            maxp[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
        }
        let mut glyf = Vec::new();
        for value in [1i16, 50, 0, 450, 700, 3, 0] {
            glyf.extend_from_slice(&value.to_be_bytes());
        }
        glyf.extend_from_slice(&[1; 4]); // Four on-curve points.
        for value in [50i16, 400, 0, -400, 0, 0, 700, 0] {
            glyf.extend_from_slice(&value.to_be_bytes());
        }
        while !glyf.len().is_multiple_of(4) {
            glyf.push(0);
        }
        let mut cmap = vec![0, 0, 0, 1, 0, 3, 0, 1, 0, 0, 0, 12];
        for value in [
            4u16, 32, 0, 4, 4, 1, 0, 65, 65535, 0, 65, 65535, 65472, 1, 0, 0,
        ] {
            cmap.extend_from_slice(&value.to_be_bytes());
        }
        let mut names = Vec::new();
        let mut strings = Vec::new();
        for (id, value) in [
            (1u16, "FX195Axis"),
            (2, "Regular"),
            (4, "FX195Axis Regular"),
            (6, "FX195Axis-Regular"),
            (256, "Axis"),
        ] {
            let text: Vec<u8> = value.encode_utf16().flat_map(u16::to_be_bytes).collect();
            for value in [3, 1, 0x409, id, text.len() as u16, strings.len() as u16] {
                names.extend_from_slice(&value.to_be_bytes());
            }
            strings.extend_from_slice(&text);
        }
        let mut name = vec![0, 0, 0, 5, 0, 66];
        name.extend(names);
        name.extend(strings);
        let mut os2 = vec![0; 78];
        for (offset, value) in [
            (2, 600i16),
            (4, 400),
            (6, 5),
            (62, 64),
            (64, 65),
            (66, 65),
            (68, 800),
            (70, -200),
            (74, 800),
            (76, 200),
        ] {
            os2[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
        }
        let mut post = vec![0; 32];
        post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        let mut tables = vec![
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"maxp", maxp),
            (*b"glyf", glyf),
            (*b"cmap", cmap),
            (*b"name", name),
            (*b"OS/2", os2),
            (*b"post", post),
            (*b"hmtx", vec![2, 88, 0, 0, 2, 88, 0, 50]),
            (*b"loca", vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 36]),
        ];
        if let Some(axis) = axis {
            let ital = axis == *b"ital";
            assert!(ital || axis == *b"slnt");
            let mut fvar = Vec::new();
            for value in [1u16, 0, 16, 2, 1, 20, 0, 8] {
                fvar.extend_from_slice(&value.to_be_bytes());
            }
            fvar.extend_from_slice(&axis);
            for value in [
                if ital { 0i32 } else { -12 * 65536 },
                0,
                if ital { 65536 } else { 0 },
            ] {
                fvar.extend_from_slice(&value.to_be_bytes());
            }
            fvar.extend_from_slice(&[0, 0, 1, 0]); // Flags and nameID256.
            // Glyph0 has no tuple. Glyph1 changes the top two x coordinates,
            // leaving y and the four phantom metric points unchanged.
            let mut gvar = vec![
                0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 28, 0, 1, 0, 10, 0, 18, 128, 0,
            ];
            gvar.extend_from_slice(&(if ital { 16384i16 } else { -16384 }).to_be_bytes());
            gvar.push(0x47); // Eight signed-word x deltas, all points.
            for value in [0i16, 0, 140, 140, 0, 0, 0, 0] {
                gvar.extend_from_slice(&value.to_be_bytes());
            }
            gvar.push(0x87); // Eight zero y deltas.
            tables.push((*b"fvar", fvar));
            tables.push((*b"gvar", gvar));
        }
        tables.sort_by_key(|(tag, _)| *tag);
        let count = tables.len() as u16;
        let power = 1u16 << (15 - count.leading_zeros());
        let mut font = Vec::from(0x0001_0000u32.to_be_bytes());
        for value in [
            count,
            power * 16,
            power.trailing_zeros() as u16,
            count * 16 - power * 16,
        ] {
            font.extend_from_slice(&value.to_be_bytes());
        }
        font.resize(12 + tables.len() * 16, 0);
        let mut head_offset = 0;
        for (index, (tag, mut table)) in tables.into_iter().enumerate() {
            let length = table.len();
            let offset = font.len();
            if tag == *b"head" {
                head_offset = offset;
            }
            while !table.len().is_multiple_of(4) {
                table.push(0);
            }
            let checksum = table.chunks_exact(4).fold(0u32, |sum, word| {
                sum.wrapping_add(u32::from_be_bytes(word.try_into().unwrap()))
            });
            let record = 12 + index * 16;
            font[record..record + 4].copy_from_slice(&tag);
            for (field, value) in [(4, checksum), (8, offset as u32), (12, length as u32)] {
                font[record + field..record + field + 4].copy_from_slice(&value.to_be_bytes());
            }
            font.extend(table);
        }
        let checksum = font.chunks_exact(4).fold(0u32, |sum, word| {
            sum.wrapping_add(u32::from_be_bytes(word.try_into().unwrap()))
        });
        font[head_offset + 8..head_offset + 12]
            .copy_from_slice(&0xb1b0_afbau32.wrapping_sub(checksum).to_be_bytes());
        font
    }

    #[test]
    fn fx195_italic_axes_render_independently_known_slanted_geometry() {
        let mut mismatches = Vec::new();
        for axis in [*b"ital", *b"slnt"] {
            let bytes = fx195_axis_font(Some(axis));
            let face = ttf_parser::Face::parse(&bytes, 0).unwrap();
            assert!(face.is_variable());
            assert_eq!(face.glyph_index('A'), Some(ttf_parser::GlyphId(1)));
            assert_eq!(face.glyph_hor_advance(ttf_parser::GlyphId(1)), Some(600));
            let mut fonts =
                oxml_layout::FontManager::new_with_fonts(vec![("FX195 axis".into(), bytes)]);
            let id = fonts.resolve_font(Some("FX195 axis"), false, true).unwrap();
            let shaped = fonts.shape_text(id, "A", 125.0).unwrap();
            assert_eq!(shaped.width, 75.0);
            let run = oxml_layout::GlyphRun {
                origin: Point { x: 10.0, y: 100.0 },
                font_id: id,
                font_size: 125.0,
                glyph_ids: shaped.glyph_ids,
                advances: shaped.advances,
                text: "A".into(),
                source: None,
                color: Color::BLACK,
                bold: false,
                italic: true,
                field_kind: None,
                field_source: None,
                tab_aligned: None,
                note: None,
                note_reference_source: None,
            };
            let actual = render_page_to_pixmap(
                &PageFrame::new(1, 120.0, 120.0, vec![PositionedElement::Text(run)]),
                &fonts.all_font_data(),
                144.0,
            )
            .unwrap();
            let expected = PositionedElement::Path(PathElement {
                path: Path {
                    commands: vec![
                        PathCommand::MoveTo(Point { x: 16.25, y: 100.0 }),
                        PathCommand::LineTo(Point { x: 66.25, y: 100.0 }),
                        PathCommand::LineTo(Point { x: 83.75, y: 12.5 }),
                        PathCommand::LineTo(Point { x: 33.75, y: 12.5 }),
                        PathCommand::Close,
                    ],
                    fill_rule: FillRule::NonZero,
                },
                fill: Some(Paint::Solid(Color::BLACK)),
                stroke: None,
            });
            let expected =
                render_page_to_pixmap(&PageFrame::new(1, 120.0, 120.0, vec![expected]), &[], 144.0)
                    .unwrap();
            let differing_bytes = actual
                .data()
                .iter()
                .zip(expected.data())
                .filter(|(a, b)| a != b)
                .count();
            if differing_bytes != 0 {
                mismatches.push((axis, differing_bytes));
            }
        }
        assert!(
            mismatches.is_empty(),
            "selected axis geometry mismatches {mismatches:?}"
        );
    }

    #[test]
    fn fx195_regular_only_styles_match_analytic_synthesis_geometry() {
        let bytes = fx195_axis_font(None);
        let face = ttf_parser::Face::parse(&bytes, 0).unwrap();
        assert!(!face.is_variable());
        assert!(!face.is_bold());
        assert!(!face.is_italic());
        assert_eq!(face.glyph_hor_advance(ttf_parser::GlyphId(1)), Some(600));
        let mut fonts =
            oxml_layout::FontManager::new_with_fonts(vec![("FX195 rectangle".into(), bytes)]);
        let mut mismatches = Vec::new();
        for (bold, italic) in [(false, false), (true, false), (false, true), (true, true)] {
            let id = fonts
                .resolve_font(Some("FX195 rectangle"), bold, italic)
                .unwrap();
            let shaped = fonts.shape_text(id, "A", 125.0).unwrap();
            assert_eq!(
                shaped.width, 75.0,
                "synthesis must preserve the independent advance"
            );
            let run = oxml_layout::GlyphRun {
                origin: Point { x: 10.0, y: 100.0 },
                font_id: id,
                font_size: 125.0,
                glyph_ids: shaped.glyph_ids,
                advances: shaped.advances,
                text: "A".into(),
                source: None,
                color: Color::BLACK,
                bold,
                italic,
                field_kind: None,
                field_source: None,
                tab_aligned: None,
                note: None,
                note_reference_source: None,
            };
            let actual = render_page_to_pixmap(
                &PageFrame::new(1, 120.0, 120.0, vec![PositionedElement::Text(run)]),
                &fonts.all_font_data(),
                144.0,
            )
            .unwrap();
            let stroke = bold.then(|| Stroke {
                paint: Paint::Solid(Color::BLACK),
                width: 125.0 / 24.0,
                cap: oxml_layout::LineCap::Round,
                join: oxml_layout::LineJoin::Round,
                dash: None,
            });
            let rectangle = PositionedElement::Path(PathElement {
                path: Path::rect(Rect {
                    x: 16.25,
                    y: 12.5,
                    width: 50.0,
                    height: 87.5,
                }),
                fill: Some(Paint::Solid(Color::BLACK)),
                stroke,
            });
            // The analytic transform fixes baseline100 while shifting higher
            // points right by tan(12deg) times their baseline distance. Stroke
            // is transformed with the same outline, including round joins.
            let shear = if italic { 0.212_556_561_670_022_1 } else { 0.0 };
            let expected = PositionedElement::Group(GroupElement {
                transform: Transform {
                    c: -shear,
                    e: 100.0 * shear,
                    ..Transform::IDENTITY
                },
                clip: None,
                opacity: 1.0,
                effects: Vec::new(),
                children: vec![rectangle],
            });
            let expected =
                render_page_to_pixmap(&PageFrame::new(1, 120.0, 120.0, vec![expected]), &[], 144.0)
                    .unwrap();
            // One8-bit coverage level accommodates different f32 transform
            // evaluation order, without accepting a geometric stroke delta.
            let worst = actual
                .data()
                .iter()
                .zip(expected.data())
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            if worst > 1 {
                mismatches.push((bold, italic, worst));
            }
        }
        assert!(
            mismatches.is_empty(),
            "analytic synthesis mismatches {mismatches:?}"
        );
    }

    #[test]
    fn fx195_combined_pdf_synthesis_matches_independent_painted_rectangle() {
        let mut fonts = oxml_layout::FontManager::new_with_fonts(vec![(
            "FX195 rectangle".into(),
            fx195_axis_font(None),
        )]);
        let id = fonts
            .resolve_font(Some("FX195 rectangle"), true, true)
            .unwrap();
        let shaped = fonts.shape_text(id, "A", 125.0).unwrap();
        assert_eq!(shaped.width, 75.0);
        let run = oxml_layout::GlyphRun {
            origin: Point { x: 10.0, y: 100.0 },
            font_id: id,
            font_size: 125.0,
            glyph_ids: shaped.glyph_ids,
            advances: shaped.advances,
            text: "A".into(),
            source: None,
            color: Color::BLACK,
            bold: true,
            italic: true,
            field_kind: None,
            field_source: None,
            tab_aligned: None,
            note: None,
            note_reference_source: None,
        };
        let shear = 0.212_556_561_670_022_1;
        let analytic = PositionedElement::Group(GroupElement {
            transform: Transform {
                c: -shear,
                e: 100.0 * shear,
                ..Transform::IDENTITY
            },
            clip: None,
            opacity: 1.0,
            effects: vec![],
            children: vec![PositionedElement::Path(PathElement {
                path: Path::rect(Rect {
                    x: 16.25,
                    y: 12.5,
                    width: 50.0,
                    height: 87.5,
                }),
                fill: Some(Paint::Solid(Color::BLACK)),
                stroke: Some(Stroke {
                    paint: Paint::Solid(Color::BLACK),
                    width: 125.0 / 24.0,
                    cap: oxml_layout::LineCap::Round,
                    join: oxml_layout::LineJoin::Round,
                    dash: None,
                }),
            })],
        });
        let layout = oxml_layout::LayoutResult::new(
            vec![
                PageFrame::new(1, 120.0, 120.0, vec![PositionedElement::Text(run)]).into(),
                PageFrame::new(2, 120.0, 120.0, vec![analytic]).into(),
            ],
            fonts.all_font_data(),
            None,
            vec![],
        );
        let pdf = crate::render_to_pdf_checked(&layout).unwrap();
        let base = std::env::temp_dir().join(format!("oxml-fx195-combined-{}", std::process::id()));
        let pdf_path = base.with_extension("pdf");
        std::fs::write(&pdf_path, pdf).unwrap();
        let version = std::process::Command::new("pdftoppm")
            .arg("-v")
            .output()
            .expect("pdftoppm is required for independent PDF geometry");
        assert!(version.status.success());
        eprintln!("{}", String::from_utf8_lossy(&version.stderr));
        let output = std::process::Command::new("pdftoppm")
            .args(["-png", "-r", "576", "-f", "1", "-l", "2"])
            .arg(&pdf_path)
            .arg(&base)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let actual_path = base.with_file_name(format!(
            "{}-1.png",
            base.file_name().unwrap().to_string_lossy()
        ));
        let expected_path = base.with_file_name(format!(
            "{}-2.png",
            base.file_name().unwrap().to_string_lossy()
        ));
        let actual = tiny_skia::Pixmap::load_png(&actual_path).unwrap();
        let expected = tiny_skia::Pixmap::load_png(&expected_path).unwrap();
        assert_eq!(
            (actual.width(), actual.height()),
            (expected.width(), expected.height())
        );
        let ink = |image: &tiny_skia::Pixmap, x: u32, y: u32| {
            image
                .pixel(x, y)
                .is_some_and(|p| p.red() < 128 && p.green() < 128 && p.blue() < 128)
        };
        let mut distant = 0;
        for (a, b) in [(&actual, &expected), (&expected, &actual)] {
            for y in 1..a.height() - 1 {
                for x in 1..a.width() - 1 {
                    if ink(a, x, y)
                        && !(y - 1..=y + 1).any(|ny| (x - 1..=x + 1).any(|nx| ink(b, nx, ny)))
                    {
                        distant += 1;
                    }
                }
            }
        }
        // One pixel at576dpi permits antialias and TrueType edge rounding,
        // while refusing a differently transformed 1/24em painted stroke.
        assert_eq!(
            distant, 0,
            "PDF stroke differs from independent geometry; artifacts at {base:?}"
        );
        for path in [pdf_path, actual_path, expected_path] {
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn fx195_regular_only_bold_adds_ink_without_changing_advances() {
        let mut fonts = oxml_layout::FontManager::new_with_fonts(vec![(
            "FX195 regular only".into(),
            include_bytes!("../../oxml-layout/fonts/LiberationMono-Regular.ttf").to_vec(),
        )]);
        let mut widths = Vec::new();
        let mut ink = Vec::new();
        for bold in [false, true] {
            let id = fonts
                .resolve_font(Some("FX195 regular only"), bold, false)
                .unwrap();
            let shaped = fonts.shape_text(id, "Hill", 48.0).unwrap();
            widths.push(shaped.width);
            let run = oxml_layout::GlyphRun {
                origin: Point { x: 12.0, y: 60.0 },
                font_id: id,
                font_size: 48.0,
                glyph_ids: shaped.glyph_ids,
                advances: shaped.advances,
                text: "Hill".into(),
                source: None,
                color: Color::BLACK,
                bold,
                italic: false,
                field_kind: None,
                field_source: None,
                tab_aligned: None,
                note: None,
                note_reference_source: None,
            };
            let page = PageFrame::new(1, 160.0, 80.0, vec![PositionedElement::Text(run)]);
            let pixmap = render_page_to_pixmap(&page, &fonts.all_font_data(), 144.0).unwrap();
            ink.push(
                pixmap
                    .pixels()
                    .iter()
                    .map(|pixel| 255_u64 - u64::from(pixel.red()))
                    .sum::<u64>(),
            );
        }
        assert_eq!(
            widths[0], widths[1],
            "synthetic paint must preserve shaped advances"
        );
        assert!(
            ink[1] > ink[0],
            "regular-only bold must add actual stroke ink: {ink:?}"
        );
    }

    fn rgb(pixel: tiny_skia::PremultipliedColorU8) -> (u8, u8, u8) {
        (pixel.red(), pixel.green(), pixel.blue())
    }

    fn color(r: f32, g: f32, b: f32) -> Color {
        Color {
            r: r.into(),
            g: g.into(),
            b: b.into(),
            a: 1.0,
        }
    }

    fn solid_path(path: Path, color: Color) -> PositionedElement {
        PositionedElement::Path(PathElement {
            path,
            fill: Some(Paint::Solid(color)),
            stroke: None,
        })
    }

    fn page(elements: Vec<PositionedElement>) -> PageFrame {
        PageFrame::new(1, 32.0, 32.0, elements)
    }

    fn layout(pages: Vec<PageFrame>) -> LayoutResult {
        LayoutResult::new(
            pages.into_iter().map(Into::into).collect(),
            Vec::new(),
            None,
            Vec::new(),
        )
    }

    fn assert_near_rgb(actual: (u8, u8, u8), expected: (u8, u8, u8), tolerance: u8) {
        for (actual, expected) in [actual.0, actual.1, actual.2]
            .into_iter()
            .zip([expected.0, expected.1, expected.2])
        {
            let delta = actual.abs_diff(expected);
            assert!(
                delta <= tolerance,
                "channel {actual} differed from {expected} by {delta}, tolerance {tolerance}"
            );
        }
    }

    fn decode_tiff_pages(bytes: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
        let mut decoder =
            tiff::decoder::Decoder::new(Cursor::new(bytes)).expect("decode TIFF header");
        let mut pages = Vec::new();
        loop {
            let (width, height) = decoder.dimensions().expect("TIFF dimensions");
            let tiff::decoder::DecodingResult::U8(data) =
                decoder.read_image().expect("read TIFF image")
            else {
                panic!("TIFF image should decode as RGB8");
            };
            pages.push((width, height, data));
            if !decoder.more_images() {
                break;
            }
            decoder.next_image().expect("advance TIFF image");
        }
        pages
    }

    fn append_png_chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        png.extend_from_slice(kind);
        png.extend_from_slice(data);
        let mut crc = 0xffff_ffff_u32;
        for byte in kind.iter().chain(data) {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(crc & 1));
            }
        }
        png.extend_from_slice(&(!crc).to_be_bytes());
    }

    fn one_pixel_rgba_png(pixel: [u8; 4]) -> Vec<u8> {
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        append_png_chunk(&mut png, b"IHDR", &ihdr);
        append_png_chunk(
            &mut png,
            b"IDAT",
            &miniz_oxide::deflate::compress_to_vec_zlib(
                &[0, pixel[0], pixel[1], pixel[2], pixel[3]],
                6,
            ),
        );
        append_png_chunk(&mut png, b"IEND", &[]);
        png
    }

    fn transparent_pixel_layout(stored_rgb: [u8; 3]) -> LayoutResult {
        let mut frame = page(vec![
            PositionedElement::FilledRect {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 32.0,
                    height: 32.0,
                },
                color: Color {
                    r: 0.0,
                    g: 32.0 / 255.0,
                    b: 96.0 / 255.0,
                    a: 1.0,
                },
            },
            PositionedElement::Image {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 32.0,
                    height: 32.0,
                },
                data: one_pixel_rgba_png([stored_rgb[0], stored_rgb[1], stored_rgb[2], 0]).into(),
                content_type: "image/png".to_owned(),
                media_id: MediaId(1),
            },
        ]);
        frame.background = None;
        layout(vec![frame])
    }

    #[test]
    fn image_export_options_produce_the_declared_formats_and_exact_pages() {
        let layout = layout(vec![
            page(vec![PositionedElement::FilledRect {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 32.0,
                    height: 32.0,
                },
                color: color(1.0, 0.0, 0.0),
            }]),
            page(vec![PositionedElement::FilledRect {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 32.0,
                    height: 32.0,
                },
                color: color(0.0, 1.0, 0.0),
            }]),
            page(vec![PositionedElement::FilledRect {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 32.0,
                    height: 32.0,
                },
                color: color(0.0, 0.0, 1.0),
            }]),
        ]);

        let png = render_pages(
            &layout,
            &[2, 0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Png {
                    transparent_background: false,
                },
            },
        )
        .expect("selected PNG pages render");
        let RasterOutput::SeparatePages(png_pages) = png else {
            panic!("PNG renders as separate pages");
        };
        assert_eq!(png_pages.len(), 2);
        let png_page_2 = tiny_skia::Pixmap::decode_png(&png_pages[0]).expect("decode page 2 PNG");
        let png_page_0 = tiny_skia::Pixmap::decode_png(&png_pages[1]).expect("decode page 0 PNG");
        assert_eq!((png_page_2.width(), png_page_2.height()), (32, 32));
        assert_eq!((png_page_0.width(), png_page_0.height()), (32, 32));
        assert_eq!(rgb(png_page_2.pixel(16, 16).unwrap()), (0, 0, 255));
        assert_eq!(rgb(png_page_0.pixel(16, 16).unwrap()), (255, 0, 0));

        let jpeg = render_pages(
            &layout,
            &[2, 0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Jpeg { quality: 80 },
            },
        )
        .expect("selected JPEG pages render");
        let RasterOutput::SeparatePages(jpeg_pages) = jpeg else {
            panic!("JPEG renders as separate pages");
        };
        assert_eq!(jpeg_pages.len(), 2);
        let jpeg_page_2 = decode_jpeg_pixmap(&jpeg_pages[0], 32, 32).expect("decode page 2 JPEG");
        let jpeg_page_0 = decode_jpeg_pixmap(&jpeg_pages[1], 32, 32).expect("decode page 0 JPEG");
        assert_ne!(jpeg_pages[0], jpeg_pages[1]);
        assert_near_rgb(rgb(jpeg_page_2.pixel(16, 16).unwrap()), (0, 0, 255), 8);
        assert_near_rgb(rgb(jpeg_page_0.pixel(16, 16).unwrap()), (255, 0, 0), 8);

        let tiff = render_pages(
            &layout,
            &[2, 0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Tiff,
            },
        )
        .expect("selected TIFF pages render");
        let RasterOutput::MultiPageTiff(tiff) = tiff else {
            panic!("TIFF renders as one multi-page stream");
        };
        assert!(tiff.starts_with(b"II*\0") || tiff.starts_with(b"MM\0*"));
        let tiff_pages = decode_tiff_pages(&tiff);
        assert_eq!(tiff_pages.len(), 2);
        assert_eq!((tiff_pages[0].0, tiff_pages[0].1), (32, 32));
        assert_eq!((tiff_pages[1].0, tiff_pages[1].1), (32, 32));
        let first_center = 3 * (16 * 32 + 16);
        let second_center = 3 * (16 * 32 + 16);
        assert_eq!(
            &tiff_pages[0].2[first_center..first_center + 3],
            &[0, 0, 255]
        );
        assert_eq!(
            &tiff_pages[1].2[second_center..second_center + 3],
            &[255, 0, 0]
        );
    }

    #[test]
    fn transparent_png_keeps_clear_pixels_but_authored_background_paints() {
        let blank = layout(vec![PageFrame::new(1, 1.0, 1.0, Vec::new())]);
        let transparent = render_pages(
            &blank,
            &[0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Png {
                    transparent_background: true,
                },
            },
        )
        .expect("transparent PNG renders");
        let RasterOutput::SeparatePages(pages) = transparent else {
            panic!("PNG renders as separate pages");
        };
        let clear = tiny_skia::Pixmap::decode_png(&pages[0]).expect("decode transparent PNG");
        assert_eq!(clear.pixel(0, 0).unwrap().alpha(), 0);

        let opaque = render_pages(
            &blank,
            &[0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Png {
                    transparent_background: false,
                },
            },
        )
        .expect("opaque PNG renders");
        let RasterOutput::SeparatePages(pages) = opaque else {
            panic!("PNG renders as separate pages");
        };
        let white = tiny_skia::Pixmap::decode_png(&pages[0]).expect("decode opaque PNG");
        assert_eq!(white.pixel(0, 0).unwrap().alpha(), 255);

        let mut painted = PageFrame::new(1, 1.0, 1.0, Vec::new());
        painted.background = Some(Paint::Solid(color(0.0, 0.0, 1.0)));
        let painted = render_pages(
            &layout(vec![painted]),
            &[0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Png {
                    transparent_background: true,
                },
            },
        )
        .expect("painted transparent PNG renders");
        let RasterOutput::SeparatePages(pages) = painted else {
            panic!("PNG renders as separate pages");
        };
        let blue = tiny_skia::Pixmap::decode_png(&pages[0]).expect("decode painted PNG");
        assert_eq!(blue.pixel(0, 0).unwrap().alpha(), 255);
    }

    #[test]
    fn straight_alpha_images_composite_with_premultiplied_pixels() {
        let white_storage = transparent_pixel_layout([255, 255, 255]);
        let black_storage = transparent_pixel_layout([0, 0, 0]);

        for format in [
            RasterFormat::Png {
                transparent_background: false,
            },
            RasterFormat::Jpeg { quality: 90 },
            RasterFormat::Tiff,
        ] {
            let white = render_pages(&white_storage, &[0], RasterOptions { dpi: 72.0, format })
                .expect("transparent white storage renders");
            let black = render_pages(&black_storage, &[0], RasterOptions { dpi: 72.0, format })
                .expect("transparent black storage renders");
            assert_eq!(
                white, black,
                "stored RGB must not affect transparent pixels"
            );
        }
    }

    #[test]
    fn jpeg_quality_is_validated_and_changes_the_encoded_result() {
        let layout = layout(vec![page(vec![PositionedElement::FilledRect {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                width: 32.0,
                height: 32.0,
            },
            color: color(1.0, 0.0, 0.0),
        }])]);

        for quality in [0, 101] {
            assert!(
                render_pages(
                    &layout,
                    &[0],
                    RasterOptions {
                        dpi: 72.0,
                        format: RasterFormat::Jpeg { quality },
                    },
                )
                .is_err()
            );
        }

        let low = render_pages(
            &layout,
            &[0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Jpeg { quality: 30 },
            },
        )
        .expect("low-quality JPEG renders");
        let high = render_pages(
            &layout,
            &[0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Jpeg { quality: 90 },
            },
        )
        .expect("high-quality JPEG renders");
        assert_ne!(low, high);
    }

    #[test]
    fn existing_png_entry_points_equal_opaque_option_defaults() {
        let layout = layout(vec![page(vec![PositionedElement::FilledRect {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                width: 32.0,
                height: 32.0,
            },
            color: Color::BLACK,
        }])]);
        let old_page = super::render_page_to_png(&layout, 0, 72.0).expect("old page API renders");
        let new_page = render_pages(
            &layout,
            &[0],
            RasterOptions {
                dpi: 72.0,
                format: RasterFormat::Png {
                    transparent_background: false,
                },
            },
        )
        .expect("new page API renders");
        let RasterOutput::SeparatePages(pages) = new_page else {
            panic!("PNG renders as separate pages");
        };
        assert_eq!(old_page, pages[0]);
        assert_eq!(super::render_all_pages(&layout, 72.0), pages);
    }

    #[test]
    fn rgb_entry_matches_png_decoded_rgb() {
        let layout = layout(vec![
            page(vec![
                PositionedElement::FilledRect {
                    rect: Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 32.0,
                        height: 32.0,
                    },
                    color: Color::BLACK,
                },
                PositionedElement::FilledRect {
                    rect: Rect {
                        x: 4.0,
                        y: 4.0,
                        width: 10.0,
                        height: 6.0,
                    },
                    color: Color {
                        r: 0.9,
                        g: 0.2,
                        b: 0.1,
                        a: 0.37,
                    },
                },
            ]),
            page(vec![PositionedElement::FilledRect {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 32.0,
                    height: 32.0,
                },
                color: Color::BLACK,
            }]),
        ]);
        for (index, dpi) in [(0usize, 72.0), (1, 150.0)] {
            let rgb = super::render_page_to_rgb(&layout, index, dpi).expect("rgb renders");
            let png = super::render_page_to_png(&layout, index, dpi).expect("png renders");
            let decoded = decode_png_rgb_for_test(&png);
            assert_eq!((rgb.width, rgb.height), decoded.0);
            assert_eq!(rgb.rgb, decoded.1, "page {index} at {dpi} dpi");
            assert_eq!(rgb.rgb.len(), (rgb.width * rgb.height * 3) as usize);
        }
    }

    /// Decode PNG the way `docview-format-docx::png_to_rgb_bitmap` does:
    /// straight RGBA from the decoder, then a pixel is flattened over white.
    fn decode_png_rgb_for_test(png_bytes: &[u8]) -> ((u32, u32), Vec<u8>) {
        let decoded = tiny_skia::Pixmap::decode_png(png_bytes).expect("png decodes");
        let width = decoded.width();
        let height = decoded.height();
        let raw = decoded.take_demultiplied();
        let pixels = width as usize * height as usize;
        let mut out = Vec::with_capacity(pixels * 3);
        for px in raw.chunks_exact(4).take(pixels) {
            let a = px[3] as u32;
            if a == 255 {
                out.extend_from_slice(&px[..3]);
            } else if a == 0 {
                out.extend_from_slice(&[255, 255, 255]);
            } else {
                let inv = 255 - a;
                out.extend_from_slice(&[
                    ((px[0] as u32 * a + 255 * inv) / 255) as u8,
                    ((px[1] as u32 * a + 255 * inv) / 255) as u8,
                    ((px[2] as u32 * a + 255 * inv) / 255) as u8,
                ]);
            }
        }
        ((width, height), out)
    }

    #[test]
    fn half_alpha_over_white_rasterises_to_midpoint() {
        let page = PageFrame::new(
            1,
            1.0,
            1.0,
            vec![PositionedElement::FilledRect {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    height: 1.0,
                },
                color: Color {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 0.5,
                },
            }],
        );

        let pixmap = render_page_to_pixmap(&page, &[], 72.0).expect("one-pixel page");
        let pixel = pixmap.pixel(0, 0).expect("one-pixel page has one pixel");
        assert_eq!((pixel.red(), pixel.green(), pixel.blue()), (128, 128, 128));
    }

    #[test]
    fn jpeg_is_decoded_before_raster_composition() {
        let jpeg = vec![
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x01,
            0x00, 0x60, 0x00, 0x60, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06,
            0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0a, 0x0c, 0x14, 0x0d,
            0x0c, 0x0b, 0x0b, 0x0c, 0x19, 0x12, 0x13, 0x0f, 0x14, 0x1d, 0x1a, 0x1f, 0x1e, 0x1d,
            0x1a, 0x1c, 0x1c, 0x20, 0x24, 0x2e, 0x27, 0x20, 0x22, 0x2c, 0x23, 0x1c, 0x1c, 0x28,
            0x37, 0x29, 0x2c, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1f, 0x27, 0x39, 0x3d, 0x38, 0x32,
            0x3c, 0x2e, 0x33, 0x34, 0x32, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x09, 0x09, 0x09, 0x0c,
            0x0b, 0x0c, 0x18, 0x0d, 0x0d, 0x18, 0x32, 0x21, 0x1c, 0x21, 0x32, 0x32, 0x32, 0x32,
            0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
            0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
            0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
            0x32, 0x32, 0x32, 0x32, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x19, 0x00, 0x06, 0x03,
            0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00,
            0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b,
            0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
            0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05,
            0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81,
            0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62,
            0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29,
            0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
            0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66,
            0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84,
            0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
            0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5,
            0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
            0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5,
            0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
            0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
            0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
            0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00, 0x02, 0x01,
            0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
            0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
            0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23,
            0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1,
            0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39,
            0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57,
            0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
            0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a,
            0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
            0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2,
            0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7,
            0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3,
            0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00,
            0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xaf, 0xf0, 0x53, 0xfe, 0x44, 0xdb, 0xcf,
            0xfb, 0x08, 0x3f, 0xfe, 0x8b, 0x8e, 0x8a, 0x3e, 0x0a, 0x7f, 0xc8, 0x9b, 0x79, 0xff,
            0x00, 0x61, 0x07, 0xff, 0x00, 0xd1, 0x71, 0xd1, 0x40, 0x07, 0xc1, 0x4f, 0xf9, 0x13,
            0x6f, 0x3f, 0xec, 0x20, 0xff, 0x00, 0xfa, 0x2e, 0x3a, 0x28, 0xf8, 0x29, 0xff, 0x00,
            0x22, 0x6d, 0xe7, 0xfd, 0x84, 0x1f, 0xff, 0x00, 0x45, 0xc7, 0x45, 0x00, 0x7f, 0xff,
            0xd9,
        ];
        let image = PositionedElement::Image {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                width: 6.0,
                height: 25.0,
            },
            data: jpeg.clone().into(),
            content_type: "image/jpeg".to_owned(),
            media_id: MediaId(1),
        };
        let decoded =
            decode_jpeg_pixmap(&jpeg, 6, 25).expect("valid JPEG fixture must decode to a pixmap");
        assert_eq!(rgb(decoded.pixel(0, 0).unwrap()), (1, 1, 1));
        assert_eq!(rgb(decoded.pixel(5, 0).unwrap()), (192, 192, 192));
        let pixmap = render_page_to_pixmap(&PageFrame::new(1, 6.0, 25.0, vec![image]), &[], 72.0)
            .expect("JPEG page must rasterise");

        assert_eq!(rgb(pixmap.pixel(0, 0).unwrap()), (1, 1, 1));
        assert_eq!(rgb(pixmap.pixel(5, 0).unwrap()), (192, 192, 192));
    }

    #[test]
    fn rotated_rectangle_has_a_filled_interior_and_empty_corner() {
        let element = PositionedElement::Group(GroupElement {
            transform: Transform::rotate_about(45.0, 16.0, 16.0),
            clip: None,
            opacity: 1.0,
            effects: Vec::new(),
            children: vec![solid_path(
                Path::rect(Rect {
                    x: 10.0,
                    y: 12.0,
                    width: 12.0,
                    height: 8.0,
                }),
                Color::BLACK,
            )],
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(16, 16).unwrap()), (0, 0, 0));
        assert_eq!(rgb(pixmap.pixel(9, 9).unwrap()), (255, 255, 255));
    }

    #[test]
    fn dashed_line_contains_deterministic_gaps() {
        let element = PositionedElement::Line {
            start: Point { x: 2.0, y: 4.5 },
            end: Point { x: 30.0, y: 4.5 },
            width: 1.0,
            color: Color::BLACK,
            dash_pattern: Some((4.0, 4.0)),
        };
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(3, 4).unwrap()), (0, 0, 0));
        assert_eq!(rgb(pixmap.pixel(7, 4).unwrap()), (255, 255, 255));
        assert_eq!(rgb(pixmap.pixel(11, 4).unwrap()), (0, 0, 0));
    }

    #[test]
    fn nested_group_transforms_apply_child_before_parent() {
        let translated = |transform, children| {
            PositionedElement::Group(GroupElement {
                transform,
                clip: None,
                opacity: 1.0,
                effects: Vec::new(),
                children,
            })
        };
        let leaf = solid_path(
            Path::rect(Rect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
            }),
            Color::BLACK,
        );
        let element = translated(
            Transform {
                e: 4.0,
                ..Transform::IDENTITY
            },
            vec![translated(
                Transform {
                    e: 3.0,
                    ..Transform::IDENTITY
                },
                vec![translated(
                    Transform {
                        f: 5.0,
                        ..Transform::IDENTITY
                    },
                    vec![leaf],
                )],
            )],
        );
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(7, 5).unwrap()), (0, 0, 0));
        assert_eq!(rgb(pixmap.pixel(1, 1).unwrap()), (255, 255, 255));
    }

    #[test]
    fn group_clip_masks_children_and_preserves_outside_pixels() {
        let element = PositionedElement::Group(GroupElement {
            transform: Transform::IDENTITY,
            clip: Some(Path::rect(Rect {
                x: 4.0,
                y: 4.0,
                width: 8.0,
                height: 12.0,
            })),
            opacity: 1.0,
            effects: Vec::new(),
            children: vec![PositionedElement::Group(GroupElement {
                transform: Transform::IDENTITY,
                clip: Some(Path::rect(Rect {
                    x: 8.0,
                    y: 4.0,
                    width: 8.0,
                    height: 12.0,
                })),
                opacity: 1.0,
                effects: Vec::new(),
                children: vec![solid_path(
                    Path::rect(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 24.0,
                        height: 24.0,
                    }),
                    Color::BLACK,
                )],
            })],
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(10, 10).unwrap()), (0, 0, 0));
        assert_eq!(rgb(pixmap.pixel(6, 10).unwrap()), (255, 255, 255));
        assert_eq!(rgb(pixmap.pixel(14, 10).unwrap()), (255, 255, 255));
    }

    #[test]
    fn group_opacity_is_applied_once_to_the_composited_subtree() {
        let element = PositionedElement::Group(GroupElement {
            transform: Transform::IDENTITY,
            clip: None,
            opacity: 0.5,
            effects: Vec::new(),
            children: vec![
                solid_path(
                    Path::rect(Rect {
                        x: 2.0,
                        y: 2.0,
                        width: 12.0,
                        height: 12.0,
                    }),
                    Color::BLACK,
                ),
                solid_path(
                    Path::rect(Rect {
                        x: 8.0,
                        y: 2.0,
                        width: 12.0,
                        height: 12.0,
                    }),
                    Color::BLACK,
                ),
            ],
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(4, 4).unwrap()), (128, 128, 128));
        assert_eq!(rgb(pixmap.pixel(10, 4).unwrap()), (128, 128, 128));
    }

    #[test]
    fn outer_shadow_is_coloured_offset_and_behind_group_content() {
        let element = PositionedElement::Group(GroupElement {
            transform: Transform::IDENTITY,
            clip: None,
            opacity: 1.0,
            effects: vec![Effect::OuterShadow {
                dx: 4.0,
                dy: 0.0,
                blur: 0.0,
                color: Color {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
            }],
            children: vec![solid_path(
                Path::rect(Rect {
                    x: 4.0,
                    y: 4.0,
                    width: 8.0,
                    height: 8.0,
                }),
                Color::BLACK,
            )],
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(6, 6).unwrap()), (0, 0, 0));
        assert_eq!(rgb(pixmap.pixel(14, 6).unwrap()), (255, 0, 0));
        assert_eq!(rgb(pixmap.pixel(2, 6).unwrap()), (255, 255, 255));
    }

    #[test]
    fn outer_shadow_blur_extends_alpha_and_obeys_group_opacity() {
        let element = PositionedElement::Group(GroupElement {
            transform: Transform::IDENTITY,
            clip: None,
            opacity: 0.5,
            effects: vec![Effect::OuterShadow {
                dx: 0.0,
                dy: 0.0,
                blur: 2.0,
                color: Color::BLACK,
            }],
            children: vec![solid_path(
                Path::rect(Rect {
                    x: 12.0,
                    y: 12.0,
                    width: 4.0,
                    height: 4.0,
                }),
                Color::BLACK,
            )],
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(13, 13).unwrap()), (128, 128, 128));
        let blurred = rgb(pixmap.pixel(10, 13).unwrap());
        assert!(blurred.0 < 255 && blurred.0 > 128, "{blurred:?}");
        assert_eq!(blurred.0, blurred.1);
        assert_eq!(blurred.1, blurred.2);
        assert_eq!(rgb(pixmap.pixel(8, 13).unwrap()), (255, 255, 255));
    }

    #[test]
    fn path_fill_rule_selects_the_tiny_skia_rule() {
        let nested = |fill_rule| Path {
            commands: vec![
                PathCommand::MoveTo(Point { x: 2.0, y: 2.0 }),
                PathCommand::LineTo(Point { x: 14.0, y: 2.0 }),
                PathCommand::LineTo(Point { x: 14.0, y: 14.0 }),
                PathCommand::LineTo(Point { x: 2.0, y: 14.0 }),
                PathCommand::Close,
                PathCommand::MoveTo(Point { x: 5.0, y: 5.0 }),
                PathCommand::LineTo(Point { x: 11.0, y: 5.0 }),
                PathCommand::LineTo(Point { x: 11.0, y: 11.0 }),
                PathCommand::LineTo(Point { x: 5.0, y: 11.0 }),
                PathCommand::Close,
            ],
            fill_rule,
        };
        let nonzero = render_page_to_pixmap(
            &page(vec![solid_path(nested(FillRule::NonZero), Color::BLACK)]),
            &[],
            72.0,
        )
        .unwrap();
        let evenodd = render_page_to_pixmap(
            &page(vec![solid_path(nested(FillRule::EvenOdd), Color::BLACK)]),
            &[],
            72.0,
        )
        .unwrap();

        assert_eq!(rgb(nonzero.pixel(8, 8).unwrap()), (0, 0, 0));
        assert_eq!(rgb(evenodd.pixel(8, 8).unwrap()), (255, 255, 255));
    }

    #[test]
    fn linear_and_radial_gradients_sample_expected_colours() {
        let stops = vec![
            GradientStop {
                offset: 0.0,
                color: Color {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
            },
            GradientStop {
                offset: 1.0,
                color: Color {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 1.0,
                },
            },
        ];
        let linear = PositionedElement::Path(PathElement {
            path: Path::rect(Rect {
                x: 0.0,
                y: 0.0,
                width: 16.0,
                height: 8.0,
            }),
            fill: Some(Paint::linear(
                Point { x: 0.0, y: 0.0 },
                Point { x: 16.0, y: 0.0 },
                stops.clone(),
                (true, true),
            )),
            stroke: None,
        });
        let radial = PositionedElement::Path(PathElement {
            path: Path::rect(Rect {
                x: 0.0,
                y: 16.0,
                width: 16.0,
                height: 16.0,
            }),
            fill: Some(Paint::radial(
                Point { x: 8.0, y: 24.0 },
                8.0,
                Point { x: 8.0, y: 24.0 },
                stops,
                (true, true),
            )),
            stroke: None,
        });
        let pixmap = render_page_to_pixmap(&page(vec![linear, radial]), &[], 72.0).unwrap();

        let linear_start = rgb(pixmap.pixel(1, 4).unwrap());
        let linear_end = rgb(pixmap.pixel(14, 4).unwrap());
        assert!(linear_start.0 > linear_start.2);
        assert!(linear_end.2 > linear_end.0);
        let radial_center = rgb(pixmap.pixel(8, 24).unwrap());
        let radial_edge = rgb(pixmap.pixel(1, 24).unwrap());
        assert!(radial_center.0 > radial_center.2);
        assert!(radial_edge.2 > radial_edge.0);
    }

    #[test]
    fn translated_group_gradient_uses_local_coordinates_exactly_once() {
        let red = Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let blue = Color {
            r: 0.0,
            g: 0.0,
            b: 1.0,
            a: 1.0,
        };
        let element = PositionedElement::Group(GroupElement {
            transform: Transform {
                e: 12.0,
                ..Transform::IDENTITY
            },
            clip: None,
            opacity: 1.0,
            effects: Vec::new(),
            children: vec![PositionedElement::Path(PathElement {
                path: Path::rect(Rect {
                    x: 0.0,
                    y: 2.0,
                    width: 8.0,
                    height: 8.0,
                }),
                fill: Some(Paint::linear(
                    Point { x: 0.0, y: 0.0 },
                    Point { x: 8.0, y: 0.0 },
                    vec![
                        GradientStop {
                            offset: 0.0,
                            color: red,
                        },
                        GradientStop {
                            offset: 1.0,
                            color: blue,
                        },
                    ],
                    (true, true),
                )),
                stroke: None,
            })],
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        let start = rgb(pixmap.pixel(13, 6).unwrap());
        let end = rgb(pixmap.pixel(18, 6).unwrap());
        assert!(
            start.0 > start.2,
            "expected red-dominant start, got {start:?}"
        );
        assert!(end.2 > end.0, "expected blue-dominant end, got {end:?}");
        assert_eq!(rgb(pixmap.pixel(9, 6).unwrap()), (255, 255, 255));
    }

    #[test]
    fn gradient_extend_flags_leave_outside_regions_unpainted() {
        let stops = vec![
            GradientStop {
                offset: 0.0,
                color: Color::BLACK,
            },
            GradientStop {
                offset: 1.0,
                color: Color::WHITE,
            },
        ];
        let linear = PositionedElement::Path(PathElement {
            path: Path::rect(Rect {
                x: 0.0,
                y: 0.0,
                width: 32.0,
                height: 12.0,
            }),
            fill: Some(Paint::linear(
                Point { x: 8.0, y: 0.0 },
                Point { x: 24.0, y: 0.0 },
                stops.clone(),
                (false, false),
            )),
            stroke: None,
        });
        let radial = PositionedElement::Path(PathElement {
            path: Path::rect(Rect {
                x: 0.0,
                y: 16.0,
                width: 32.0,
                height: 16.0,
            }),
            fill: Some(Paint::radial(
                Point { x: 16.0, y: 24.0 },
                6.0,
                Point { x: 16.0, y: 24.0 },
                stops,
                (false, false),
            )),
            stroke: None,
        });
        let pixmap = render_page_to_pixmap(&page(vec![linear, radial]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(4, 6).unwrap()), (255, 255, 255));
        assert_ne!(rgb(pixmap.pixel(12, 6).unwrap()), (255, 255, 255));
        assert_ne!(rgb(pixmap.pixel(16, 24).unwrap()), (255, 255, 255));
        assert_eq!(rgb(pixmap.pixel(24, 24).unwrap()), (255, 255, 255));
    }

    #[test]
    fn gradient_stops_are_sorted_clamped_and_last_repeated_offset_wins() {
        let element = PositionedElement::Path(PathElement {
            path: Path::rect(Rect {
                x: 0.0,
                y: 0.0,
                width: 16.0,
                height: 8.0,
            }),
            fill: Some(Paint::linear(
                Point { x: 0.0, y: 0.0 },
                Point { x: 16.0, y: 0.0 },
                vec![
                    GradientStop {
                        offset: 2.0,
                        color: Color {
                            r: 0.0,
                            g: 0.0,
                            b: 1.0,
                            a: 1.0,
                        },
                    },
                    GradientStop {
                        offset: -1.0,
                        color: Color {
                            r: 1.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        },
                    },
                    GradientStop {
                        offset: f64::NAN,
                        color: Color {
                            r: 0.0,
                            g: 1.0,
                            b: 0.0,
                            a: 1.0,
                        },
                    },
                ],
                (true, true),
            )),
            stroke: None,
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        let start = rgb(pixmap.pixel(1, 4).unwrap());
        let end = rgb(pixmap.pixel(14, 4).unwrap());
        assert!(start.1 > start.0 && start.1 > start.2);
        assert!(end.2 > end.0 && end.2 > end.1);
    }

    #[test]
    fn page_background_replaces_the_white_default() {
        let mut painted = page(Vec::new());
        painted.background = Some(Paint::Solid(Color {
            r: 0.0,
            g: 1.0,
            b: 0.0,
            a: 1.0,
        }));
        let painted = render_page_to_pixmap(&painted, &[], 72.0).unwrap();
        let defaulted = render_page_to_pixmap(&page(Vec::new()), &[], 72.0).unwrap();
        let mut gradient = page(Vec::new());
        gradient.background = Some(Paint::linear(
            Point { x: 0.0, y: 0.0 },
            Point { x: 32.0, y: 0.0 },
            vec![
                GradientStop {
                    offset: 0.0,
                    color: Color::BLACK,
                },
                GradientStop {
                    offset: 1.0,
                    color: Color::WHITE,
                },
            ],
            (true, true),
        ));
        let gradient = render_page_to_pixmap(&gradient, &[], 72.0).unwrap();

        assert_eq!(rgb(painted.pixel(4, 4).unwrap()), (0, 255, 0));
        assert_eq!(rgb(defaulted.pixel(4, 4).unwrap()), (255, 255, 255));
        assert!(gradient.pixel(4, 4).unwrap().red() < gradient.pixel(28, 4).unwrap().red());
    }

    #[test]
    fn path_dash_array_contains_deterministic_gaps() {
        let mut stroke = Stroke::new(Paint::Solid(Color::BLACK), 1.0);
        stroke.dash = Some(vec![4.0, 4.0]);
        let element = PositionedElement::Path(PathElement {
            path: Path {
                commands: vec![
                    PathCommand::MoveTo(Point { x: 2.0, y: 8.5 }),
                    PathCommand::LineTo(Point { x: 30.0, y: 8.5 }),
                ],
                fill_rule: FillRule::NonZero,
            },
            fill: None,
            stroke: Some(stroke),
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();

        assert_eq!(rgb(pixmap.pixel(3, 8).unwrap()), (0, 0, 0));
        assert_eq!(rgb(pixmap.pixel(7, 8).unwrap()), (255, 255, 255));
    }
    #[test]
    fn fx205_colour_grid_repeats_source_pixels_and_preserves_alpha() {
        let bounds = Rect {
            x: 0.0,
            y: 0.0,
            width: 8.0,
            height: 8.0,
        };
        let paint = Paint::grid(
            bounds,
            2,
            1,
            vec![
                Color {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
                Color {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 0.5,
                },
            ],
        )
        .unwrap();
        let element = PositionedElement::Path(PathElement {
            path: Path::rect(Rect {
                x: 0.0,
                y: 0.0,
                width: 32.0,
                height: 32.0,
            }),
            fill: Some(paint),
            stroke: None,
        });
        let pixmap = render_page_to_pixmap(&page(vec![element]), &[], 72.0).unwrap();
        assert_eq!(rgb(pixmap.pixel(1, 1).unwrap()), (255, 0, 0));
        assert_near_rgb(rgb(pixmap.pixel(5, 1).unwrap()), (127, 127, 255), 1);
        assert_eq!(rgb(pixmap.pixel(9, 1).unwrap()), (255, 0, 0));
        assert!(Paint::grid(bounds, 0, 1, Vec::new()).is_none());
        assert!(Paint::grid(bounds, 2, 1, vec![Color::BLACK]).is_none());
    }

    fn linear_test_mask(width: f64) -> Effect {
        Effect::LinearOpacityMask {
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width,
                height: 16.0,
            },
            start: Point { x: 0.0, y: 0.0 },
            end: Point { x: width, y: 0.0 },
            stops: vec![
                GradientStop {
                    offset: 0.0,
                    color: Color::WHITE,
                },
                GradientStop {
                    offset: 1.0,
                    color: Color {
                        a: 0.0,
                        ..Color::BLACK
                    },
                },
            ],
        }
    }

    #[test]
    fn linear_opacity_masks_multiply_complete_overlapping_scene_under_transform() {
        let black = || {
            solid_path(
                Path::rect(Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 16.0,
                    height: 16.0,
                }),
                Color::BLACK,
            )
        };
        let mut group = GroupElement {
            transform: Transform {
                a: 1.5,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 2.0,
                f: 3.0,
            },
            clip: Some(Path::rect(Rect {
                x: 0.0,
                y: 0.0,
                width: 16.0,
                height: 12.0,
            })),
            opacity: 0.5,
            effects: vec![linear_test_mask(16.0), linear_test_mask(16.0)],
            children: vec![black(), black()],
        };
        let render =
            |g| render_page_to_pixmap(&page(vec![PositionedElement::Group(g)]), &[], 72.0).unwrap();
        let image = render(group.clone());
        // Device center14.5 maps to local8.333. Both opaque children are
        // composited once before the two masks and one group opacity.
        let alpha = (1.0_f64 - (14.5 - 2.0) / 24.0).powi(2) * 0.5;
        let expected = (255.0 * (1.0 - alpha)).round() as i16;
        let pixel = image.pixel(14, 8).unwrap();
        assert!((i16::from(pixel.red()) - expected).abs() <= 2);
        assert_eq!(rgb(image.pixel(14, 17).unwrap()), (255, 255, 255));
        if let Effect::LinearOpacityMask { stops, .. } = &mut group.effects[0] {
            stops[0].color.a = f64::NAN;
        }
        let invalid = render(group);
        assert_eq!(rgb(invalid.pixel(14, 8).unwrap()), (255, 255, 255));
    }

    #[test]
    fn linear_opacity_mask_includes_shadow_and_transparent_background() {
        let g = GroupElement {
            transform: Transform::IDENTITY,
            clip: None,
            opacity: 1.0,
            effects: vec![
                Effect::OuterShadow {
                    dx: 4.0,
                    dy: 0.0,
                    blur: 0.0,
                    color: Color::BLACK,
                },
                linear_test_mask(24.0),
            ],
            children: vec![solid_path(
                Path::rect(Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 16.0,
                    height: 16.0,
                }),
                Color::BLACK,
            )],
        };
        let p = page(vec![PositionedElement::Group(g)]);
        let image = super::render_page_to_pixmap_with_background(
            &p,
            &[],
            72.0,
            true,
            &mut super::RasterImageMemo::new(&[]),
            None,
        )
        .unwrap();
        // x18 is outside the child, inside its shadow and mask.
        let alpha = image.pixel(18, 8).unwrap().alpha();
        assert!((54..=62).contains(&alpha), "{alpha}");
        assert_eq!(image.pixel(25, 8).unwrap().alpha(), 0);
    }

    fn fx305_direct_pages(count: usize) -> LayoutResult {
        let mut fonts = oxml_layout::FontManager::new_deterministic().unwrap();
        let font = fonts.resolve_font(Some("Carlito"), false, false).unwrap();
        let pages = (0..count)
            .map(|index| {
                PageFrame::new(
                    index + 1,
                    120.0,
                    90.0,
                    vec![
                        crate::tests::fx305_text(&fonts, font, &format!("Page {index}"), 12.0),
                        PositionedElement::FilledRect {
                            rect: oxml_layout::Rect {
                                x: 5.0 + index as f64 * 3.0,
                                y: 40.0,
                                width: 20.0,
                                height: 10.0,
                            },
                            color: color(0.1, 0.4, 0.7),
                        },
                        crate::tests::fx305_image(
                            60.0,
                            crate::tests::fx305_rgba_png(4, 4, index as u8),
                            "image/png",
                        ),
                    ],
                )
                .into()
            })
            .collect();
        LayoutResult::new(pages, fonts.all_font_data(), None, vec![])
    }

    fn fx301_image(x: f64, data: &std::sync::Arc<[u8]>, content_type: &str) -> PositionedElement {
        PositionedElement::Image {
            rect: oxml_layout::Rect {
                x,
                y: 10.0,
                width: 16.0,
                height: 12.0,
            },
            data: std::sync::Arc::clone(data),
            content_type: content_type.to_owned(),
            media_id: MediaId::from_bytes(data),
        }
    }

    fn fx301_page(elements: Vec<PositionedElement>) -> std::sync::Arc<PageFrame> {
        PageFrame::new(1, 60.0, 40.0, elements).into()
    }

    const FX301_FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

    fn fx301_hash_bytes(seed: u64, bytes: &[u8]) -> u64 {
        bytes.iter().fold(seed, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    fn fx301_png_pixels_fnv(pages: &[Vec<u8>]) -> u64 {
        pages.iter().fold(FX301_FNV_OFFSET, |hash, page| {
            let pixmap = tiny_skia::Pixmap::decode_png(page).expect("decode opaque F301 page");
            assert_eq!((pixmap.width(), pixmap.height()), (60, 40));
            assert!(
                pixmap
                    .data()
                    .iter()
                    .skip(3)
                    .step_by(4)
                    .all(|alpha| *alpha == 255)
            );
            fx301_hash_bytes(hash, pixmap.data())
        })
    }

    fn fx301_counted<T>(
        force_sequential: bool,
        fail_spawn: bool,
        render: impl FnOnce() -> T,
    ) -> (T, super::Fx301RasterCounts) {
        let probe = std::sync::Arc::new(crate::Fx305Probe {
            force_sequential,
            fail_spawn,
            ..crate::Fx305Probe::default()
        });
        super::fx301_register_raster_counts(&probe);
        let installed = crate::fx305_install(Some(std::sync::Arc::clone(&probe)));
        let value = render();
        drop(installed);
        (value, super::fx301_take_raster_counts(&probe))
    }

    // PNG compression can differ when the workspace unifies flate2 backends.
    // Preserve the historical decoded pixels and compare exact PNG bytes for
    // routes sharing the same encoder in each build.
    const FX301_DIRECT_PIXELS: u64 = 7075817107485286829;
    const FX301_SEQUENCE_PIXELS: u64 = 8971916133249570091;
    const FX301_TIFF_BYTES: u64 = 15912186590944188565;

    #[test]
    fn fx301_recent_pixels_keep_each_paint_context() {
        use crate::tests::{fx305_broken_png, fx305_expect_parallel, fx305_rgba_png};
        let a: std::sync::Arc<[u8]> = fx305_rgba_png(5, 3, 17).into();
        let b: std::sync::Arc<[u8]> = fx305_rgba_png(3, 5, 90).into();
        let broken: std::sync::Arc<[u8]> = fx305_broken_png().into();
        let slot = 5 * 3 * 4;
        let png = RasterOptions {
            dpi: 72.0,
            format: RasterFormat::Png {
                transparent_background: false,
            },
        };
        let tiff = RasterOptions {
            dpi: 72.0,
            format: RasterFormat::Tiff,
        };

        // Pages 0 to 4 are direct and each draws A twice.
        let direct = LayoutResult::new(
            (0..5)
                .map(|_| {
                    fx301_page(vec![
                        fx301_image(2.0, &a, "image/png"),
                        fx301_image(30.0, &a, "image/png"),
                    ])
                })
                .collect(),
            vec![],
            None,
            vec![],
        );
        let all: Vec<usize> = (0..5).collect();
        let parallel = fx305_expect_parallel();
        let mut separate = Vec::new();
        for (name, force_sequential, fail_spawn, window_pairs) in [
            ("window off", true, false, false),
            ("default", false, false, parallel),
            ("fail spawn", false, true, false),
        ] {
            // Old work prepared every occurrence. One operation memo serves
            // every calling-thread page, each worker page prepares in its own.
            let expected = if window_pairs { 3 } else { 1 };
            let (pages, counts) =
                fx301_counted(force_sequential, fail_spawn, || {
                    match render_pages(&direct, &all, png).unwrap() {
                        RasterOutput::SeparatePages(pages) => pages,
                        RasterOutput::MultiPageTiff(_) => unreachable!(),
                    }
                });
            assert_eq!(fx301_png_pixels_fnv(&pages), FX301_DIRECT_PIXELS, "{name}");
            assert_eq!(counts.preparations, expected, "{name} render_pages");
            assert_eq!(counts.live_bytes, 0, "{name} memos dropped");
            assert_eq!(
                counts.peak_live_bytes,
                if window_pairs { 2 * slot } else { slot },
                "{name} concurrent memo slots"
            );
            let (legacy, counts) = fx301_counted(force_sequential, fail_spawn, || {
                super::render_all_pages(&direct, 72.0)
            });
            assert_eq!(legacy, pages, "{name} legacy PNG bytes");
            separate.push(pages);
            assert_eq!(counts.preparations, expected, "{name} render_all_pages");
            let (container, counts) = fx301_counted(force_sequential, fail_spawn, || {
                match render_pages(&direct, &all, tiff).unwrap() {
                    RasterOutput::MultiPageTiff(bytes) => bytes,
                    RasterOutput::SeparatePages(_) => unreachable!(),
                }
            });
            assert_eq!(
                fx301_hash_bytes(FX301_FNV_OFFSET, &container),
                FX301_TIFF_BYTES,
                "{name}"
            );
            assert_eq!(counts.preparations, 1, "{name} tiff");
        }
        assert!(separate.iter().all(|pages| *pages == separate[0]));

        // One slot: A,B,A prepares three times, A,invalid,A prepares A, tries
        // the invalid image and then hits A, and an invalid image is retried.
        // Each paint context keeps its own crop, mask and group output.
        let crop_group = |child: PositionedElement, opacity: f64| {
            PositionedElement::Group(GroupElement {
                transform: Transform::IDENTITY,
                clip: Some(Path::rect(oxml_layout::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 12.0,
                    height: 8.0,
                })),
                opacity,
                effects: vec![],
                children: vec![child],
            })
        };
        let sequences = LayoutResult::new(
            vec![
                fx301_page(vec![
                    fx301_image(1.0, &a, "image/png"),
                    fx301_image(20.0, &b, "image/png"),
                    fx301_image(40.0, &a, "image/png"),
                ]),
                fx301_page(vec![
                    fx301_image(1.0, &a, "image/png"),
                    fx301_image(20.0, &broken, "image/png"),
                    crop_group(fx301_image(4.0, &a, "image/png"), 0.5),
                    fx301_image(30.0, &broken, "image/png"),
                    fx301_image(40.0, &broken, "image/png"),
                ]),
                fx301_page(vec![
                    fx301_image(1.0, &std::sync::Arc::from(&[][..]), "image/png"),
                    crop_group(fx301_image(4.0, &b, "image/png"), 0.0),
                    PositionedElement::MarkedContent {
                        structure: None,
                        children: vec![fx301_image(20.0, &a, "image/png")],
                    },
                ]),
            ],
            vec![],
            None,
            vec![],
        );
        let pages: Vec<usize> = (0..3).collect();
        let (outputs, counts) = fx301_counted(true, false, || {
            match render_pages(&sequences, &pages, png).unwrap() {
                RasterOutput::SeparatePages(pages) => pages,
                RasterOutput::MultiPageTiff(_) => unreachable!(),
            }
        });
        assert_eq!(fx301_png_pixels_fnv(&outputs), FX301_SEQUENCE_PIXELS);
        // Page 0 prepares A, B, A. Page 1 hits A, tries the invalid image three
        // times and hits A between them. Page 2 skips the empty image and the
        // transparent group and hits A in the marked content.
        assert_eq!(counts.preparations, 3 + 3);
        // A fresh public call starts empty, the legacy single page included.
        let (single, counts) = fx301_counted(true, false, || {
            super::render_page_to_png(&sequences, 1, 72.0).unwrap()
        });
        assert_eq!(
            single, outputs[1],
            "single-page and selected-page PNG bytes"
        );
        assert_eq!(counts.preparations, 1 + 3);
    }

    #[test]
    fn fx301_cached_rgb_render_matches_uncached_and_reuses_scaled_images() {
        use crate::tests::fx305_rgba_png;
        let a: std::sync::Arc<[u8]> = fx305_rgba_png(5, 3, 17).into();
        let page = || {
            fx301_page(vec![
                fx301_image(2.0, &a, "image/png"),
                fx301_image(30.0, &a, "image/png"),
            ])
        };
        let layout = LayoutResult::new(vec![page(), page(), page()], vec![], None, vec![]);
        let mut cache = super::RasterImageCache::new();
        let (cached, counts) = fx301_counted(true, false, || {
            (0..3)
                .map(|page_index| {
                    super::render_page_to_rgb_with_cache(&layout, page_index, 72.0, &mut cache)
                        .expect("cached rgb renders")
                })
                .collect::<Vec<_>>()
        });
        // One source decode serves the first paint, the second paint on the
        // same page, and every later page at the same target size.
        assert_eq!(counts.preparations, 1);
        for (page_index, cached_page) in cached.iter().enumerate() {
            let expected =
                super::render_page_to_rgb(&layout, page_index, 72.0).expect("uncached rgb renders");
            assert_eq!(*cached_page, expected, "page {page_index}");
        }
        // A different DPI takes a new target size and matches the uncached path.
        let higher = super::render_page_to_rgb_with_cache(&layout, 0, 144.0, &mut cache)
            .expect("cached rgb renders");
        assert_eq!(
            higher,
            super::render_page_to_rgb(&layout, 0, 144.0).expect("uncached rgb renders")
        );
        // Clearing drops retained pixels so the image is prepared again.
        cache.clear();
        let (_, counts) = fx301_counted(true, false, || {
            super::render_page_to_rgb_with_cache(&layout, 1, 72.0, &mut cache)
                .expect("cached rgb renders")
        });
        assert_eq!(counts.preparations, 1);
    }

    fn fx301_reference_tent(src: &tiny_skia::Pixmap, dst_w: u32, dst_h: u32) -> tiny_skia::Pixmap {
        let sw = src.width() as usize;
        let sh = src.height() as usize;
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        let source = src.data();
        let x_weights = super::tent_weights(sw, dw);
        let y_weights = super::tent_weights(sh, dh);
        let mut horizontal = vec![0.0f32; dw * sh * 4];
        for (x, taps) in x_weights.iter().enumerate() {
            for y in 0..sh {
                let mut acc = [0.0f32; 4];
                for &(sx, weight) in taps {
                    let base = (y * sw + sx as usize) * 4;
                    for channel in 0..4 {
                        acc[channel] += f32::from(source[base + channel]) * weight;
                    }
                }
                let out = (y * dw + x) * 4;
                horizontal[out..out + 4].copy_from_slice(&acc);
            }
        }
        let mut pixmap = tiny_skia::Pixmap::new(dst_w, dst_h).expect("reference pixmap");
        let target = pixmap.data_mut();
        for (y, taps) in y_weights.iter().enumerate() {
            for x in 0..dw {
                let mut acc = [0.0f32; 4];
                for &(sy, weight) in taps {
                    let base = (sy as usize * dw + x) * 4;
                    for channel in 0..4 {
                        acc[channel] += horizontal[base + channel] * weight;
                    }
                }
                let alpha = acc[3].clamp(0.0, 255.0).round() as u8;
                let out = (y * dw + x) * 4;
                for channel in 0..3 {
                    target[out + channel] =
                        (acc[channel].clamp(0.0, 255.0).round() as u8).min(alpha);
                }
                target[out + 3] = alpha;
            }
        }
        pixmap
    }

    #[test]
    fn fx301_banded_tent_resample_matches_full_pass() {
        for (sw, sh, dw, dh) in [
            (37, 23, 15, 9),
            (13, 11, 40, 31),
            (64, 64, 32, 32),
            (5, 5, 4, 4),
            (61, 55, 53, 130),
            (17, 97, 49, 97),
            (90, 130, 45, 70),
        ] {
            let mut source = tiny_skia::Pixmap::new(sw, sh).expect("source pixmap");
            for (index, px) in source.data_mut().chunks_exact_mut(4).enumerate() {
                let mut value = (index as u32).wrapping_mul(2_654_435_761) ^ 0x9e37_79b9;
                value ^= value >> 15;
                value = value.wrapping_mul(0x85eb_ca6b);
                value ^= value >> 13;
                let alpha = (value & 0xff) as u8;
                let channel = |shift: u32| (((value >> shift) & 0xff) as u8).min(alpha);
                px[0] = channel(8);
                px[1] = channel(16);
                px[2] = channel(24);
                px[3] = alpha;
            }
            let scaled = super::scale_pixmap_tent(&source, dw, dh).expect("scaled pixmap");
            let reference = fx301_reference_tent(&source, dw, dh);
            assert_eq!(
                scaled.data(),
                reference.data(),
                "source {sw}x{sh} target {dw}x{dh}"
            );
        }
    }

    #[test]
    fn fx301_copy_opaque_pixmap_matches_draw_pixmap() {
        let mut src = tiny_skia::Pixmap::new(20, 14).expect("source pixmap");
        for (index, px) in src.data_mut().chunks_exact_mut(4).enumerate() {
            px[0] = (index * 7 % 251) as u8;
            px[1] = (index * 13 % 253) as u8;
            px[2] = (index * 29 % 255) as u8;
            px[3] = 255;
        }
        let base: Vec<u8> = (0..40 * 30 * 4)
            .map(|index| ((index * 53 + 17) % 256) as u8)
            .collect();
        let base_pixmap = || {
            let mut pixmap = tiny_skia::Pixmap::new(40, 30).expect("destination pixmap");
            pixmap.data_mut().copy_from_slice(&base);
            pixmap
        };
        for (left, top) in [
            (0, 0),
            (-5, -3),
            (10, 7),
            (30, 20),
            (-25, -20),
            (40, 0),
            (0, 30),
            (39, 29),
            (-20, 25),
        ] {
            let mut copied = base_pixmap();
            super::copy_opaque_pixmap(&mut copied, left, top, &src);
            let mut drawn = base_pixmap();
            drawn.draw_pixmap(
                left,
                top,
                src.as_ref(),
                &tiny_skia::PixmapPaint::default(),
                tiny_skia::Transform::identity(),
                None,
            );
            assert_eq!(copied.data(), drawn.data(), "offset {left},{top}");
        }
    }

    #[test]
    fn fx301_cached_opaque_render_matches_uncached() {
        use crate::tests::fx305_opaque_png;
        let opaque: std::sync::Arc<[u8]> = fx305_opaque_png(37, 23, 7).into();
        let layout = LayoutResult::new(
            vec![
                fx301_page(vec![fx301_image(2.0, &opaque, "image/png")]),
                fx301_page(vec![
                    fx301_image(2.0, &opaque, "image/png"),
                    PositionedElement::Group(GroupElement {
                        transform: Transform::IDENTITY,
                        clip: Some(Path::rect(oxml_layout::Rect {
                            x: 4.0,
                            y: 12.0,
                            width: 10.0,
                            height: 6.0,
                        })),
                        opacity: 1.0,
                        effects: vec![],
                        children: vec![fx301_image(2.0, &opaque, "image/png")],
                    }),
                ]),
                fx301_page(vec![PositionedElement::Image {
                    rect: oxml_layout::Rect {
                        x: -5.0,
                        y: -3.0,
                        width: 16.0,
                        height: 12.0,
                    },
                    data: std::sync::Arc::clone(&opaque),
                    content_type: "image/png".to_owned(),
                    media_id: MediaId::from_bytes(&opaque),
                }]),
            ],
            vec![],
            None,
            vec![],
        );
        let mut cache = super::RasterImageCache::new();
        let (cached, counts) = fx301_counted(true, false, || {
            (0..3)
                .map(|page_index| {
                    super::render_page_to_rgb_with_cache(&layout, page_index, 72.0, &mut cache)
                        .expect("cached rgb renders")
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(counts.preparations, 1);
        for (page_index, cached_page) in cached.iter().enumerate() {
            let expected =
                super::render_page_to_rgb(&layout, page_index, 72.0).expect("uncached rgb renders");
            assert_eq!(*cached_page, expected, "page {page_index}");
        }
    }

    #[test]
    fn fx305_bounded_jobs_and_pending_results() {
        use crate::tests::{fx305_expect_parallel, fx305_run};
        use crate::{Fx305Probe, render_to_pdf_checked};
        let layout = fx305_direct_pages(8);
        let all: Vec<usize> = (0..8).collect();
        let options = RasterOptions {
            dpi: 36.0,
            format: RasterFormat::Png {
                transparent_background: false,
            },
        };
        let (expected, _) = fx305_run(
            Fx305Probe {
                force_sequential: true,
                ..Fx305Probe::default()
            },
            || render_pages(&layout, &all, options).unwrap(),
        );
        // The first earlier job stalls until its later job is done, and each
        // worker waits until its caller partner started, so the two jobs of
        // the first pair overlap in time. No other job may start, and no
        // result from another pair may be pending when a job starts.
        let stalled = Fx305Probe {
            stall: vec![("raster", 0)],
            partner_gate: true,
            ..Fx305Probe::default()
        };
        let (output, probe) = fx305_run(stalled, || render_pages(&layout, &all, options).unwrap());
        assert_eq!(output, expected);
        let window = if fx305_expect_parallel() { 2 } else { 1 };
        {
            let state = probe.state.lock().unwrap();
            let pairs = [(0, 1), (2, 3), (4, 5), (6, 7)];
            let (mut violations, live) = crate::tests::fx305_window_violations(
                &state,
                "raster",
                &pairs,
                fx305_expect_parallel(),
            );
            if state.started_during_stall != vec![window] {
                violations.push(format!(
                    "started_during_stall {:?}",
                    state.started_during_stall
                ));
            }
            if state.started.len() != 8 {
                violations.push(format!("started {}", state.started.len()));
            }
            let workers = state
                .completed
                .iter()
                .filter(|(_, _, worker)| *worker)
                .count();
            if workers != if fx305_expect_parallel() { 4 } else { 0 } {
                violations.push(format!("worker jobs {workers}"));
            }
            println!(
                "fx305 raster ledger live_peak={live:?} max_held_bytes={} \
                 capacities={:?} workspace={:?}",
                state.max_held_bytes, state.capacities, state.workspace
            );
            assert!(
                violations.is_empty(),
                "raster window violations {violations:?}"
            );
            assert_eq!(state.max_held_bytes > 0, fx305_expect_parallel());
        }

        // The same bound holds for PDF page content after fonts and images.
        let (expected_pdf, _) = fx305_run(
            Fx305Probe {
                force_sequential: true,
                ..Fx305Probe::default()
            },
            || render_to_pdf_checked(&layout).unwrap(),
        );
        let stalled = Fx305Probe {
            stall: vec![("page", 0)],
            partner_gate: true,
            ..Fx305Probe::default()
        };
        let (pdf, probe) = fx305_run(stalled, || render_to_pdf_checked(&layout).unwrap());
        assert!(pdf == expected_pdf);
        let state = probe.state.lock().unwrap();
        let [observed] = state.started_during_stall[..] else {
            panic!("one stall: {:?}", state.started_during_stall);
        };
        let pages_started = state.started[..observed]
            .iter()
            .filter(|(stage, _)| *stage == "page")
            .count();
        let pairs = [(0, 1), (2, 3), (4, 5), (6, 7)];
        let (mut violations, live) =
            crate::tests::fx305_window_violations(&state, "page", &pairs, fx305_expect_parallel());
        if pages_started != window {
            violations.push(format!("pages started during stall {pages_started}"));
        }
        println!(
            "fx305 page ledger live_peak={live:?} max_held_bytes={}",
            state.max_held_bytes
        );
        assert!(
            violations.is_empty(),
            "page window violations {violations:?}"
        );
    }

    #[test]
    fn fx305_raster_errors_and_frontier() {
        use super::{RasterError, render_all_pages};
        use crate::Fx305Probe;
        use crate::tests::{fx305_expect_parallel, fx305_panic, fx305_run};
        let direct = fx305_direct_pages(3);
        let png = RasterOptions {
            dpi: 36.0,
            format: RasterFormat::Png {
                transparent_background: true,
            },
        };
        let jpeg = RasterOptions {
            dpi: 72.0,
            format: RasterFormat::Jpeg { quality: 60 },
        };
        // Earlier failed page versus a later panicking page.
        let zero = PageFrame::new(1, 0.0, 50.0, vec![]);
        let wide = PageFrame::new(1, 70_000.0, 1.0, vec![]);
        for (first, options) in [(zero.clone(), png), (wide, jpeg)] {
            let layout = layout(vec![first, direct.pages[1].as_ref().clone()]);
            for force_sequential in [true, false] {
                let probe = Fx305Probe {
                    force_sequential,
                    panic_job: vec![("raster", 1)],
                    ..Fx305Probe::default()
                };
                let (result, probe) = fx305_run(probe, || render_pages(&layout, &[0, 1], options));
                assert_eq!(result, Err(RasterError::InvalidDimensions));
                let ran_later = probe.state.lock().unwrap().started.contains(&("raster", 1));
                assert_eq!(ran_later, !force_sequential && fx305_expect_parallel());
            }
        }
        // An earlier consumer panic precedes a later job panic.
        for force_sequential in [true, false] {
            let probe = Fx305Probe {
                force_sequential,
                panic_job: vec![("raster", 2)],
                panic_consumer: vec![("raster", 0)],
                ..Fx305Probe::default()
            };
            let (message, _) = fx305_panic(probe, || render_pages(&direct, &[0, 2, 1], png));
            assert_eq!(
                message.as_deref(),
                Some("fx305 injected consumer panic raster 0")
            );
            let probe = Fx305Probe {
                force_sequential,
                panic_job: vec![("legacy", 1)],
                panic_consumer: vec![("legacy", 0)],
                ..Fx305Probe::default()
            };
            let (message, _) = fx305_panic(probe, || render_all_pages(&direct, 36.0));
            assert_eq!(
                message.as_deref(),
                Some("fx305 injected consumer panic legacy 0")
            );
        }
        // Legacy omission order: an earlier skipped page is normal progress.
        let skipping = layout(vec![
            zero,
            direct.pages[0].as_ref().clone(),
            direct.pages[1].as_ref().clone(),
        ]);
        let (expected, _) = fx305_run(
            Fx305Probe {
                force_sequential: true,
                ..Fx305Probe::default()
            },
            || render_all_pages(&skipping, 36.0),
        );
        assert_eq!(expected.len(), 2);
        let (images, _) = fx305_run(
            Fx305Probe {
                stall: vec![("legacy", 0)],
                ..Fx305Probe::default()
            },
            || render_all_pages(&skipping, 36.0),
        );
        assert_eq!(images, expected);
        // Validation order and TIFF stay sequential with no job.
        for (pages, options, error) in [
            (
                &[][..],
                RasterOptions {
                    dpi: f64::NAN,
                    format: RasterFormat::Tiff,
                },
                RasterError::InvalidDpi,
            ),
            (
                &[0, 0][..],
                RasterOptions {
                    dpi: 72.0,
                    format: RasterFormat::Jpeg { quality: 0 },
                },
                RasterError::InvalidJpegQuality { quality: 0 },
            ),
        ] {
            let (result, probe) = fx305_run(Fx305Probe::default(), || {
                render_pages(&direct, pages, options)
            });
            assert_eq!(result, Err(error));
            assert!(probe.state.lock().unwrap().started.is_empty());
        }
        let tiff = RasterOptions {
            dpi: 24.0,
            format: RasterFormat::Tiff,
        };
        let (output, probe) = fx305_run(Fx305Probe::default(), || {
            render_pages(&direct, &[2, 0, 1], tiff).unwrap()
        });
        assert!(matches!(output, RasterOutput::MultiPageTiff(_)));
        assert!(probe.state.lock().unwrap().started.is_empty());
    }

    #[test]
    fn fx_fast_draw_pixmap_matches_tiny_skia() {
        let mut src = tiny_skia::Pixmap::new(256, 256).expect("source pixmap");
        let mut dst = tiny_skia::Pixmap::new(256, 256).expect("destination pixmap");
        let mut seed = 0x9e37_79b9u32;
        for (index, (src_px, dst_px)) in src
            .data_mut()
            .chunks_exact_mut(4)
            .zip(dst.data_mut().chunks_exact_mut(4))
            .enumerate()
        {
            let sa = (index & 0xff) as u8;
            let da = (index >> 8) as u8;
            let mut next = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            };
            let reduce =
                |value: u8, alpha: u8| -> u8 { (u32::from(value) % (u32::from(alpha) + 1)) as u8 };
            let sr = reduce(next(), sa);
            let sg = reduce(next(), sa);
            let sb = reduce(next(), sa);
            let dr = reduce(next(), da);
            let dg = reduce(next(), da);
            let db = reduce(next(), da);
            src_px.copy_from_slice(&[sr, sg, sb, sa]);
            dst_px.copy_from_slice(&[dr, dg, db, da]);
        }
        let mut mask = tiny_skia::Mask::new(256, 256).expect("mask");
        for (i, value) in mask.data_mut().iter_mut().enumerate() {
            *value = if i % 5 == 0 {
                0
            } else {
                ((i * 37) & 0xff) as u8
            };
        }
        for mask_option in [None, Some(&mask)] {
            for opacity in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
                for &(x, y) in &[(0, 0), (-7, 5), (3, -9), (200, 240), (-300, -300)] {
                    let mut fast = dst.clone();
                    let mut reference = dst.clone();
                    let paint = tiny_skia::PixmapPaint {
                        opacity,
                        ..tiny_skia::PixmapPaint::default()
                    };
                    let applied = super::draw_pixmap_fast_source_over(
                        &mut fast,
                        x,
                        y,
                        src.as_ref(),
                        &paint,
                        tiny_skia::Transform::identity(),
                        mask_option,
                        None,
                    );
                    assert!(applied);
                    reference.draw_pixmap(
                        x,
                        y,
                        src.as_ref(),
                        &paint,
                        tiny_skia::Transform::identity(),
                        mask_option,
                    );
                    assert_eq!(
                        fast.data(),
                        reference.data(),
                        "masked={} opacity {opacity} offset {x},{y}",
                        mask_option.is_some()
                    );
                }
            }
        }
    }

    #[test]
    fn fx_fast_linear_gradient_matches_tiny_skia() {
        use super::LayoutPaint;
        use oxml_layout::{Color, GradientStop, Point as LayoutPoint};
        use tiny_skia::Pixmap;

        fn base_pixmap(width: u32, height: u32) -> Pixmap {
            let mut pixmap = Pixmap::new(width, height).expect("pixmap");
            let mut seed = 0x1234_5678u32;
            for (index, chunk) in pixmap.data_mut().chunks_exact_mut(4).enumerate() {
                let mut next = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                };
                let a = if index % 3 == 0 {
                    255
                } else {
                    (index & 0x7f) as u8
                };
                let reduce = |v: u8, a: u8| (u32::from(v) % (u32::from(a) + 1)) as u8;
                chunk[0] = reduce(next(), a);
                chunk[1] = reduce(next(), a);
                chunk[2] = reduce(next(), a);
                chunk[3] = a;
            }
            pixmap
        }

        let mut stops = Vec::with_capacity(257);
        for i in 0..=256 {
            let t = f64::from(i) / 256.0;
            stops.push(GradientStop {
                offset: t,
                color: Color {
                    r: t.powf(2.2),
                    g: (1.0 - t).powf(2.2),
                    b: (t * 0.7 + 0.1).clamp(0.0, 1.0),
                    a: 1.0,
                },
            });
        }
        let make_path = |kind: u32| -> tiny_skia::Path {
            let mut builder = tiny_skia::PathBuilder::new();
            match kind {
                0 => {
                    builder.move_to(0.0, 0.0);
                    builder.line_to(160.0, 0.0);
                    builder.line_to(160.0, 40.0);
                    builder.line_to(0.0, 40.0);
                    builder.close();
                }
                1 => {
                    builder.move_to(20.3, 10.7);
                    builder.line_to(150.2, 30.1);
                    builder.line_to(80.6, 95.4);
                    builder.close();
                }
                _ => {
                    builder.move_to(30.0, 50.0);
                    builder.cubic_to(60.0, -10.0, 140.0, 20.0, 170.0, 70.0);
                    builder.quad_to(100.0, 100.0, 15.0, 80.0);
                    builder.close();
                }
            }
            builder.finish().expect("path")
        };
        let transforms = [
            tiny_skia::Transform::from_row(-1.37, 0.0, 0.0, 1.37, 150.4, 20.6),
            tiny_skia::Transform::from_row(0.9, 0.25, -0.3, 1.1, 25.7, 12.2),
            tiny_skia::Transform::identity(),
        ];
        for &(width, height) in &[(200u32, 120u32), (37, 29)] {
            let base = base_pixmap(width, height);
            for (ti, &transform) in transforms.iter().enumerate() {
                for kind in 0..3u32 {
                    let start = LayoutPoint {
                        x: 10.0 + ti as f64 * 3.5,
                        y: 5.0,
                    };
                    let end = LayoutPoint {
                        x: 120.0 - ti as f64 * 2.0,
                        y: 55.0 + ti as f64 * 4.0,
                    };
                    let layout_paint = LayoutPaint::Linear {
                        start,
                        end,
                        stops: stops.clone(),
                        extend: (true, true),
                    };
                    let skia_paint = super::raster_paint(&layout_paint).expect("paint");
                    let path = make_path(kind);
                    let mut fast = base.clone();
                    let applied = super::try_fill_linear_gradient_fast(
                        &mut fast,
                        &path,
                        oxml_layout::FillRule::NonZero,
                        &layout_paint,
                        transform,
                    );
                    assert!(applied, "fast path declined");
                    let mut reference = base.clone();
                    reference.fill_path(
                        &path,
                        &skia_paint,
                        tiny_skia::FillRule::Winding,
                        transform,
                        None,
                    );
                    if fast.data() != reference.data() {
                        let mut mismatch = None;
                        for (i, (a, b)) in fast
                            .data()
                            .chunks_exact(4)
                            .zip(reference.data().chunks_exact(4))
                            .enumerate()
                        {
                            if a != b {
                                mismatch = Some((
                                    i as u32 % width,
                                    i as u32 / width,
                                    a.to_vec(),
                                    b.to_vec(),
                                ));
                                break;
                            }
                        }
                        panic!(
                            "mismatch size={width}x{height} transform#{ti} path#{kind}: {mismatch:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fx_alpha_bounds_matches_reference() {
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 24
        };
        for &(width, height) in &[
            (1usize, 1usize),
            (4, 4),
            (7, 5),
            (16, 9),
            (17, 13),
            (33, 21),
        ] {
            for case in 0..4 {
                let mut pixmap =
                    tiny_skia::Pixmap::new(width as u32, height as u32).expect("pixmap");
                let data = pixmap.data_mut();
                match case {
                    0 => {}
                    1 => {
                        for _ in 0..3 {
                            let x = (next() as usize) % width;
                            let y = (next() as usize) % height;
                            data[(y * width + x) * 4 + 3] = (next() as u8).max(1);
                        }
                    }
                    _ => {
                        for pixel in data.chunks_exact_mut(4) {
                            let alpha = next() as u8;
                            pixel[3] = alpha;
                            for channel in 0..3 {
                                pixel[channel] = (next() % (u32::from(alpha) + 1)) as u8;
                            }
                        }
                    }
                }
                let mut expected: Option<(usize, usize, usize, usize)> = None;
                for (index, pixel) in data.chunks_exact(4).enumerate() {
                    if pixel.iter().any(|&byte| byte != 0) {
                        let x = index % width;
                        let y = index / width;
                        expected = Some(match expected {
                            None => (x, y, x, y),
                            Some((left, top, right, bottom)) => {
                                (left.min(x), top.min(y), right.max(x), bottom.max(y))
                            }
                        });
                    }
                }
                assert_eq!(
                    super::alpha_bounds(&pixmap),
                    expected,
                    "size {width}x{height} case {case}"
                );
            }
        }
    }

    #[test]
    fn fx_scale_pixmap_tent_matches_reference() {
        let mut seed = 0x0bad_f00du32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 24
        };
        let sizes = [
            (5usize, 3usize, 17usize, 11usize),
            (23, 19, 9, 7),
            (1, 1, 3, 2),
            (64, 48, 63, 47),
            (32, 32, 33, 33),
            (7, 5, 31, super::TENT_BAND_ROWS + 5),
        ];
        for &(sw, sh, dw, dh) in &sizes {
            let mut src = tiny_skia::Pixmap::new(sw as u32, sh as u32).expect("source");
            for pixel in src.data_mut().chunks_exact_mut(4) {
                let alpha = next() as u8;
                pixel[3] = alpha;
                for channel in 0..3 {
                    pixel[channel] = (next() % (u32::from(alpha) + 1)) as u8;
                }
            }
            let actual = super::scale_pixmap_tent(&src, dw as u32, dh as u32).expect("scaled");
            let x_weights = super::tent_weights(sw, dw);
            let y_weights = super::tent_weights(sh, dh);
            let source = src.data();
            let mut horizontal = vec![vec![0.0f32; dw * 4]; sh];
            for sy in 0..sh {
                for x in 0..dw {
                    let dst = &mut horizontal[sy][x * 4..x * 4 + 4];
                    for &(sx, weight) in &x_weights[x] {
                        let base = (sy * sw + sx as usize) * 4;
                        for channel in 0..4 {
                            dst[channel] += f32::from(source[base + channel]) * weight;
                        }
                    }
                }
            }
            let mut expected = vec![0u8; dw * dh * 4];
            for y in 0..dh {
                let mut final_row = vec![0.0f32; dw * 4];
                for &(sy, weight) in &y_weights[y] {
                    let row = &horizontal[sy as usize];
                    for (out, &value) in final_row.iter_mut().zip(row.iter()) {
                        *out += value * weight;
                    }
                }
                let out_row = &mut expected[y * dw * 4..(y + 1) * dw * 4];
                for x in 0..dw {
                    let base = x * 4;
                    let alpha = final_row[base + 3].clamp(0.0, 255.0).round() as u8;
                    for channel in 0..3 {
                        out_row[base + channel] =
                            (final_row[base + channel].clamp(0.0, 255.0).round() as u8).min(alpha);
                    }
                    out_row[base + 3] = alpha;
                }
            }
            assert_eq!(actual.data(), &expected[..], "size {sw}x{sh} -> {dw}x{dh}");
        }
    }

    #[test]
    fn fx_alpha_bounds_region_matches_full_scan() {
        let mut seed = 0x2468_ace1u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 24
        };
        for &(width, height) in &[(1usize, 1usize), (7, 5), (33, 21), (64, 48)] {
            let mut pixmap = tiny_skia::Pixmap::new(width as u32, height as u32).expect("pixmap");
            for pixel in pixmap.data_mut().chunks_exact_mut(4) {
                let alpha = next() as u8;
                pixel[3] = alpha;
                for channel in 0..3 {
                    pixel[channel] = (next() % (u32::from(alpha) + 1)) as u8;
                }
            }
            let expected = super::alpha_bounds(&pixmap);
            let Some((left, top, right, bottom)) = expected else {
                continue;
            };
            let region = (left, top, right, bottom);
            assert_eq!(
                super::alpha_bounds_region(&pixmap, Some(region)),
                expected,
                "size {width}x{height}"
            );
            assert_eq!(
                super::alpha_bounds_region(
                    &pixmap,
                    Some((
                        left.saturating_sub(3),
                        top.saturating_sub(3),
                        (right + 3).min(width - 1),
                        (bottom + 3).min(height - 1),
                    )),
                ),
                expected,
                "padded region {width}x{height}"
            );
            assert_eq!(
                super::alpha_bounds_region(&pixmap, Some((width, 0, width, 1))),
                None
            );
        }
    }

    #[test]
    fn fx_pretransformed_solid_fill_matches_tiny_skia() {
        let mut builder = tiny_skia::PathBuilder::new();
        builder.move_to(2.3, 4.7);
        builder.line_to(28.1, 6.2);
        builder.quad_to(35.4, 18.9, 21.7, 30.5);
        builder.cubic_to(12.2, 34.1, 5.8, 24.4, 9.1, 11.3);
        builder.close();
        let path = builder.finish().expect("path");
        let transform = tiny_skia::Transform::from_row(1.37, 0.11, -0.07, 1.21, 4.55, 2.25);
        let mut paint = tiny_skia::Paint::default();
        paint.anti_alias = true;
        let mut opaque_mask = tiny_skia::Mask::new(48, 40).expect("mask");
        opaque_mask.data_mut().fill(255);
        assert!(super::clip_mask_opaque_over(&opaque_mask, 0, 0, 47, 39));
        let background = tiny_skia::Color::from_rgba8(30, 60, 90, 255);
        for alpha in [190u8, 255] {
            paint.set_color_rgba8(90, 140, 200, alpha);
            let mut direct = tiny_skia::Pixmap::new(48, 40).expect("pixmap");
            direct.fill(background);
            direct.fill_path(&path, &paint, tiny_skia::FillRule::Winding, transform, None);
            let transformed = path.clone().transform(transform).expect("transformed");
            let mut pretransformed = tiny_skia::Pixmap::new(48, 40).expect("pixmap");
            pretransformed.fill(background);
            pretransformed.fill_path(
                &transformed,
                &paint,
                tiny_skia::FillRule::Winding,
                tiny_skia::Transform::identity(),
                None,
            );
            assert_eq!(direct.data(), pretransformed.data(), "alpha {alpha}");
            let mut masked = tiny_skia::Pixmap::new(48, 40).expect("pixmap");
            masked.fill(background);
            masked.fill_path(
                &transformed,
                &paint,
                tiny_skia::FillRule::Winding,
                tiny_skia::Transform::identity(),
                Some(&opaque_mask),
            );
            if alpha == 255 {
                // Opaque SourceOver is strength-reduced to Source without a mask,
                // which rounds AA coverage differently; keep the mask to stay exact.
                assert!(
                    super::clip_for_path(Some(&opaque_mask), &transformed, &paint, 2.0).is_some()
                );
            } else {
                assert!(
                    super::clip_for_path(Some(&opaque_mask), &transformed, &paint, 2.0).is_none()
                );
                assert_eq!(direct.data(), masked.data(), "masked alpha {alpha}");
            }
        }
    }

    #[test]
    fn fx_intersect_mask_with_path_matches_tiny_skia() {
        let mut seed = 0x1357_9bdfu32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 24
        };
        for &(width, height) in &[(17u32, 13u32), (64, 48)] {
            for case in 0..24 {
                let mut base = tiny_skia::Mask::new(width, height).expect("mask");
                for byte in base.data_mut() {
                    *byte = next() as u8;
                }
                let mut builder = tiny_skia::PathBuilder::new();
                if case % 2 == 0 {
                    let x0 = f32::from(next() as u8) * 0.25 - 3.0;
                    let y0 = f32::from(next() as u8) * 0.25 - 3.0;
                    let x1 = x0 + f32::from(next() as u8) * 0.2 + 0.3;
                    let y1 = y0 + f32::from(next() as u8) * 0.2 + 0.3;
                    if let Some(rect) = tiny_skia::Rect::from_ltrb(x0, y0, x1, y1) {
                        builder.push_rect(rect);
                    } else {
                        continue;
                    }
                } else {
                    let count = 3 + (next() as usize % 5);
                    for index in 0..count {
                        let x = f32::from(next() as u8) * 0.3 - 4.0;
                        let y = f32::from(next() as u8) * 0.3 - 4.0;
                        if index == 0 {
                            builder.move_to(x, y);
                        } else {
                            builder.line_to(x, y);
                        }
                    }
                    builder.close();
                }
                let Some(path) = builder.finish() else {
                    continue;
                };
                let angle = (next() as f32) * 0.04;
                let transform = tiny_skia::Transform::from_row(
                    0.75 + (next() as f32) * 0.02,
                    angle * 0.2,
                    -angle * 0.2,
                    0.8 + (next() as f32) * 0.02,
                    1.25 + (next() as f32) * 0.1,
                    -0.75 - (next() as f32) * 0.1,
                );
                let rule = if case % 3 == 0 {
                    tiny_skia::FillRule::EvenOdd
                } else {
                    tiny_skia::FillRule::Winding
                };
                let mut expected = base.clone();
                expected.intersect_path(&path, rule, true, transform);
                let Some(transformed) = path.clone().transform(transform) else {
                    continue;
                };
                let mut actual = base.clone();
                if !super::intersect_mask_with_path(&mut actual, &transformed, rule) {
                    actual.intersect_path(
                        &transformed,
                        rule,
                        true,
                        tiny_skia::Transform::identity(),
                    );
                }
                assert_eq!(
                    actual.data(),
                    expected.data(),
                    "size {width}x{height} case {case}"
                );
            }
        }
    }
}
