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
                let child_mask = match group.clip.as_ref() {
                    Some(clip) => {
                        let Some(path) = build_path(clip) else {
                            continue;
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
                        if mask.is_some() {
                            child_mask.intersect_path(
                                &path,
                                fill_rule(clip.fill_rule),
                                true,
                                child_transform,
                            );
                        } else {
                            child_mask.fill_path(
                                &path,
                                fill_rule(clip.fill_rule),
                                true,
                                child_transform,
                            );
                        }
                        Some(child_mask)
                    }
                    None => None,
                };
                let child_mask_ref = child_mask.as_ref().or(mask);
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
                        images,
                        cache,
                    );
                    if group.effects.is_empty() {
                        pixmap.draw_pixmap(
                            0,
                            0,
                            layer.as_ref(),
                            &PixmapPaint {
                                opacity,
                                ..PixmapPaint::default()
                            },
                            Transform::identity(),
                            None,
                        );
                    } else if let Some(mut composited) =
                        Pixmap::new(pixmap.width(), pixmap.height())
                    {
                        render_group_effects(
                            &mut composited,
                            &layer,
                            &group.effects,
                            child_transform,
                            effect_mask,
                        );
                        composited.draw_pixmap(
                            0,
                            0,
                            layer.as_ref(),
                            &PixmapPaint::default(),
                            Transform::identity(),
                            None,
                        );
                        apply_linear_opacity_masks(
                            &mut composited,
                            &group.effects,
                            child_transform,
                        );
                        pixmap.draw_pixmap(
                            0,
                            0,
                            composited.as_ref(),
                            &PixmapPaint {
                                opacity,
                                ..PixmapPaint::default()
                            },
                            Transform::identity(),
                            composited_mask,
                        );
                    }
                }
            }
            PositionedElement::MarkedContent { children, .. } => {
                render_elements(pixmap, fonts, children, transform, mask, images, cache);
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

fn render_group_effects(
    pixmap: &mut Pixmap,
    layer: &Pixmap,
    effects: &[Effect],
    transform: Transform,
    mask: Option<&Mask>,
) {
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
        } else if let Effect::OuterShadow {
            dx,
            dy,
            blur,
            color,
        } = effect
        {
            let Some((left, top, right, bottom)) = alpha_bounds(layer) else {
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
            pixmap.draw_pixmap(
                left as i32 - blur_radius as i32 + (offset.x - origin.x).round() as i32,
                top as i32 - blur_radius as i32 + (offset.y - origin.y).round() as i32,
                shadow.as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                mask,
            );
        }
    }
}

fn alpha_bounds(layer: &Pixmap) -> Option<(usize, usize, usize, usize)> {
    let width = layer.width() as usize;
    let mut left = width;
    let mut top = layer.height() as usize;
    let mut right = 0;
    let mut bottom = 0;
    let mut found = false;
    for (index, pixel) in layer.data().chunks_exact(4).enumerate() {
        if pixel[3] == 0 {
            continue;
        }
        let x = index % width;
        let y = index / width;
        left = left.min(x);
        top = top.min(y);
        right = right.max(x);
        bottom = bottom.max(y);
        found = true;
    }
    found.then_some((left, top, right, bottom))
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
    let Some(path_geometry) = build_path(path) else {
        return;
    };
    let fill_texture = fill.and_then(grid_texture);
    if let Some(paint) =
        fill.and_then(|paint| raster_paint_with_texture(paint, fill_texture.as_ref()))
    {
        let paint_mask =
            fill.and_then(|paint| gradient_domain_mask(pixmap, paint, transform, mask));
        pixmap.fill_path(
            &path_geometry,
            &paint,
            fill_rule(path.fill_rule),
            transform,
            paint_mask.as_ref().or(mask),
        );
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
    let Some(face) = crate::font::instanced_face(font_data) else {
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
        if face.outline_glyph(gid, &mut builder).is_some()
            && let Some(path) = builder.finish()
        {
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
            pixmap.fill_path(&path, &paint, FillRule::Winding, outline_transform, mask);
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
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    glyph_transform.pre_scale(1.0, -1.0),
                    mask,
                );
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

/// Resamples a premultiplied RGBA pixmap with a separable tent filter.
fn scale_pixmap_tent(src: &Pixmap, dst_w: u32, dst_h: u32) -> Option<Pixmap> {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let source = src.data();
    let x_weights = tent_weights(sw, dw);
    let y_weights = tent_weights(sh, dh);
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
        for taps in &y_weights[band_start..band_end] {
            for &(sy, _) in taps {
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
            for (x, taps) in x_weights.iter().enumerate() {
                let mut r = 0.0f32;
                let mut g = 0.0f32;
                let mut b = 0.0f32;
                let mut a = 0.0f32;
                for &(sx, weight) in taps {
                    let base = sx as usize * 4;
                    r += f32::from(src_row[base]) * weight;
                    g += f32::from(src_row[base + 1]) * weight;
                    b += f32::from(src_row[base + 2]) * weight;
                    a += f32::from(src_row[base + 3]) * weight;
                }
                let out = x * 4;
                dst_row[out] = r;
                dst_row[out + 1] = g;
                dst_row[out + 2] = b;
                dst_row[out + 3] = a;
            }
        }
        for (row, taps) in y_weights[band_start..band_end].iter().enumerate() {
            let y = band_start + row;
            final_row.fill(0.0);
            for &(sy, weight) in taps {
                let row_offset = (sy as usize - sy_min) * dw * 4;
                let src_row = &horizontal[row_offset..row_offset + dw * 4];
                for i in 0..dw * 4 {
                    final_row[i] += src_row[i] * weight;
                }
            }
            let out_row = &mut target[y * dw * 4..(y + 1) * dw * 4];
            for x in 0..dw {
                let base = x * 4;
                let alpha = final_row[base + 3].clamp(0.0, 255.0).round() as u8;
                out_row[base] = (final_row[base].clamp(0.0, 255.0).round() as u8).min(alpha);
                out_row[base + 1] =
                    (final_row[base + 1].clamp(0.0, 255.0).round() as u8).min(alpha);
                out_row[base + 2] =
                    (final_row[base + 2].clamp(0.0, 255.0).round() as u8).min(alpha);
                out_row[base + 3] = alpha;
            }
        }
    }
    Some(pixmap)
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
            pixmap.draw_pixmap(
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
            pixmap.draw_pixmap(
                left,
                top,
                (*img_pixmap).as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                mask,
            );
            return;
        }
        if let Some(scaled) = scale_pixmap_tent(img_pixmap.as_ref(), target_w, target_h) {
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
                pixmap.draw_pixmap(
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
        // Convert RGB to RGBA
        let mut rgba = Vec::with_capacity(decoded.width as usize * decoded.height as usize * 4);
        if let Some(alpha) = &decoded.alpha {
            for (rgb, &a) in decoded.data.chunks_exact(3).zip(alpha.iter()) {
                let color = tiny_skia::ColorU8::from_rgba(rgb[0], rgb[1], rgb[2], a).premultiply();
                rgba.extend_from_slice(&[color.red(), color.green(), color.blue(), color.alpha()]);
            }
        } else {
            for rgb in decoded.data.chunks_exact(3) {
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        let size = tiny_skia::IntSize::from_wh(decoded.width, decoded.height);
        size.and_then(|s| Pixmap::from_vec(rgba, s))
    } else if decoded.color_space == "DeviceGray" {
        // Convert grayscale to RGBA
        let mut rgba = Vec::with_capacity(decoded.width as usize * decoded.height as usize * 4);
        for &gray in &decoded.data {
            rgba.push(gray);
            rgba.push(gray);
            rgba.push(gray);
            rgba.push(255);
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
}
