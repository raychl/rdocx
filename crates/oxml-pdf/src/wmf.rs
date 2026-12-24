//! A bounded Windows Metafile (WMF) player for static slide pictures.
//!
//! Handles the 16-bit placeable and standard WMF records that appear in real
//! Office and WPS decks: device state, pens/brushes/fonts, clipping,
//! polygons, polylines and `META_EXTTEXTOUT` text rasterized from caller font
//! data. Unsupported records are skipped; malformed input returns `None`.

use std::collections::HashMap;
use std::rc::Rc;

use oxml_layout::FontData;

use crate::image::DecodedImage;

const MAX_WMF_DECODED_BYTES: u64 = 64 * 1024 * 1024;
const MAX_WMF_SAVED_DC: usize = 64;
const META_EOF: u32 = 0x0000;
const META_SETBKMODE: u32 = 0x0102;
const META_SETMAPMODE: u32 = 0x0103;
const META_RESTOREDC: u32 = 0x0127;
const META_SELECTCLIPREGION: u32 = 0x012c;
const META_SELECTOBJECT: u32 = 0x012d;
const META_SETTEXTALIGN: u32 = 0x012e;
const META_DELETEOBJECT: u32 = 0x01f0;
const META_SETTEXTCOLOR: u32 = 0x0209;
const META_SETWINDOWORG: u32 = 0x020b;
const META_SETWINDOWEXT: u32 = 0x020c;
const META_CREATEPENINDIRECT: u32 = 0x02fa;
const META_CREATEFONTINDIRECT: u32 = 0x02fb;
const META_CREATEBRUSHINDIRECT: u32 = 0x02fc;
const META_POLYGON: u32 = 0x0324;
const META_POLYLINE: u32 = 0x0325;
const META_INTERSECTCLIPRECT: u32 = 0x0416;
const META_EXTTEXTOUT: u32 = 0x0a32;
const META_SAVEDC: u32 = 0x001e;

fn u16_at(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        data.get(offset..offset.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn i16_at(data: &[u8], offset: usize) -> Option<i16> {
    Some(i16::from_le_bytes(
        data.get(offset..offset.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        data.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn i32_at(data: &[u8], offset: usize) -> Option<i32> {
    Some(i32::from_le_bytes(
        data.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}

/// A size is a 32-bit word count. A record function is the low 16-bit word
/// right after it.
fn record_at(data: &[u8], offset: usize) -> Option<(usize, u32, usize)> {
    let words = usize::try_from(u32_at(data, offset)?).ok()?;
    let size = words.checked_mul(2)?;
    let kind = u32::from(u16_at(data, offset.checked_add(4)?)?);
    Some((size, kind, offset.checked_add(size)?))
}

/// A COLORREF is 0x00BBGGRR.
fn colour(value: u32) -> tiny_skia::Color {
    tiny_skia::Color::from_rgba8(
        (value & 0xff) as u8,
        ((value >> 8) & 0xff) as u8,
        ((value >> 16) & 0xff) as u8,
        255,
    )
}

#[derive(Clone, Copy)]
struct Pen {
    colour: tiny_skia::Color,
    width: f64,
}

#[derive(Clone)]
pub(crate) struct Font {
    pub(crate) height: f64,
    pub(crate) bold: bool,
    /// The requested `lfWeight` (400 when absent), compared with the real
    /// face weight of caller fonts.
    pub(crate) weight: u16,
    pub(crate) face_probe: String,
}

#[derive(Clone)]
enum Object {
    Pen(Option<Pen>),
    Brush(Option<tiny_skia::Color>),
    Font(Font),
}

#[derive(Clone)]
struct State {
    pen: Option<Pen>,
    brush: Option<tiny_skia::Color>,
    font: Option<Font>,
    text_colour: tiny_skia::Color,
    text_align: u16,
    window_org: (f64, f64),
    window_ext: (f64, f64),
    map_mode: u16,
    clip: Option<Rc<tiny_skia::Mask>>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            pen: Some(Pen {
                colour: tiny_skia::Color::BLACK,
                width: 0.0,
            }),
            brush: Some(tiny_skia::Color::WHITE),
            font: None,
            text_colour: tiny_skia::Color::BLACK,
            text_align: 0,
            window_org: (0.0, 0.0),
            window_ext: (1.0, 1.0),
            map_mode: 1,
            clip: None,
        }
    }
}

/// One caller font face parsed once per metafile.
pub(crate) struct FaceEntry<'a> {
    face: ttf_parser::Face<'a>,
    font: &'a FontData,
    units: f32,
    families: Vec<String>,
}

pub(crate) fn build_face_entries<'a>(fonts: &'a [FontData]) -> Vec<FaceEntry<'a>> {
    let mut faces = Vec::new();
    for font in fonts {
        let Ok(face) = ttf_parser::Face::parse(&font.data, font.face_index) else {
            continue;
        };
        let families = face
            .names()
            .into_iter()
            .filter(|name| {
                name.name_id == ttf_parser::name_id::FAMILY
                    || name.name_id == ttf_parser::name_id::FULL_NAME
            })
            .filter_map(|name| name.to_string())
            .collect();
        faces.push(FaceEntry {
            units: f32::from(face.units_per_em()).max(1.0),
            face,
            font,
            families,
        });
    }
    faces
}

/// Whether a requested family names `candidate` directly or through a
/// standard metric-compatible/alias pair.
fn family_matches(requested: &str, candidate: &str) -> bool {
    let requested = requested.trim().to_lowercase();
    let candidate = candidate.trim().to_lowercase();
    requested == candidate
        || matches!(
            (requested.as_str(), candidate.as_str()),
            ("calibri", "carlito")
                | ("carlito", "calibri")
                | ("cambria", "caladea")
                | ("caladea", "cambria")
                | ("microsoft yahei", "微软雅黑")
                | ("微软雅黑", "microsoft yahei")
                | ("simsun", "宋体")
                | ("宋体", "simsun")
                | ("simhei", "黑体")
                | ("黑体", "simhei")
                | ("kaiti", "楷体")
                | ("楷体", "kaiti")
                | ("fangsong", "仿宋")
                | ("仿宋", "fangsong")
        )
}

fn pick_face(faces: &[FaceEntry<'_>], font: &Font, chars: &[char]) -> Option<usize> {
    let requested = font.face_probe.trim().to_lowercase();
    let mut best: Option<(i64, usize)> = None;
    for (index, entry) in faces.iter().enumerate() {
        let covered = chars
            .iter()
            .filter(|ch| entry.face.glyph_index(**ch).is_some())
            .count();
        if covered == 0 {
            continue;
        }
        let mut score = covered as i64 * 100;
        // A matched explicit request outranks any weight or coverage bonus
        // so caller fonts listed under the requested family are preferred.
        if !requested.is_empty()
            && entry
                .families
                .iter()
                .any(|family| family_matches(&requested, family))
        {
            score += 1_000_000;
        }
        // Otherwise prefer the face whose real weight is nearest to the
        // requested one; a caller `bold` flag alone cannot distinguish a
        // CJK family's regular and bold faces.
        let actual = entry.face.weight().to_number();
        let requested_weight = if font.weight == 0 { 400 } else { font.weight };
        let distance = (i32::from(actual) - i32::from(requested_weight)).abs() as i64;
        score -= distance.min(900);
        if entry.font.bold == font.bold {
            score += 5;
        }
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, index));
        }
    }
    best.map(|(_, index)| index)
}

/// Advance widths for a run from the face that [`draw_metafile_text`] picks.
pub(crate) fn glyph_advances(
    faces: &[FaceEntry<'_>],
    font: &Font,
    chars: &[char],
    size: f32,
) -> Option<Vec<f32>> {
    let index = pick_face(faces, font, chars)?;
    let scale = size / faces[index].units;
    let face = &faces[index].face;
    Some(
        chars
            .iter()
            .map(|ch| {
                face.glyph_index(*ch)
                    .and_then(|glyph| face.glyph_hor_advance(glyph))
                    .map(|advance| f32::from(advance) * scale)
                    .unwrap_or(size)
            })
            .collect(),
    )
}

/// Rasterize one run of metafile text outlines with caller faces.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_metafile_text(
    pixmap: &mut tiny_skia::Pixmap,
    faces: &[FaceEntry<'_>],
    font: &Font,
    chars: &[char],
    advances: &[f32],
    size: f32,
    colour: tiny_skia::Color,
    start_x: f32,
    baseline: f32,
    clip: Option<&tiny_skia::Mask>,
) -> bool {
    let Some(best) = pick_face(faces, font, chars) else {
        return false;
    };
    let bold_face = faces[best].face.weight().to_number() >= 600;
    let scale = size / faces[best].units;
    let mut paint = tiny_skia::Paint::default();
    paint.set_color(colour);
    paint.anti_alias = true;
    let face = &faces[best].face;
    let mut pen_x = start_x;
    let mut drew = false;
    for (index, ch) in chars.iter().enumerate() {
        if let Some(glyph) = face.glyph_index(*ch) {
            let mut builder = OutlinePath::new();
            if face.outline_glyph(glyph, &mut builder).is_some()
                && let Some(path) = builder.finish()
            {
                let transform =
                    tiny_skia::Transform::from_row(scale, 0.0, 0.0, -scale, pen_x, baseline);
                if let Some(transformed) = path.clone().transform(transform) {
                    let glyph_clip = crate::raster::clip_for_path(clip, &transformed, &paint, 2.0);
                    pixmap.fill_path(
                        &transformed,
                        &paint,
                        tiny_skia::FillRule::Winding,
                        tiny_skia::Transform::identity(),
                        glyph_clip,
                    );
                }
                // WPS/Office embeds a bold request against a regular face in
                // some WMFs; a 1/24-em offset widen matches GDI's simulation.
                if font.bold && !bold_face {
                    let bold_transform = tiny_skia::Transform::from_row(
                        scale,
                        0.0,
                        0.0,
                        -scale,
                        pen_x + size / 24.0,
                        baseline,
                    );
                    if let Some(transformed) = path.clone().transform(bold_transform) {
                        let bold_clip =
                            crate::raster::clip_for_path(clip, &transformed, &paint, 2.0);
                        pixmap.fill_path(
                            &transformed,
                            &paint,
                            tiny_skia::FillRule::Winding,
                            tiny_skia::Transform::identity(),
                            bold_clip,
                        );
                    }
                }
                drew = true;
            }
        }
        pen_x += advances.get(index).copied().unwrap_or(size);
    }
    drew
}

/// Intersect an existing clip mask with an axis-aligned rectangle in place.
///
/// Matches `fill_path(rect) -> (dst * src + 127) / 255` on every pixel while
/// only scanning the rectangle's pixel bounding box. Outside that box the new
/// rect coverage is zero, so those rows and columns are cleared directly.
fn intersect_clip_rect_mask(mask: &mut tiny_skia::Mask, rect: tiny_skia::Rect) -> Option<()> {
    let width = mask.width() as i64;
    let height = mask.height() as i64;
    if width == 0 || height == 0 {
        return Some(());
    }
    let (left, top, right, bottom) = (rect.left(), rect.top(), rect.right(), rect.bottom());
    let ix0 = (f64::from(left.floor()) as i64 - 1).clamp(0, width);
    let ix1 = (f64::from(right.ceil()) as i64 + 1).clamp(0, width);
    let iy0 = (f64::from(top.floor()) as i64 - 1).clamp(0, height);
    let iy1 = (f64::from(bottom.ceil()) as i64 + 1).clamp(0, height);
    if ix0 >= ix1 || iy0 >= iy1 {
        mask.data_mut().fill(0);
        return Some(());
    }
    let bw = (ix1 - ix0) as u32;
    let bh = (iy1 - iy0) as u32;
    let mut local = tiny_skia::Mask::new(bw, bh)?;
    let mut builder = tiny_skia::PathBuilder::new();
    let local_rect = tiny_skia::Rect::from_ltrb(
        left - ix0 as f32,
        top - iy0 as f32,
        right - ix0 as f32,
        bottom - iy0 as f32,
    )?;
    builder.push_rect(local_rect);
    let local_path = builder.finish()?;
    local.fill_path(
        &local_path,
        tiny_skia::FillRule::Winding,
        true,
        tiny_skia::Transform::identity(),
    );

    let width = width as usize;
    let height = height as usize;
    let bw = bw as usize;
    let ix0 = ix0 as usize;
    let ix1 = ix1 as usize;
    let iy0 = iy0 as usize;
    let iy1 = iy1 as usize;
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
        let row_local = &local_data[(y - iy0) * bw..(y - iy0 + 1) * bw];
        for (dst, &src) in row[ix0..ix1].iter_mut().zip(row_local.iter()) {
            if src == 0 {
                *dst = 0;
            } else if src != 255 {
                *dst = ((u16::from(*dst) * u16::from(src) + 127) / 255) as u8;
            }
        }
    }
    Some(())
}

struct Player<'a> {
    state: State,
    saved: Vec<State>,
    objects: HashMap<u16, Object>,
    pixmap: tiny_skia::Pixmap,
    faces: Vec<FaceEntry<'a>>,
    /// Logical-to-pixel fallback scale for map modes without window extents.
    fallback_unit: (f64, f64),
    /// Clips created from the canvas edge (a saved/restored DC toggles between
    /// none and the same rectangle repeatedly in Office-generated WMFs).
    clip_rect_cache: Vec<([u32; 4], Rc<tiny_skia::Mask>)>,
    drew: bool,
}

impl<'a> Player<'a> {
    /// Logical coordinates to raster pixels for the active mapping mode.
    fn map(&self, x: f64, y: f64) -> (f32, f32) {
        let (sx, sy) = if matches!(self.state.map_mode, 7 | 8) {
            let wx = if self.state.window_ext.0 != 0.0 {
                self.state.window_ext.0
            } else {
                1.0
            };
            let wy = if self.state.window_ext.1 != 0.0 {
                self.state.window_ext.1
            } else {
                1.0
            };
            (
                f64::from(self.pixmap.width()) / wx,
                f64::from(self.pixmap.height()) / wy,
            )
        } else {
            self.fallback_unit
        };
        (
            ((x - self.state.window_org.0) * sx) as f32,
            ((y - self.state.window_org.1) * sy) as f32,
        )
    }

    fn unit(&self) -> (f64, f64) {
        if matches!(self.state.map_mode, 7 | 8) {
            let wx = if self.state.window_ext.0 != 0.0 {
                self.state.window_ext.0
            } else {
                1.0
            };
            let wy = if self.state.window_ext.1 != 0.0 {
                self.state.window_ext.1
            } else {
                1.0
            };
            (
                f64::from(self.pixmap.width()) / wx,
                f64::from(self.pixmap.height()) / wy,
            )
        } else {
            self.fallback_unit
        }
    }

    /// CreateObject assigns the lowest free object-table slot; metafiles rely
    /// on a deleted handle being reused by the next `META_SELECTOBJECT`.
    fn allocate(&mut self, object: Object) -> u16 {
        let mut index = 0u16;
        while self.objects.contains_key(&index) {
            index = index.wrapping_add(1);
        }
        self.objects.insert(index, object);
        index
    }

    fn play(&mut self, kind: u32, params: &[u8]) -> Option<()> {
        match kind {
            META_EOF => return None,
            META_SETMAPMODE => {
                let mode = u16_at(params, 0)?;
                if (1..=8).contains(&mode) {
                    self.state.map_mode = mode;
                }
            }
            META_SETWINDOWORG => {
                // Parameters are Y then X.
                self.state.window_org =
                    (f64::from(i16_at(params, 2)?), f64::from(i16_at(params, 0)?));
            }
            META_SETWINDOWEXT => {
                // Parameters are Y extent then X extent.
                self.state.window_ext =
                    (f64::from(i16_at(params, 2)?), f64::from(i16_at(params, 0)?));
            }
            META_SETTEXTCOLOR => {
                self.state.text_colour = colour(u32_at(params, 0)?);
            }
            META_SETTEXTALIGN => {
                self.state.text_align = u16_at(params, 0)?;
            }
            META_SETBKMODE => {
                // Transparent and opaque only change the text background cell.
            }
            META_SAVEDC => {
                if self.saved.len() < MAX_WMF_SAVED_DC {
                    self.saved.push(self.state.clone());
                }
            }
            META_RESTOREDC => {
                let relative = i16_at(params, 0)?;
                if relative < 0 {
                    let depth = usize::from(relative.unsigned_abs());
                    let index = self.saved.len().checked_sub(depth)?;
                    if index < self.saved.len() {
                        self.state = self.saved.swap_remove(index);
                        self.saved.truncate(index);
                    }
                }
            }
            META_INTERSECTCLIPRECT => {
                let top = f64::from(i16_at(params, 4)?);
                let left = f64::from(i16_at(params, 6)?);
                let right = f64::from(i16_at(params, 2)?);
                let bottom = f64::from(i16_at(params, 0)?);
                let (x0, y0) = self.map(left, top);
                let (x1, y1) = self.map(right, bottom);
                let rect =
                    tiny_skia::Rect::from_ltrb(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1))?;
                match self.state.clip.take() {
                    Some(mut current) => {
                        intersect_clip_rect_mask(Rc::make_mut(&mut current), rect)?;
                        self.state.clip = Some(current);
                    }
                    None => {
                        let key = [
                            rect.left().to_bits(),
                            rect.top().to_bits(),
                            rect.right().to_bits(),
                            rect.bottom().to_bits(),
                        ];
                        let cached = self
                            .clip_rect_cache
                            .iter()
                            .find(|(cached_key, _)| *cached_key == key)
                            .map(|(_, mask)| Rc::clone(mask));
                        if let Some(cached) = cached {
                            self.state.clip = Some(cached);
                        } else {
                            let mut builder = tiny_skia::PathBuilder::new();
                            builder.push_rect(rect);
                            let path = builder.finish()?;
                            let mut mask =
                                tiny_skia::Mask::new(self.pixmap.width(), self.pixmap.height())?;
                            mask.fill_path(
                                &path,
                                tiny_skia::FillRule::Winding,
                                true,
                                tiny_skia::Transform::identity(),
                            );
                            let mask = Rc::new(mask);
                            if self.clip_rect_cache.len() >= 4 {
                                self.clip_rect_cache.remove(0);
                            }
                            self.clip_rect_cache.push((key, Rc::clone(&mask)));
                            self.state.clip = Some(mask);
                        }
                    }
                }
            }
            META_SELECTCLIPREGION => {
                let region = i16_at(params, 0)?;
                if region == 0 {
                    self.state.clip = None;
                }
            }
            META_SELECTOBJECT => {
                let index = u16_at(params, 0)?;
                match self.objects.get(&index) {
                    Some(Object::Pen(pen)) => self.state.pen = *pen,
                    Some(Object::Brush(brush)) => self.state.brush = *brush,
                    Some(Object::Font(font)) => self.state.font = Some(font.clone()),
                    None => {}
                }
            }
            META_DELETEOBJECT => {
                let index = u16_at(params, 0)?;
                self.objects.remove(&index);
            }
            META_CREATEPENINDIRECT => {
                let style = u16_at(params, 0)? & 0xf;
                let width = f64::from(i16_at(params, 2)?.abs());
                let colour = colour(u32_at(params, 6)?);
                // PS_NULL paints nothing.
                let pen = if style == 5 {
                    None
                } else {
                    Some(Pen { colour, width })
                };
                self.allocate(Object::Pen(pen));
            }
            META_CREATEBRUSHINDIRECT => {
                let style = u16_at(params, 0)?;
                let colour = colour(u32_at(params, 2)?);
                // BS_NULL leaves the destination untouched.
                let brush = if style == 1 { None } else { Some(colour) };
                self.allocate(Object::Brush(brush));
            }
            META_CREATEFONTINDIRECT => {
                let height = f64::from(i16_at(params, 0)?.abs());
                let weight = u16_at(params, 8)?;
                let bold = weight >= 600;
                let raw = params.get(18..).unwrap_or(&[]);
                let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
                let probe = encoding_rs::GBK
                    .decode_without_bom_handling_and_without_replacement(&raw[..end])
                    .map(|text| text.into_owned())
                    .unwrap_or_default();
                self.allocate(Object::Font(Font {
                    height,
                    bold,
                    weight,
                    face_probe: probe,
                }));
            }
            META_POLYGON | META_POLYLINE => {
                let count = usize::from(u16_at(params, 0)?);
                if !(2..=65_536).contains(&count) {
                    return None;
                }
                let points: Vec<(f64, f64)> = (0..count)
                    .map(|index| {
                        let at = 2 + index * 4;
                        Some((
                            f64::from(i16_at(params, at)?),
                            f64::from(i16_at(params, at + 2)?),
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?;
                let mut builder = tiny_skia::PathBuilder::new();
                for (index, (x, y)) in points.iter().enumerate() {
                    let (px, py) = self.map(*x, *y);
                    if index == 0 {
                        builder.move_to(px, py);
                    } else {
                        builder.line_to(px, py);
                    }
                }
                if kind == META_POLYGON {
                    builder.close();
                }
                let Some(path) = builder.finish() else {
                    return Some(());
                };
                let clip = self.state.clip.clone();
                if kind == META_POLYGON
                    && let Some(colour) = self.state.brush
                {
                    let mut paint = tiny_skia::Paint::default();
                    paint.set_color(colour);
                    paint.anti_alias = true;
                    let fill_clip =
                        crate::raster::clip_for_path(clip.as_deref(), &path, &paint, 2.0);
                    self.pixmap.fill_path(
                        &path,
                        &paint,
                        tiny_skia::FillRule::Winding,
                        tiny_skia::Transform::identity(),
                        fill_clip,
                    );
                    self.drew = true;
                }
                if let Some(pen) = self.state.pen {
                    self.stroke(&path, pen, clip.as_deref());
                }
            }
            META_EXTTEXTOUT => {
                self.text(params);
            }
            _ => {}
        }
        Some(())
    }

    fn stroke(&mut self, path: &tiny_skia::Path, pen: Pen, clip: Option<&tiny_skia::Mask>) {
        let (_, sy) = self.unit();
        let width = ((pen.width * sy) as f32).max(1.0);
        let mut paint = tiny_skia::Paint::default();
        paint.set_color(pen.colour);
        paint.anti_alias = true;
        let stroke = tiny_skia::Stroke {
            width,
            line_join: tiny_skia::LineJoin::Miter,
            ..tiny_skia::Stroke::default()
        };
        let stroke_clip = crate::raster::clip_for_path(clip, path, &paint, width * 4.0 + 2.0);
        self.pixmap.stroke_path(
            path,
            &paint,
            &stroke,
            tiny_skia::Transform::identity(),
            stroke_clip,
        );
        self.drew = true;
    }

    fn text(&mut self, params: &[u8]) {
        let (Some(y), Some(x)) = (i16_at(params, 0), i16_at(params, 2)) else {
            return;
        };
        let Some(count) = u16_at(params, 4).map(usize::from) else {
            return;
        };
        let options = u16_at(params, 6).unwrap_or(0);
        let mut at = 8usize;
        if options & 0x0006 != 0 {
            at += 8;
        }
        let Some(bytes) = params.get(at..at.saturating_add(count)) else {
            return;
        };
        at += count;
        if !at.is_multiple_of(2) {
            at += 1;
        }
        let (decoded, _, _) = encoding_rs::GBK.decode(bytes);
        let chars: Vec<char> = decoded.chars().collect();
        if chars.is_empty() {
            return;
        }
        let rest = params.get(at..).unwrap_or(&[]);
        let dx: Option<Vec<f64>> = if rest.len() >= chars.len() * 4 {
            (0..chars.len())
                .map(|index| i32_at(rest, index * 4).map(f64::from))
                .collect()
        } else if rest.len() >= chars.len() * 2 {
            (0..chars.len())
                .map(|index| i16_at(rest, index * 2).map(f64::from))
                .collect()
        } else {
            None
        };
        let Some(font) = self.state.font.clone() else {
            return;
        };
        let unit = self.unit();
        let size = ((font.height * unit.1).max(1.0)) as f32;
        let (start_x, mapped_y) = self.map(f64::from(x), f64::from(y));
        let baseline = if self.state.text_align & 0x0018 == 0x0018 {
            mapped_y
        } else {
            mapped_y + size
        };
        let Some(best) = pick_face(&self.faces, &font, &chars) else {
            return;
        };
        let scale = size / self.faces[best].units;
        let face = &self.faces[best].face;
        let advances: Vec<f32> = chars
            .iter()
            .enumerate()
            .map(|(index, ch)| {
                if let Some(dx) = dx.as_ref().and_then(|values| values.get(index).copied()) {
                    return (dx * unit.0) as f32;
                }
                face.glyph_index(*ch)
                    .and_then(|glyph| face.glyph_hor_advance(glyph))
                    .map(|advance| f32::from(advance) * scale)
                    .unwrap_or(size)
            })
            .collect();
        let total: f32 = advances.iter().sum();
        let start_x = start_x
            - match self.state.text_align & 0x0006 {
                0x0006 => total / 2.0,
                0x0002 => total,
                _ => 0.0,
            };
        let clip = self.state.clip.clone();
        if draw_metafile_text(
            &mut self.pixmap,
            &self.faces,
            &font,
            &chars,
            &advances,
            size,
            self.state.text_colour,
            start_x,
            baseline,
            clip.as_deref(),
        ) {
            self.drew = true;
        }
    }
}

struct OutlinePath {
    builder: tiny_skia::PathBuilder,
}

impl OutlinePath {
    fn new() -> Self {
        Self {
            builder: tiny_skia::PathBuilder::new(),
        }
    }

    fn finish(self) -> Option<tiny_skia::Path> {
        self.builder.finish()
    }
}

impl ttf_parser::OutlineBuilder for OutlinePath {
    fn move_to(&mut self, x: f32, y: f32) {
        self.builder.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.builder.line_to(x, y);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.builder.quad_to(x1, y1, x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.builder.cubic_to(x1, y1, x2, y2, x, y);
    }

    fn close(&mut self) {
        self.builder.close();
    }
}

/// Returns the pixel bounds and the offset of the standard WMF header.
fn wmf_bounds(data: &[u8]) -> Option<(usize, f64, f64)> {
    if data.starts_with(b"\xd7\xcd\xc6\x9a") {
        if data.len() < 40 {
            return None;
        }
        let left = i64::from(i16_at(data, 6)?);
        let top = i64::from(i16_at(data, 8)?);
        let right = i64::from(i16_at(data, 10)?);
        let bottom = i64::from(i16_at(data, 12)?);
        // The placeable bounding box is inclusive, matching `oxml_media::probe`.
        let (width, height) = (right - left + 1, bottom - top + 1);
        if width <= 0 || height <= 0 {
            return None;
        }
        return Some((22, width as f64, height as f64));
    }
    let header_words = usize::from(u16_at(data, 2)?);
    if header_words < 3 {
        return None;
    }
    let mut offset = header_words.checked_mul(2)?;
    let mut extent: Option<(f64, f64)> = None;
    while offset + 6 <= data.len() {
        let (size, kind, end) = record_at(data, offset)?;
        if kind == META_EOF {
            break;
        }
        if size < 6 || end > data.len() {
            break;
        }
        if kind == META_SETWINDOWEXT {
            let params = &data[offset + 6..end];
            if let (Some(y), Some(x)) = (i16_at(params, 0), i16_at(params, 2)) {
                let (wx, wy) = (f64::from(x), f64::from(y));
                if wx > 0.0 && wy > 0.0 {
                    extent = Some((wx, wy));
                }
            }
        }
        offset = end;
    }
    let (width, height) = extent?;
    Some((0, width, height))
}

/// Decode one WMF into RGBA pixels. Text uses `fonts`; without fonts the
/// vector geometry alone is still rendered.
pub(crate) fn decode_wmf(data: &[u8], fonts: &[FontData]) -> Option<DecodedImage> {
    let (standard, logical_w, logical_h) = wmf_bounds(data)?;
    let magic = u16_at(data, standard)?;
    if magic != 1 && magic != 2 {
        return None;
    }
    let header_words = usize::from(u16_at(data, standard + 2)?);
    if header_words < 3 {
        return None;
    }
    let records_start = standard.checked_add(header_words.checked_mul(2)?)?;
    if records_start > data.len() {
        return None;
    }
    let factor = (2048.0 / logical_w.max(logical_h)).clamp(1.0, 4.0);
    let out_w = ((logical_w * factor).round() as u32).max(1);
    let out_h = ((logical_h * factor).round() as u32).max(1);
    let bytes = u64::from(out_w)
        .checked_mul(u64::from(out_h))?
        .checked_mul(4)?;
    if bytes == 0 || bytes > MAX_WMF_DECODED_BYTES {
        return None;
    }
    let fallback_unit = (f64::from(out_w) / logical_w, f64::from(out_h) / logical_h);
    let faces = build_face_entries(fonts);
    let pixmap = tiny_skia::Pixmap::new(out_w, out_h)?;
    let mut player = Player {
        state: State::default(),
        saved: Vec::new(),
        objects: HashMap::new(),
        pixmap,
        faces,
        fallback_unit,
        clip_rect_cache: Vec::new(),
        drew: false,
    };
    let mut offset = records_start;
    while offset + 6 <= data.len() {
        let (size, kind, end) = record_at(data, offset)?;
        if kind == META_EOF {
            break;
        }
        if size < 6 || end > data.len() {
            break;
        }
        let params = &data[offset + 6..end];
        let result = player.play(kind, params);
        if result.is_none() {
            break;
        }
        offset = end;
    }
    if !player.drew
        || !player
            .pixmap
            .pixels()
            .iter()
            .any(|pixel| pixel.alpha() != 0)
    {
        return None;
    }
    let pixmap = player.pixmap;
    let pixel_count = pixmap.width() as usize * pixmap.height() as usize;
    let mut rgb = vec![0u8; pixel_count * 3];
    let mut alpha = vec![0u8; pixel_count];
    let mut opaque = true;
    for ((pixel, rgb), alpha) in pixmap
        .pixels()
        .iter()
        .zip(rgb.chunks_exact_mut(3))
        .zip(alpha.iter_mut())
    {
        let colour = pixel.demultiply();
        rgb[0] = colour.red();
        rgb[1] = colour.green();
        rgb[2] = colour.blue();
        let a = colour.alpha();
        *alpha = a;
        if a != 255 {
            opaque = false;
        }
    }
    Some(DecodedImage {
        data: rgb,
        alpha: (!opaque).then_some(alpha),
        width: pixmap.width(),
        height: pixmap.height(),
        color_space: "DeviceRGB",
        is_jpeg: false,
    })
}

/// Font family names requested by a WMF or EMF metafile's own records.
///
/// The families named inside a metafile can differ from the page's native
/// text (a bold Chinese heading slide embedding a metafile whose body text is
/// another family). Callers inject these families so the player can resolve
/// each face instead of reusing whichever faces the page happened to load.
pub fn metafile_font_families(data: &[u8]) -> Vec<String> {
    let mut families = Vec::new();
    if data.len() >= 88 && data.get(40..44) == Some(b" EMF") {
        collect_emf_families(data, &mut families);
    } else if data.starts_with(b"\xd7\xcd\xc6\x9a") || is_standard_wmf_header(data) {
        collect_wmf_families(data, &mut families);
    }
    families
}

fn is_standard_wmf_header(data: &[u8]) -> bool {
    matches!(u16_at(data, 0), Some(1 | 2))
        && u16_at(data, 2).is_some_and(|words| words >= 3)
        && u16_at(data, 4) == Some(0x0300)
}

fn push_metafile_family(families: &mut Vec<String>, name: &str) {
    let name = name.trim_matches('\0').trim();
    if !name.is_empty()
        && !families
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(name))
    {
        families.push(name.to_string());
    }
}

fn collect_emf_families(data: &[u8], families: &mut Vec<String>) {
    const EMR_EOF: u32 = 14;
    const EMR_EXTCREATEFONTINDIRECTW: u32 = 82;
    let Some(mut offset) = u32_at(data, 4).and_then(|value| usize::try_from(value).ok()) else {
        return;
    };
    while offset + 8 <= data.len() {
        let (Some(kind), Some(size)) = (u32_at(data, offset), u32_at(data, offset + 4)) else {
            break;
        };
        let Ok(size) = usize::try_from(size) else {
            break;
        };
        if size < 8 || size % 4 != 0 || offset.checked_add(size).is_none_or(|end| end > data.len())
        {
            break;
        }
        if kind == EMR_EOF {
            break;
        }
        if kind == EMR_EXTCREATEFONTINDIRECTW && size >= 104 {
            let raw = &data[offset + 40..offset + 104];
            let units: Vec<u16> = raw
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .take_while(|unit| *unit != 0)
                .collect();
            if !units.is_empty() {
                push_metafile_family(families, &String::from_utf16_lossy(&units));
            }
        }
        offset += size;
    }
}

fn collect_wmf_families(data: &[u8], families: &mut Vec<String>) {
    let standard = usize::from(data.starts_with(b"\xd7\xcd\xc6\x9a")) * 22;
    let Some(header_words) = u16_at(data, standard + 2) else {
        return;
    };
    if header_words < 3 {
        return;
    }
    let Some(mut offset) = standard.checked_add(usize::from(header_words) * 2) else {
        return;
    };
    while offset + 6 <= data.len() {
        let Some((size, kind, end)) = record_at(data, offset) else {
            break;
        };
        if size < 6 || end > data.len() {
            break;
        }
        if kind == META_EOF {
            break;
        }
        if kind == META_CREATEFONTINDIRECT {
            let params = &data[offset + 6..end];
            if params.len() > 18 {
                let raw = &params[18..];
                let length = raw
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(raw.len())
                    .min(32);
                if let Some(name) = encoding_rs::GBK
                    .decode_without_bom_handling_and_without_replacement(&raw[..length])
                {
                    push_metafile_family(families, &name);
                }
            }
        }
        offset = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn font(data: &[u8], family: &str) -> FontData {
        FontData {
            id: oxml_layout::FontId(0),
            family: family.to_owned(),
            data: Arc::from(data),
            face_index: 0,
            bold: false,
            italic: false,
            variations: Vec::new(),
            synthetic_bold: false,
            synthetic_bold_stroke_em: 1.0 / 24.0,
            synthetic_italic: false,
        }
    }

    fn record(kind: u32, params: &[u8]) -> Vec<u8> {
        let words = 3 + params.len().div_ceil(2);
        let mut out = vec![0u8; words * 2];
        out[..4].copy_from_slice(&(words as u32).to_le_bytes());
        out[4..6].copy_from_slice(&u16::try_from(kind).unwrap().to_le_bytes());
        out[6..6 + params.len()].copy_from_slice(params);
        out
    }

    fn standard_header(header_words: u16) -> Vec<u8> {
        assert!(header_words >= 9);
        let mut wmf = vec![0u8; usize::from(header_words) * 2];
        wmf[0..2].copy_from_slice(&1u16.to_le_bytes());
        wmf[2..4].copy_from_slice(&header_words.to_le_bytes());
        wmf[4..6].copy_from_slice(&0x0300u16.to_le_bytes());
        wmf
    }

    fn placeable_wmf(bounds: (i16, i16, i16, i16), records: &[Vec<u8>]) -> Vec<u8> {
        let mut wmf = Vec::new();
        wmf.extend_from_slice(&[0xd7, 0xcd, 0xc6, 0x9a]);
        wmf.extend_from_slice(&0u16.to_le_bytes());
        let (left, top, right, bottom) = bounds;
        wmf.extend_from_slice(&left.to_le_bytes());
        wmf.extend_from_slice(&top.to_le_bytes());
        wmf.extend_from_slice(&right.to_le_bytes());
        wmf.extend_from_slice(&bottom.to_le_bytes());
        wmf.extend_from_slice(&96u16.to_le_bytes());
        wmf.extend_from_slice(&0u32.to_le_bytes());
        wmf.extend_from_slice(&0u16.to_le_bytes());
        wmf.extend_from_slice(&standard_header(9));
        for r in records {
            wmf.extend_from_slice(r);
        }
        wmf.extend_from_slice(&record(META_EOF, &[]));
        wmf
    }

    fn param2(a: i16, b: i16) -> Vec<u8> {
        [a, b].iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn polygon(points: &[(i16, i16)]) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&(points.len() as u16).to_le_bytes());
        for (x, y) in points {
            p.extend_from_slice(&x.to_le_bytes());
            p.extend_from_slice(&y.to_le_bytes());
        }
        record(META_POLYGON, &p)
    }

    fn pen(style: u16, width: i16, colour: u32) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&style.to_le_bytes());
        p.extend_from_slice(&width.to_le_bytes());
        p.extend_from_slice(&0i16.to_le_bytes());
        p.extend_from_slice(&colour.to_le_bytes());
        record(META_CREATEPENINDIRECT, &p)
    }

    fn brush(style: u16, colour: u32) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&style.to_le_bytes());
        p.extend_from_slice(&colour.to_le_bytes());
        record(META_CREATEBRUSHINDIRECT, &p)
    }

    fn select(index: u16) -> Vec<u8> {
        record(META_SELECTOBJECT, &index.to_le_bytes())
    }

    fn delete(index: u16) -> Vec<u8> {
        record(META_DELETEOBJECT, &index.to_le_bytes())
    }

    fn font_record(height: i16, weight: u16, face: &str) -> Vec<u8> {
        let mut p = vec![0u8; 18];
        p[0..2].copy_from_slice(&height.to_le_bytes());
        p[8..10].copy_from_slice(&weight.to_le_bytes());
        let (bytes, _, _) = encoding_rs::GBK.encode(face);
        p.extend_from_slice(&bytes);
        p.push(0);
        record(META_CREATEFONTINDIRECT, &p)
    }

    fn ext_text(y: i16, x: i16, text: &str) -> Vec<u8> {
        let (bytes, _, _) = encoding_rs::GBK.encode(text);
        let count = bytes.len() as u16;
        let mut p = Vec::new();
        p.extend_from_slice(&y.to_le_bytes());
        p.extend_from_slice(&x.to_le_bytes());
        p.extend_from_slice(&count.to_le_bytes());
        p.extend_from_slice(&0u16.to_le_bytes());
        p.extend_from_slice(&bytes);
        if p.len() % 2 != 0 {
            p.push(0);
        }
        record(META_EXTTEXTOUT, &p)
    }

    fn setup(records: &[Vec<u8>]) -> Vec<u8> {
        let mut all = vec![
            record(META_SETMAPMODE, &8u16.to_le_bytes()),
            record(META_SETWINDOWORG, &param2(0, 0)),
            record(META_SETWINDOWEXT, &param2(200, 400)),
        ];
        all.extend_from_slice(records);
        placeable_wmf((0, 0, 399, 199), &all)
    }

    fn pixel(decoded: &DecodedImage, x: usize, y: usize) -> [u8; 3] {
        let at = (y * decoded.width as usize + x) * 3;
        [decoded.data[at], decoded.data[at + 1], decoded.data[at + 2]]
    }

    #[test]
    fn empty_or_truncated_metafiles_are_refused() {
        assert!(decode_wmf(&[], &[]).is_none());
        assert!(decode_wmf(b"random bytes", &[]).is_none());
        let mut wmf = placeable_wmf((0, 0, 400, 200), &[]);
        wmf.truncate(24);
        assert!(decode_wmf(&wmf, &[]).is_none());
        assert!(decode_wmf(&placeable_wmf((0, 0, 400, 200), &[]), &[]).is_none());
    }

    #[test]
    fn placeable_and_standard_headers_produce_the_same_pixels() {
        let records = [
            brush(0, 0x00b6752e),
            select(0),
            pen(5, 0, 0),
            select(1),
            polygon(&[(0, 0), (0, 100), (200, 100), (200, 0), (0, 0)]),
        ];
        let mut all = vec![
            record(META_SETMAPMODE, &8u16.to_le_bytes()),
            record(META_SETWINDOWEXT, &param2(200, 400)),
        ];
        all.extend_from_slice(&records);
        let placeable =
            decode_wmf(&placeable_wmf((0, 0, 399, 199), &all), &[]).expect("placeable decodes");
        let mut standard = standard_header(9);
        for r in &all {
            standard.extend_from_slice(r);
        }
        standard.extend_from_slice(&record(META_EOF, &[]));
        let standard = decode_wmf(&standard, &[]).expect("standard decodes");
        assert_eq!(placeable.width, standard.width);
        assert_eq!(placeable.height, standard.height);
        assert_eq!(pixel(&placeable, 100, 30), [46, 117, 182]);
        assert_eq!(pixel(&standard, 100, 30), [46, 117, 182]);
    }

    #[test]
    fn object_table_reuses_the_lowest_deleted_slot() {
        // Slide-generation metafiles delete slot 0 and create the next object
        // at slot 0 again, then select it. A monotonic allocator would leave
        // the new object unreachable and drop every later fill.
        let records = [
            record(META_SAVEDC, &[]),
            brush(0, 0x00b6752e),
            select(0),
            pen(5, 0, 0),
            select(1),
            polygon(&[(0, 0), (0, 100), (200, 100), (200, 0), (0, 0)]),
            record(META_RESTOREDC, &(-1i16).to_le_bytes()),
            delete(0),
            brush(0, 0x00ffffff),
            select(0),
            polygon(&[(0, 100), (0, 200), (200, 200), (200, 100), (0, 100)]),
        ];
        let decoded = decode_wmf(&setup(&records), &[]).expect("wmf draws");
        assert_eq!(pixel(&decoded, 100, 30), [46, 117, 182]);
        assert_eq!(pixel(&decoded, 100, 600), [255, 255, 255]);
        assert!(decoded.alpha.is_some());
    }

    #[test]
    fn text_is_drawn_with_caller_fonts_and_bold_is_synthesized() {
        let carlito = include_bytes!("../../oxml-layout/fonts/Carlito-Regular.ttf");
        let fonts = [font(carlito, "Carlito")];
        let text = |weight: u16| {
            setup(&[
                record(META_SETTEXTCOLOR, &0u32.to_le_bytes()),
                font_record(-48, weight, "Carlito"),
                select(0),
                ext_text(120, 10, "AB"),
            ])
        };
        let absent = decode_wmf(&text(400), &[]);
        assert!(absent.is_none(), "text-only metafile needs a font");
        let ink = |decoded: &DecodedImage| {
            decoded
                .alpha
                .as_deref()
                .expect("text-only output keeps alpha")
                .iter()
                .filter(|alpha| **alpha != 0)
                .count()
        };
        let regular = decode_wmf(&text(400), &fonts).expect("regular text draws");
        let regular_ink = ink(&regular);
        let bold = decode_wmf(&text(700), &fonts).expect("bold text draws");
        let bold_ink = ink(&bold);
        assert!(regular_ink > 1000, "{regular_ink}");
        assert!(bold_ink > regular_ink, "{bold_ink} > {regular_ink}");
    }

    fn emf_font_record(face: &str) -> Vec<u8> {
        let mut record = vec![0u8; 104];
        record[0..4].copy_from_slice(&82u32.to_le_bytes());
        record[4..8].copy_from_slice(&104u32.to_le_bytes());
        for (index, unit) in face.encode_utf16().take(31).enumerate() {
            record[40 + index * 2..42 + index * 2].copy_from_slice(&unit.to_le_bytes());
        }
        record
    }

    #[test]
    fn metafile_families_read_wmf_and_emf_records() {
        let wmf = setup(&[
            font_record(-48, 400, "宋体"),
            font_record(-32, 700, "Microsoft YaHei"),
            font_record(-32, 400, "宋体"),
        ]);
        assert_eq!(
            metafile_font_families(&wmf),
            vec!["宋体".to_string(), "Microsoft YaHei".to_string()]
        );

        let mut emf = vec![0u8; 88];
        emf[0..4].copy_from_slice(&1u32.to_le_bytes());
        emf[4..8].copy_from_slice(&88u32.to_le_bytes());
        emf[40..44].copy_from_slice(b" EMF");
        emf.extend_from_slice(&emf_font_record("Calibri"));
        emf.extend_from_slice(&emf_font_record("宋体"));
        emf.extend_from_slice(&[
            14u8, 0, 0, 0, 20, 0, 0, 0, 0, 0, 16, 0, 20, 0, 0, 0, 0, 0, 0, 0,
        ]);
        assert_eq!(
            metafile_font_families(&emf),
            vec!["Calibri".to_string(), "宋体".to_string()]
        );
        assert!(metafile_font_families(b"not a metafile").is_empty());
    }

    #[test]
    fn clip_rect_bounds_later_painting() {
        let clipped = setup(&[
            record(META_SAVEDC, &[]),
            record(
                META_INTERSECTCLIPRECT,
                &param2(100, 100)
                    .into_iter()
                    .chain(param2(0, 0))
                    .collect::<Vec<_>>(),
            ),
            brush(0, 0),
            select(1),
            pen(5, 0, 0),
            select(2),
            polygon(&[(0, 0), (0, 200), (400, 200), (400, 0), (0, 0)]),
        ]);
        let decoded = decode_wmf(&clipped, &[]).expect("clipped polygon draws");
        let at = |x: usize, y: usize| pixel(&decoded, x, y);
        assert_eq!(at(50, 50), [255, 255, 255]);
        assert_ne!(at(5, 5), [0, 0, 0]);
    }

    #[test]
    fn intersect_clip_rect_matches_full_mask_reference() {
        let sizes = [(7usize, 5usize), (64, 48), (120, 90)];
        let rects = [
            (0.0f32, 0.0, 2.0, 2.0),
            (2.3, 1.7, 5.2, 4.1),
            (-3.5, -2.25, 10.75, 8.5),
            (50.5, 40.25, 200.0, 180.0),
            (-50.0, -50.0, -10.25, -10.25),
            (200.25, 150.5, 260.75, 190.0),
        ];
        let mut seed = 0x6d2b_79f5u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 24
        };
        for &(width, height) in &sizes {
            for &(left, top, right, bottom) in &rects {
                let rect = tiny_skia::Rect::from_ltrb(left, top, right, bottom).expect("rect");
                let mut mask = tiny_skia::Mask::new(width as u32, height as u32).expect("mask");
                for byte in mask.data_mut() {
                    *byte = next() as u8;
                }
                let mut expected = mask.clone();
                let mut builder = tiny_skia::PathBuilder::new();
                builder.push_rect(rect);
                let mut incoming =
                    tiny_skia::Mask::new(width as u32, height as u32).expect("incoming");
                incoming.fill_path(
                    &builder.finish().expect("path"),
                    tiny_skia::FillRule::Winding,
                    true,
                    tiny_skia::Transform::identity(),
                );
                for (dst, src) in expected.data_mut().iter_mut().zip(incoming.data()) {
                    *dst = ((u16::from(*dst) * u16::from(*src) + 127) / 255) as u8;
                }
                super::intersect_clip_rect_mask(&mut mask, rect).expect("intersect");
                assert_eq!(
                    mask.data(),
                    expected.data(),
                    "size {width}x{height} rect {left},{top},{right},{bottom}"
                );
            }
        }
    }
}
