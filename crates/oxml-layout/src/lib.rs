//! Format-neutral layout output and font primitives.

#[cfg(feature = "bundled-fonts")]
pub mod bundled_fonts;
#[cfg(not(feature = "bundled-fonts"))]
pub mod bundled_fonts {
    //! 裁剪构建占位：不内嵌回退字体，字体完全由调用方/系统提供。

    pub fn bundled_font_data() -> Vec<(&'static str, &'static [u8])> {
        Vec::new()
    }

    pub(crate) fn register_bundled_faces(_db: &mut fontdb::Database) {}

    pub(crate) fn registered_bundled_ordinal(
        _source: &std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>,
    ) -> Option<usize> {
        None
    }

    pub(crate) fn bundled_font_source(_ordinal: usize) -> Option<std::sync::Arc<[u8]>> {
        None
    }
}
pub mod error;
pub mod font;
pub mod line;
pub mod output;
pub mod paint;
pub mod path;
pub mod transform;

pub use error::{LayoutError, Result};
pub use font::{
    FontContribution, FontContributionScope, FontFile, FontManager, FontMetrics, FontTraceEvent,
    GlyphCluster, MultilingualTextSegment, ShapedText, TextDirection, TextScript,
};
pub use line::{
    Align, ForcedBreakKind, InlineItem, LayoutLine, LineBreakParams, LineItem, LineSpacing,
    NoteRef, NoteStream, TabAlign, TabLeader, TabStop, TextSegment, Underline, break_into_lines,
    break_multilingual_into_lines,
};
pub use output::{
    Color, Diagnostic, DocumentMetadata, DocumentStructure, Effect, FieldKind, FieldSource,
    FontData, FontId, GlyphRun, GroupElement, LayoutResult, MediaId, MultilingualGlyphRun,
    OutlineEntry, PageFrame, PathElement, Point, PositionedElement, Rect, SourceNodeId, SourceSpan,
    StructureId, StructureNode, StructureRole, TabAlignedField, walk,
};
pub use paint::{GradientStop, LineCap, LineJoin, Paint, Stroke};
pub use path::{FillRule, Path, PathCommand};
pub use transform::Transform;
