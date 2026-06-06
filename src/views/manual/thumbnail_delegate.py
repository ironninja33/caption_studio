from PyQt6.QtWidgets import QStyledItemDelegate, QStyle
from PyQt6.QtCore import Qt, QSize, QModelIndex, QRect
from PyQt6.QtGui import QPainter, QFont, QFontMetrics, QPixmap, QColor

from src.utils.state_chip import SlotColor, StateChip


ThumbnailRole = Qt.ItemDataRole.UserRole + 1
FilenameRole = Qt.ItemDataRole.UserRole + 2
PreviewRole = Qt.ItemDataRole.UserRole + 3
SubdirectoryRole = Qt.ItemDataRole.UserRole + 4
ShowSubdirRole = Qt.ItemDataRole.UserRole + 5
# True when the user has manually reviewed this image AFTER its most
# recent autotag / autocaption event. A fresh auto event "expires" the
# review and the badge disappears until the user looks at it again for
# the dwell threshold.
ReviewedRole = Qt.ItemDataRole.UserRole + 7
# Per-image [MAC] state chip — a `StateChip` instance from
# `src.utils.state_chip`, or None to omit. Painted in a fixed-width
# left column so long filenames elide to the right without pushing the
# chip off-screen. See docs/plans/claude_state_indicators.md.
StateChipRole = Qt.ItemDataRole.UserRole + 8

THUMBNAIL_SIZE = 120
PADDING = 4
TEXT_HEIGHT = 16

# Default — overridable via `ThumbnailDelegate.set_highlight_color()` from the
# controller so it tracks `AppSettings.unmatched_highlight_color`. Retained as
# a settable hook even though the `✱` marker it powered is gone; downstream
# code (subdir red foreground) still uses the same value.
DEFAULT_HIGHLIGHT_COLOR = QColor("#B71C1C")

# Reviewed-state badge: small filled circle with a checkmark, painted
# in the bottom-right of the thumbnail. Green by convention (parallel
# to the existing captioned-subdir color); the exact value isn't a
# setting yet because the badge is small and overlays the thumbnail.
REVIEWED_BADGE_COLOR = QColor("#2E7D32")
REVIEWED_BADGE_RADIUS = 9

# Per-slot colors for the [MAC] chip on a thumbnail. Re-uses the green
# from the reviewed badge / captioned subdir highlight so the palette
# stays consistent across the UI. `PARTIAL` is shown for aggregate
# chips only; single-image chips never render lowercase, but the
# colour table is shared for future-proofing.
CHIP_PRESENT_COLOR = QColor("#2E7D32")
CHIP_PARTIAL_COLOR = QColor("#7CB342")
CHIP_ABSENT_COLOR  = QColor("#7A7A7A")
CHIP_BRACKET_COLOR = QColor("#7A7A7A")


def _slot_color(c: SlotColor) -> QColor:
    if c == SlotColor.PRESENT:
        return CHIP_PRESENT_COLOR
    if c == SlotColor.PARTIAL:
        return CHIP_PARTIAL_COLOR
    return CHIP_ABSENT_COLOR


class ThumbnailDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._highlight_color = QColor(DEFAULT_HIGHLIGHT_COLOR)

    def set_highlight_color(self, color):
        c = color if isinstance(color, QColor) else QColor(color)
        if c.isValid():
            self._highlight_color = c

    def _draw_reviewed_badge(self, painter: QPainter, x: int, y: int):
        """Filled circle with a white ✓ glyph at (x, y, 2R, 2R)."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        diameter = REVIEWED_BADGE_RADIUS * 2
        painter.setBrush(REVIEWED_BADGE_COLOR)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawEllipse(x, y, diameter, diameter)
        # Glyph
        check_font = QFont(painter.font())
        check_font.setBold(True)
        check_font.setPointSize(max(8, REVIEWED_BADGE_RADIUS))
        painter.setFont(check_font)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(
            QRect(x, y, diameter, diameter),
            Qt.AlignmentFlag.AlignCenter, "✓",
        )
        painter.restore()

    def _draw_state_chip(
        self, painter: QPainter, rect: QRect, chip: StateChip,
    ) -> int:
        """Paint the `[MAC]` chip into `rect`, walking each character
        and switching pen colour per slot so dashes look unset and
        letters look set. Returns the width painted so the filename
        can begin immediately to the right."""
        painter.save()
        mono = QFont("monospace")
        mono.setBold(True)
        mono.setPointSize(max(option_point(painter), 8))
        painter.setFont(mono)
        fm = QFontMetrics(mono)
        x = rect.x()
        y = rect.y()
        h = rect.height()
        sequence = (
            ("[", CHIP_BRACKET_COLOR),
            (chip.m, _slot_color(chip.slot_colors[0])),
            (chip.a, _slot_color(chip.slot_colors[1])),
            (chip.c, _slot_color(chip.slot_colors[2])),
            ("]", CHIP_BRACKET_COLOR),
        )
        total = 0
        for char, color in sequence:
            w = fm.horizontalAdvance(char)
            painter.setPen(color)
            painter.drawText(
                QRect(x + total, y, w, h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                char,
            )
            total += w
        painter.restore()
        return total

    def sizeHint(self, option, index: QModelIndex) -> QSize:
        lines = 2  # filename + preview
        show_subdir = index.data(ShowSubdirRole)
        if show_subdir:
            lines += 1
        height = PADDING + THUMBNAIL_SIZE + PADDING + (TEXT_HEIGHT * lines) + PADDING
        width = THUMBNAIL_SIZE + PADDING * 2
        return QSize(width, height)

    def paint(self, painter: QPainter, option, index: QModelIndex):
        painter.save()

        # Draw selection highlight
        style = option.widget.style() if option.widget else None
        if style:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter)

        rect = option.rect
        x = rect.x() + PADDING
        y = rect.y() + PADDING
        item_width = rect.width() - PADDING * 2

        # Thumbnail
        pixmap = index.data(ThumbnailRole)
        if pixmap and not pixmap.isNull():
            px_x = x + (item_width - pixmap.width()) // 2
            painter.drawPixmap(px_x, y, pixmap)
            # Reviewed badge: bottom-right of the actual pixmap (not the
            # cell), so the badge always sits over the image rather than
            # floating in empty space when the image is taller than wide.
            if bool(index.data(ReviewedRole)):
                self._draw_reviewed_badge(
                    painter,
                    px_x + pixmap.width() - REVIEWED_BADGE_RADIUS * 2 - 2,
                    y + pixmap.height() - REVIEWED_BADGE_RADIUS * 2 - 2,
                )
        y += THUMBNAIL_SIZE + PADDING

        # Filename line: chip on the LEFT (fixed column so long filenames
        # elide to the right), filename to the right of the chip.
        filename = index.data(FilenameRole) or ""
        bold_font = QFont(option.font)
        bold_font.setBold(True)
        painter.setFont(bold_font)
        fm = QFontMetrics(bold_font)
        chip = index.data(StateChipRole)
        chip_width = 0
        if isinstance(chip, StateChip):
            chip_rect = QRect(x, y, item_width, TEXT_HEIGHT)
            chip_width = self._draw_state_chip(painter, chip_rect, chip)
            chip_width += PADDING  # gap between chip and filename
        elided = fm.elidedText(
            filename, Qt.TextElideMode.ElideRight,
            max(0, item_width - chip_width),
        )
        painter.setPen(option.palette.text().color())
        painter.drawText(
            QRect(x + chip_width, y, item_width - chip_width, TEXT_HEIGHT),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
        y += TEXT_HEIGHT

        # Subdirectory (italic gray, conditional)
        show_subdir = index.data(ShowSubdirRole)
        if show_subdir:
            subdir = index.data(SubdirectoryRole) or ""
            italic_font = QFont(option.font)
            italic_font.setItalic(True)
            painter.setFont(italic_font)
            painter.setPen(Qt.GlobalColor.gray)
            fm_it = QFontMetrics(italic_font)
            elided_sub = fm_it.elidedText(subdir, Qt.TextElideMode.ElideRight, item_width)
            painter.drawText(QRect(x, y, item_width, TEXT_HEIGHT), Qt.AlignmentFlag.AlignCenter, elided_sub)
            y += TEXT_HEIGHT

        # Preview (gray, smaller)
        preview = index.data(PreviewRole) or ""
        small_font = QFont(option.font)
        small_font.setPointSize(max(small_font.pointSize() - 1, 7))
        painter.setFont(small_font)
        painter.setPen(Qt.GlobalColor.gray)
        fm_sm = QFontMetrics(small_font)
        elided_prev = fm_sm.elidedText(preview, Qt.TextElideMode.ElideRight, item_width)
        painter.drawText(QRect(x, y, item_width, TEXT_HEIGHT), Qt.AlignmentFlag.AlignCenter, elided_prev)

        painter.restore()


def option_point(painter: QPainter) -> int:
    """Helper: current font point size, or a sensible default."""
    ps = painter.font().pointSize()
    return ps if ps > 0 else 9
