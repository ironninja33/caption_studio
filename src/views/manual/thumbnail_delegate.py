from PyQt6.QtWidgets import QStyledItemDelegate, QStyle
from PyQt6.QtCore import Qt, QSize, QModelIndex, QRect
from PyQt6.QtGui import QPainter, QFont, QFontMetrics, QPixmap

ThumbnailRole = Qt.ItemDataRole.UserRole + 1
FilenameRole = Qt.ItemDataRole.UserRole + 2
PreviewRole = Qt.ItemDataRole.UserRole + 3
SubdirectoryRole = Qt.ItemDataRole.UserRole + 4
ShowSubdirRole = Qt.ItemDataRole.UserRole + 5

THUMBNAIL_SIZE = 120
PADDING = 4
TEXT_HEIGHT = 16


class ThumbnailDelegate(QStyledItemDelegate):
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
        y += THUMBNAIL_SIZE + PADDING

        # Filename (bold, elided)
        filename = index.data(FilenameRole) or ""
        bold_font = QFont(option.font)
        bold_font.setBold(True)
        painter.setFont(bold_font)
        fm = QFontMetrics(bold_font)
        elided = fm.elidedText(filename, Qt.TextElideMode.ElideRight, item_width)
        painter.drawText(QRect(x, y, item_width, TEXT_HEIGHT), Qt.AlignmentFlag.AlignCenter, elided)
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
