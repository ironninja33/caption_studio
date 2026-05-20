"""CaptionItem observability tests.

Phase 0 turned `CaptionItem` into a `QObject` with a `changed` signal that
fires after every disk write. These tests cover that the signal fires for
every mutation path, does NOT fire during construction (which only reads),
and that the on-disk `.txt` format is unchanged.
"""
from pathlib import Path

from PyQt6.QtCore import QObject

from src.models.caption_item import CaptionItem


def _make_item(tmp_path: Path, text: str = "tag1, tag2, A caption.") -> CaptionItem:
    img = tmp_path / "img.png"
    img.write_bytes(b"")
    cap = tmp_path / "img.txt"
    cap.write_text(text, encoding="utf-8")
    return CaptionItem(img, "subdir")


class SignalSpy:
    def __init__(self, signal):
        self.count = 0
        signal.connect(self._on)

    def _on(self):
        self.count += 1


def test_is_qobject(qapp, tmp_path):
    item = _make_item(tmp_path)
    assert isinstance(item, QObject)


def test_construction_does_not_emit(qapp, tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"")
    cap = tmp_path / "img.txt"
    cap.write_text("a, b, c", encoding="utf-8")

    item = CaptionItem(img, "sub")
    spy = SignalSpy(item.changed)
    # No mutation has happened yet beyond construction. The spy is connected
    # *after* __init__, but we want to be sure nothing fires synchronously.
    qapp.processEvents()
    assert spy.count == 0


def test_add_tag_emits(qapp, tmp_path):
    item = _make_item(tmp_path)
    spy = SignalSpy(item.changed)
    added = item.add_tag("new_tag")
    assert added is True
    assert spy.count == 1


def test_add_existing_tag_does_not_emit(qapp, tmp_path):
    item = _make_item(tmp_path)
    spy = SignalSpy(item.changed)
    added = item.add_tag("tag1")  # already present
    assert added is False
    assert spy.count == 0


def test_remove_tag_emits(qapp, tmp_path):
    item = _make_item(tmp_path)
    spy = SignalSpy(item.changed)
    item.remove_tag(0)
    assert spy.count == 1


def test_rename_tag_emits(qapp, tmp_path):
    item = _make_item(tmp_path)
    spy = SignalSpy(item.changed)
    old = item.rename_tag(0, "renamed")
    assert old == "tag1"
    assert spy.count == 1


def test_reorder_tag_emits(qapp, tmp_path):
    item = _make_item(tmp_path, "a, b, c, A caption.")
    spy = SignalSpy(item.changed)
    item.reorder_tag(0, 2)
    assert spy.count == 1


def test_tags_setter_emits(qapp, tmp_path):
    item = _make_item(tmp_path)
    spy = SignalSpy(item.changed)
    item.tags = ["x", "y"]
    assert spy.count == 1


def test_caption_setter_emits(qapp, tmp_path):
    item = _make_item(tmp_path)
    spy = SignalSpy(item.changed)
    item.caption = "Different caption."
    assert spy.count == 1


def test_replace_caption_emits(qapp, tmp_path):
    item = _make_item(tmp_path)
    spy = SignalSpy(item.changed)
    item.replace_caption("Brand new caption.")
    assert spy.count == 1


def test_disk_format_preserved(qapp, tmp_path):
    """The on-disk format is unchanged by the refactor."""
    item = _make_item(tmp_path, "tag1, tag2, A caption.")
    item.add_tag("tag3")
    written = (tmp_path / "img.txt").read_text(encoding="utf-8")
    assert written == "tag1, tag2, tag3, A caption."


def test_constructed_on_worker_thread_has_app_affinity(qapp, tmp_path):
    """CaptionItems may be constructed on a DirectoryLoadWorker thread; the
    constructor should move them to the application thread so signal queueing
    isn't pointed at a thread that may have exited.
    """
    from PyQt6.QtCore import QThread, QCoreApplication

    img = tmp_path / "img.png"
    img.write_bytes(b"")
    cap = tmp_path / "img.txt"
    cap.write_text("a, b", encoding="utf-8")

    captured = {}

    class WorkerThread(QThread):
        def run(self):
            item = CaptionItem(img, "s")
            captured["item"] = item
            captured["thread"] = item.thread()

    t = WorkerThread()
    t.start()
    t.wait()

    assert captured["thread"] is QCoreApplication.instance().thread()
