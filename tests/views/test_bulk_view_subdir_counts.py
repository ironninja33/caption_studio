"""Per-subdir image counts in the bulk captioner subfolder list. Mirrors
the manual captioner's `"name  (N)"` display so users can size each
subdir at a glance before kicking off a bulk job.

Also locks in the canonical-name-via-data-role invariant: with counts
applied, `get_selected_subdirectories`, captioned highlighting, and
controller-side lookups must still match on the bare name, not the
parenthesized display text."""
import pytest
from PyQt6.QtCore import Qt, QSettings

from src.views.bulk.bulk_view import (
    BulkCaptionerView, ROLE_SUBDIR_NAME,
)


@pytest.fixture(autouse=True)
def _clean_bulk_qsettings():
    """The bulk view persists checkbox state via
    QSettings("ImagePreprocessing", "BulkCaptioner"). That backing store
    survives across tests in this process, so a previous test that flips
    `only_uncaptioned` to True will pollute the next test's view. Clear
    those keys before and after each test."""
    keys = ("only_uncaptioned", "delete_on_completion", "prompt_state")
    s = QSettings("ImagePreprocessing", "BulkCaptioner")
    for k in keys:
        s.remove(k)
    yield
    for k in keys:
        s.remove(k)


def test_set_subdirectories_stores_canonical_name(qapp):
    view = BulkCaptionerView()
    view.set_subdirectories(["alpha", "beta"])
    assert view.dir_list.count() == 2
    assert view.dir_list.item(0).data(ROLE_SUBDIR_NAME) == "alpha"
    assert view.dir_list.item(1).data(ROLE_SUBDIR_NAME) == "beta"


def test_set_subdir_counts_renders_name_and_count(qapp):
    view = BulkCaptionerView()
    view.set_subdirectories(["alpha", "beta", "gamma"])
    view.set_subdir_counts({"alpha": 12, "beta": 0, "gamma": 7})
    rows = [view.dir_list.item(i).text() for i in range(view.dir_list.count())]
    assert rows == ["alpha  (12)", "beta  (0)", "gamma  (7)"]


def test_set_subdir_counts_missing_subdir_shows_zero(qapp):
    view = BulkCaptionerView()
    view.set_subdirectories(["alpha", "beta"])
    view.set_subdir_counts({"alpha": 5})  # beta omitted
    # No chip pushed → bare "name  (N)" form.
    assert view.dir_list.item(0).text() == "alpha  (5)"
    assert view.dir_list.item(1).text() == "beta  (0)"


def test_selection_returns_canonical_name_after_counts_applied(qapp):
    view = BulkCaptionerView()
    view.set_subdirectories(["alpha", "beta", "gamma"])
    view.set_subdir_counts({"alpha": 3, "beta": 0, "gamma": 9})
    view.dir_list.item(0).setSelected(True)
    view.dir_list.item(2).setSelected(True)
    assert view.get_selected_subdirectories() == ["alpha", "gamma"]


def test_captioned_highlight_matches_canonical_after_counts(qapp):
    """The captioned-highlight pass must match on canonical names, so a
    row whose display text is `"alpha  (5)"` is still colored when
    `set_captioned_subdirs({"alpha"})` is called."""
    view = BulkCaptionerView()
    view.set_subdirectories(["alpha", "beta"])
    view.set_subdir_counts({"alpha": 5, "beta": 2})
    view.set_captioned_subdirs({"alpha"})

    fg_alpha = view.dir_list.item(0).foreground()
    fg_beta = view.dir_list.item(1).foreground()
    # alpha must have an explicit (non-default) foreground brush;
    # beta is cleared back to the default.
    assert fg_alpha.color().name().lower() == "#2e7d32"
    # beta's foreground role was cleared; querying it returns a default
    # invalid-style brush (its `color().isValid()` is True but the
    # ItemDataRole.ForegroundRole on the item is None).
    assert view.dir_list.item(1).data(Qt.ItemDataRole.ForegroundRole) is None


def test_tooltip_mirrors_display_text(qapp):
    """Elided rows should expose the full `"name  (N)"` via tooltip so
    users can read long subdir names on hover."""
    view = BulkCaptionerView()
    view.set_subdirectories(["a-very-long-subdirectory-name"])
    view.set_subdir_counts({"a-very-long-subdirectory-name": 42})
    item = view.dir_list.item(0)
    assert item.toolTip() == "a-very-long-subdirectory-name  (42)"


def test_controller_refresh_subdir_counts_scans_filesystem(qapp, tmp_path,
                                                            monkeypatch):
    """End-to-end-ish: load a root with two subdirs containing real
    image files, run the controller's `_refresh_subdir_counts`, and
    confirm the view shows the right counts. Non-image files are
    ignored."""
    from PIL import Image
    from types import SimpleNamespace
    from src.controllers.bulk_controller import BulkCaptionerController
    from src.models.directory_model import DirectoryModel
    from src.models.settings import AppSettings
    from src.db import engine as db_engine

    # Isolate DB to this tmp_path so DB rows seeded by a previous test
    # don't show up in the chip aggregation (image_hash is content-based;
    # two `Image.new("RGB", (4,4))` from different tests collide).
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", tmp_path / "config")
    db_engine.reset_for_tests()

    root = tmp_path / "root"
    (root / "alpha").mkdir(parents=True)
    (root / "beta").mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (4, 4)).save(root / "alpha" / f"a{i}.png")
    for i in range(7):
        Image.new("RGB", (4, 4)).save(root / "beta" / f"b{i}.jpg")
    # Junk files (txt, hidden) must not be counted.
    (root / "alpha" / "notes.txt").write_text("hi")
    (root / "beta" / ".DS_Store").write_text("x")

    dm = DirectoryModel()
    dm.load_root(str(root))
    view = BulkCaptionerView()
    view.set_subdirectories(dm.subdirectories)

    # Call the helper bound to a SimpleNamespace stub so we don't need
    # to fully instantiate the controller (which would require Gemini
    # settings).
    import types
    stub = SimpleNamespace(directory=dm, view=view)
    stub._uncaptioned_paths_in_subdir = types.MethodType(
        BulkCaptionerController._uncaptioned_paths_in_subdir, stub,
    )
    BulkCaptionerController._refresh_subdir_counts(stub)

    rows = [view.dir_list.item(i).text() for i in range(view.dir_list.count())]
    # No DB rows for these freshly-created files, so the chip is
    # `[–––]` (all-dashes) for every subdir.
    assert rows == [
        "alpha  (3)  [–––]",
        "beta  (7)  [–––]",
    ]


def test_only_uncaptioned_checkbox_emits_signal_on_toggle(qapp):
    view = BulkCaptionerView()
    received: list[bool] = []
    view.uncaptioned_filter_toggled.connect(lambda c: received.append(c))
    view.only_uncaptioned_chk.setChecked(True)
    view.only_uncaptioned_chk.setChecked(False)
    assert received == [True, False]
    assert view.is_only_uncaptioned() is False


def test_controller_refresh_subdir_counts_uncaptioned_only(qapp, tmp_path,
                                                           monkeypatch):
    """When the checkbox is on, counts come from the DB-backed
    `_uncaptioned_paths_in_subdir` helper. Alpha has 3 images on disk;
    we seed the DB so 2 are captioned and 1 isn't, expecting count=1."""
    from PIL import Image
    from types import SimpleNamespace
    from src.controllers.bulk_controller import BulkCaptionerController
    from src.models.directory_model import DirectoryModel
    from src.models.settings import AppSettings
    from src.db import engine as db_engine
    from src.db.engine import get_session_factory
    from src.repositories import image_record_repo, image_state_repo
    from src.utils.image_hash import image_hash

    monkeypatch.setattr(AppSettings, "CONFIG_DIR", tmp_path / "config")
    db_engine.reset_for_tests()

    root = tmp_path / "root"
    (root / "alpha").mkdir(parents=True)
    paths = []
    for i in range(3):
        p = root / "alpha" / f"a{i}.png"
        Image.new("RGB", (4 + i, 4 + i), (i * 50, 0, 0)).save(p)
        paths.append(p)

    # Seed DB: index 0 and 1 are captioned, index 2 is not.
    s = get_session_factory()()
    for i, p in enumerate(paths):
        h = image_hash(p)
        rec = image_record_repo.upsert(s, image_hash=h, path=str(p))
        if i < 2:
            image_state_repo.mark_captioned(s, rec.id, origin="auto")
    s.commit()
    s.close()

    dm = DirectoryModel()
    dm.load_root(str(root))
    view = BulkCaptionerView()
    view.set_subdirectories(dm.subdirectories)
    view.only_uncaptioned_chk.setChecked(True)

    import types
    stub = SimpleNamespace(directory=dm, view=view)
    stub._uncaptioned_paths_in_subdir = types.MethodType(
        BulkCaptionerController._uncaptioned_paths_in_subdir, stub,
    )
    BulkCaptionerController._refresh_subdir_counts(stub)

    # 2 of 3 captioned ⇒ visible (uncaptioned) = 1, total = 3,
    # chip's C slot is lowercase (some) and the M/A slots are dash.
    assert view.dir_list.item(0).text() == "alpha  (1 / 3)  [––c]"

    # Toggle off — counts should revert to totals and the count format
    # to plain `(N)`. Chip stays.
    view.only_uncaptioned_chk.setChecked(False)
    BulkCaptionerController._refresh_subdir_counts(stub)
    assert view.dir_list.item(0).text() == "alpha  (3)  [––c]"


def test_view_renders_visible_total_form_when_visible_counts_supplied(qapp):
    """Phase-5 regression: pushing `visible_counts` to the bulk view's
    `set_subdir_counts` must render `(visible / total)`; omitting the
    kwarg reverts to plain `(total)`."""
    view = BulkCaptionerView()
    view.set_subdirectories(["alpha"])
    view.set_subdir_counts({"alpha": 5})
    assert view.dir_list.item(0).text() == "alpha  (5)"
    # Switch to visible / total — simulates the bulk controller pushing
    # an uncaptioned subset while "Only caption uncaptioned" is on.
    view.set_subdir_counts({"alpha": 5}, visible_counts={"alpha": 2})
    assert view.dir_list.item(0).text() == "alpha  (2 / 5)"
    # Revert.
    view.set_subdir_counts({"alpha": 5})
    assert view.dir_list.item(0).text() == "alpha  (5)"


def test_counts_persist_when_subdirectories_reset(qapp):
    """If the user reloads the same directory, set_subdirectories runs
    again; previously-pushed counts should still appear (the view caches
    them so the no-count → counted transition is a single push)."""
    view = BulkCaptionerView()
    view.set_subdirectories(["alpha", "beta"])
    view.set_subdir_counts({"alpha": 3, "beta": 7})
    view.set_subdirectories(["alpha", "beta"])
    assert view.dir_list.item(0).text() == "alpha  (3)"
    assert view.dir_list.item(1).text() == "beta  (7)"
