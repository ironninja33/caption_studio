"""UnmatchedDashboardDialog rendering tests."""
from src.repositories.image_tag_repo import UnmatchedAggregateRow
from src.views.dialogs.unmatched_dashboard import (
    UnmatchedDashboardDialog, COL_RAW, COL_COUNT, COL_AVG_CONF, COL_SUGGESTION,
)


def test_empty_set_rows_shows_zero(qapp):
    dlg = UnmatchedDashboardDialog()
    dlg.set_rows([], {}, [])
    assert dlg.table.rowCount() == 0
    assert "0 unmatched" in dlg.status_label.text()


def test_set_rows_populates_columns(qapp):
    dlg = UnmatchedDashboardDialog()
    rows = [
        UnmatchedAggregateRow(
            raw_tag="long_hair", count=10, sum_confidence=8.0,
            max_confidence=0.95, source_model_id=None,
        ),
        UnmatchedAggregateRow(
            raw_tag="score_9_up", count=30, sum_confidence=29.4,
            max_confidence=0.99, source_model_id=None,
        ),
    ]
    suggestions = {
        "long_hair": ("long hair", 1.0),
        "score_9_up": None,
    }
    dlg.set_rows(rows, suggestions, ["long hair", "blue eyes"])

    assert dlg.table.rowCount() == 2
    # Row 0
    assert dlg.table.item(0, COL_RAW).text() == "long_hair"
    assert int(dlg.table.item(0, COL_COUNT).data(0)) == 10
    assert dlg.table.item(0, COL_AVG_CONF).text() == "0.80"
    assert "long hair" in dlg.table.item(0, COL_SUGGESTION).text()
    # Row 1
    assert dlg.table.item(1, COL_RAW).text() == "score_9_up"
    assert dlg.table.item(1, COL_SUGGESTION).text() == ""

    assert "2 unmatched" in dlg.status_label.text()


def test_action_buttons_emit_signals(qapp):
    dlg = UnmatchedDashboardDialog()
    rows = [
        UnmatchedAggregateRow(
            raw_tag="my_tag", count=1, sum_confidence=0.7,
            max_confidence=0.7, source_model_id=None,
        ),
    ]
    dlg.set_rows(rows, {"my_tag": ("my tag", 1.0)}, ["my tag"])

    captured: dict = {"promote": None, "map_sugg": None, "ignore": None, "delete": None}
    dlg.promote_requested.connect(lambda r: captured.update({"promote": r}))
    dlg.map_suggested_requested.connect(
        lambda r, n: captured.update({"map_sugg": (r, n)})
    )
    dlg.ignore_requested.connect(lambda r: captured.update({"ignore": r}))
    dlg.delete_all_requested.connect(lambda r: captured.update({"delete": r}))

    cell = dlg.table.cellWidget(0, 4)
    buttons = cell.findChildren(__import__("PyQt6.QtWidgets", fromlist=["QPushButton"]).QPushButton)
    # Buttons: Accept, Map → my tag, Map…, Ignore, Delete (5)
    assert len(buttons) == 5
    labels = [b.text() for b in buttons]
    assert "Accept" in labels
    assert any("Map → my tag" in l for l in labels)
    assert "Map…" in labels
    assert "Ignore" in labels
    assert "Delete" in labels

    # Click each (except Map…, which pops up an input dialog).
    for b in buttons:
        if b.text() == "Accept":
            b.click()
        elif b.text().startswith("Map → "):
            b.click()
        elif b.text() == "Ignore":
            b.click()
        elif b.text() == "Delete":
            b.click()

    assert captured["promote"] == "my_tag"
    assert captured["map_sugg"] == ("my_tag", "my tag")
    assert captured["ignore"] == "my_tag"
    assert captured["delete"] == "my_tag"
