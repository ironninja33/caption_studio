"""UnmatchedDashboardDialog rendering tests (§7.12 cleanup)."""
from PyQt6.QtWidgets import QPushButton

from src.repositories.image_tag_repo import UnmatchedAggregateRow
from src.views.dialogs.unmatched_dashboard import (
    UnmatchedDashboardDialog, COL_RAW, COL_COUNT, COL_AVG_CONF,
    COL_SUGGESTION, COL_ACTION,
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
    # Row 0 — long_hair with a suggestion
    assert dlg.table.item(0, COL_RAW).text() == "long_hair"
    assert int(dlg.table.item(0, COL_COUNT).data(0)) == 10
    # Max conf column now displays the max (0.95) not avg.
    assert dlg.table.item(0, COL_AVG_CONF).text() == "0.95"
    assert "long hair" in dlg.table.item(0, COL_SUGGESTION).text()
    # Action button label is "Map to '<suggested>'" when suggestion present.
    action0 = dlg.table.cellWidget(0, COL_ACTION)
    assert isinstance(action0, QPushButton)
    assert "Map to" in action0.text()

    # Row 1 — score_9_up no suggestion → primary action becomes "Add to whitelist".
    assert dlg.table.item(1, COL_RAW).text() == "score_9_up"
    assert dlg.table.item(1, COL_SUGGESTION).text() == ""
    action1 = dlg.table.cellWidget(1, COL_ACTION)
    assert action1.text() == "Add to whitelist"

    assert "2 unmatched" in dlg.status_label.text()


def test_primary_action_emits_correct_signal(qapp):
    dlg = UnmatchedDashboardDialog()
    rows = [
        UnmatchedAggregateRow(
            raw_tag="my_tag", count=1, sum_confidence=0.7,
            max_confidence=0.7, source_model_id=None,
        ),
        UnmatchedAggregateRow(
            raw_tag="no_sugg", count=1, sum_confidence=0.5,
            max_confidence=0.5, source_model_id=None,
        ),
    ]
    dlg.set_rows(
        rows,
        {"my_tag": ("my tag", 1.0), "no_sugg": None},
        ["my tag"],
    )

    captured: dict = {
        "map_sugg": None, "add_wl": None,
        "blacklist": None, "delete": None,
    }
    dlg.map_to_suggestion_requested.connect(
        lambda r, n: captured.update({"map_sugg": (r, n)})
    )
    dlg.add_to_whitelist_requested.connect(
        lambda r: captured.update({"add_wl": r})
    )
    dlg.blacklist_requested.connect(
        lambda r: captured.update({"blacklist": r})
    )
    dlg.delete_all_requested.connect(
        lambda r: captured.update({"delete": r})
    )

    # Row 0 (has suggestion) → button = Map to '<>' → emits map_to_suggestion_requested.
    dlg.table.cellWidget(0, COL_ACTION).click()
    assert captured["map_sugg"] == ("my_tag", "my tag")

    # Row 1 (no suggestion) → button = Add to whitelist.
    dlg.table.cellWidget(1, COL_ACTION).click()
    assert captured["add_wl"] == "no_sugg"
