"""Confidence tooltip on whitelist + unmatched tag rows."""
from src.views.manual.caption_pane import CaptionPane, ROLE_STATE


def test_whitelist_row_has_conf_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["cat", "long hair"],
        tag_states={"cat": "whitelist", "long hair": "whitelist"},
        tag_confidences={"cat": 0.91, "long hair": 0.42},
    )
    # Rows are sorted alphabetically in the writeable layer.
    by_text = {pane.tag_list.item(i).data("manual-text" if False else
                                          pane.tag_list.item(i).data(ROLE_STATE)
                                          and 2):
               pane.tag_list.item(i).toolTip()
               for i in range(pane.tag_list.count())}
    # Tooltip is set; format is "whitelist  conf X.XX".
    tips = [pane.tag_list.item(i).toolTip()
            for i in range(pane.tag_list.count())]
    assert any("conf 0.91" in t for t in tips)
    assert any("conf 0.42" in t for t in tips)


def test_manual_row_no_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["my_user_tag"],
        tag_states={"my_user_tag": "manual"},
        tag_confidences={"my_user_tag": None},
    )
    assert pane.tag_list.item(0).toolTip() == ""


def test_unmatched_row_has_unmatched_conf_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["foo"],
        unmatched=[("score_9", 0.71)],
        tag_states={"foo": "manual"},
        tag_confidences={"foo": None},
    )
    # foo manual row has no tooltip.
    assert pane.tag_list.item(0).toolTip() == ""
    # Row 1 is the unmatched.
    assert pane.tag_list.item(1).data(ROLE_STATE) == "unmatched"
    assert pane.tag_list.item(1).toolTip() == "unmatched  conf 0.71"


def test_no_tooltip_when_no_state_info(qapp):
    pane = CaptionPane()
    pane.set_tags(["a", "b"])
    # Default state = 'manual' (no annotation, no tooltip).
    assert pane.tag_list.item(0).toolTip() == ""
    assert pane.tag_list.item(1).toolTip() == ""
