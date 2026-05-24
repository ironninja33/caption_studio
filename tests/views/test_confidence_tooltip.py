"""Confidence tooltip on matched + unmatched tag rows."""
from src.views.manual.caption_pane import CaptionPane, ROLE_IS_UNMATCHED


def test_matched_tag_row_has_conf_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["cat", "long hair"],
        unmatched=None,
        tag_confidences={"cat": 0.91, "long hair": 0.42},
    )
    assert pane.tag_list.item(0).toolTip() == "conf 0.91"
    assert pane.tag_list.item(1).toolTip() == "conf 0.42"


def test_user_origin_tag_no_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["my_user_tag"],
        unmatched=None,
        tag_confidences={"my_user_tag": None},
    )
    assert pane.tag_list.item(0).toolTip() == ""


def test_unmatched_row_has_unmatched_conf_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["foo"],
        unmatched=[("score_9", 0.71)],
        tag_confidences={"foo": None},
    )
    # Row 0 is the matched 'foo' (no tooltip; None conf).
    assert pane.tag_list.item(0).toolTip() == ""
    # Row 1 is the unmatched.
    assert pane.tag_list.item(1).data(ROLE_IS_UNMATCHED)
    assert pane.tag_list.item(1).toolTip() == "unmatched conf 0.71"


def test_no_tooltip_when_confidence_dict_missing(qapp):
    pane = CaptionPane()
    pane.set_tags(["a", "b"], unmatched=None)
    assert pane.tag_list.item(0).toolTip() == ""
    assert pane.tag_list.item(1).toolTip() == ""
