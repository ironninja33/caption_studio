"""Whitelist autotag rows render with a `(whitelist)` suffix that makes
them visually distinct from manual rows. When the row's `raw_tag`
differs from the canonical name (model-output harmonized to a whitelist
entry), the suffix expands to `(whitelist, mapped from <raw>)`."""
from src.views.manual.caption_pane import CaptionPane


def test_whitelist_row_verbatim_shows_plain_suffix(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["asian"],
        tag_states={"asian": "whitelist"},
        tag_raws={"asian": "asian"},
    )
    assert pane.tag_list.item(0).text() == "asian  (whitelist)"


def test_whitelist_row_mapped_shows_raw_in_suffix(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["long hair"],
        tag_states={"long hair": "whitelist"},
        tag_raws={"long hair": "long_hair"},
    )
    assert pane.tag_list.item(0).text() == \
        "long hair  (whitelist, mapped from long_hair)"


def test_whitelist_row_missing_raw_falls_back_to_verbatim(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["long hair"],
        tag_states={"long hair": "whitelist"},
        # tag_raws intentionally omitted.
    )
    assert pane.tag_list.item(0).text() == "long hair  (whitelist)"


def test_manual_row_has_no_whitelist_suffix(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["redhead"],
        tag_states={"redhead": "manual"},
    )
    assert pane.tag_list.item(0).text() == "redhead"


def test_mixed_states_each_get_correct_annotation(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["redhead", "asian", "long hair", "freckles"],
        tag_states={
            "redhead": "manual",
            "asian": "whitelist",
            "long hair": "whitelist",
            "freckles": "individually_accepted",
        },
        tag_raws={
            "asian": "asian",
            "long hair": "long_hair",
            "freckles": "freckles",
        },
    )
    rows = [pane.tag_list.item(i).text() for i in range(pane.tag_list.count())]
    assert rows == [
        "redhead",
        "asian  (whitelist)",
        "long hair  (whitelist, mapped from long_hair)",
        "freckles  (accepted)",
    ]


def test_whitelist_suffix_is_case_insensitive(qapp):
    """Mappings that only differ in case are considered verbatim — the
    UI shouldn't shout `mapped from X` for a casing diff."""
    pane = CaptionPane()
    pane.set_tags(
        ["Asian"],
        tag_states={"asian": "whitelist"},
        tag_raws={"asian": "ASIAN"},
    )
    assert pane.tag_list.item(0).text() == "Asian  (whitelist)"
