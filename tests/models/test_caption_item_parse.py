"""parse_caption_text + CaptionItem._parse_text: caption-vs-tag boundary.

Regression for the long-standing `_TAG_PREFIX`-regex bug that
misclassified the LAST tag of an all-tags `.txt` (no trailing comma) as
the caption, because the regex required a `,\\s+` after the captured run.
"""
from src.models.caption_item import parse_caption_text


def test_all_tags_no_caption():
    """Real-world dataset case the user hit: lowercase comma list, no
    sentence-style trailing token. Every token must be a tag."""
    tags, cap = parse_caption_text("cum, on back, ejaculation, from above, navel")
    assert tags == ["cum", "on back", "ejaculation", "from above", "navel"]
    assert cap == ""


def test_tags_then_caption():
    tags, cap = parse_caption_text("tag1, tag2, A caption.")
    assert tags == ["tag1", "tag2"]
    assert cap == "A caption."


def test_caption_with_internal_commas():
    tags, cap = parse_caption_text("tag1, A caption, with commas inside.")
    assert tags == ["tag1"]
    assert cap == "A caption, with commas inside."


def test_pure_caption():
    tags, cap = parse_caption_text("A pure caption.")
    assert tags == []
    assert cap == "A pure caption."


def test_single_tag():
    tags, cap = parse_caption_text("only_one_tag")
    assert tags == ["only_one_tag"]
    assert cap == ""


def test_single_char_tag_then_caption():
    """`u, A caption.` — single-char tag then caption."""
    tags, cap = parse_caption_text("u, A caption.")
    assert tags == ["u"]
    assert cap == "A caption."


def test_empty():
    assert parse_caption_text("") == ([], "")
    assert parse_caption_text("   ") == ([], "")


def test_token_ending_in_sentence_punct_is_caption():
    """A lowercase-starting token that ends in `.` is still a caption —
    e.g. someone might write `cat, dog, smiling.` as caption-only-with-
    a-lowercase-start. We treat the trailing-period token as caption."""
    tags, cap = parse_caption_text("cat, dog, smiling.")
    assert tags == ["cat", "dog"]
    assert cap == "smiling."


def test_apostrophes_and_underscores_preserved():
    tags, cap = parse_caption_text(
        "hand on another's neck, cat_ears, looking_at_viewer"
    )
    assert tags == ["hand on another's neck", "cat_ears", "looking_at_viewer"]
    assert cap == ""


def test_round_trip_via_caption_item(qapp, tmp_path):
    """A CaptionItem loading a tag-only .txt must put every tag in
    _user_tags and leave _caption empty."""
    from PIL import Image
    from src.models.caption_item import CaptionItem
    img = tmp_path / "x.png"
    Image.new("RGB", (4, 4), (1, 2, 3)).save(img)
    (tmp_path / "x.txt").write_text(
        "cum, on back, ejaculation, navel", encoding="utf-8",
    )
    ci = CaptionItem(img, "sub")
    assert ci.user_tags == ["cum", "on back", "ejaculation", "navel"]
    assert ci.caption == ""
