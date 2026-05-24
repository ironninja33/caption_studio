"""Phase 6 revert repository tests."""
from src.db.schema import ImageRecord
from src.repositories import image_caption_repo, image_tag_repo


def test_revert_caption_walks_back(db_session):
    rec = ImageRecord(image_hash="x")
    db_session.add(rec); db_session.commit()

    image_caption_repo.upsert(db_session, rec.id, "v1", origin="user")
    image_caption_repo.upsert(db_session, rec.id, "v2", origin="user")
    image_caption_repo.upsert(db_session, rec.id, "v3", origin="user")
    db_session.commit()

    # Current is v3, revisions hold [v2, v1].
    assert image_caption_repo.get(db_session, rec.id).text == "v3"
    image_caption_repo.revert(db_session, rec.id)
    db_session.commit()
    assert image_caption_repo.get(db_session, rec.id).text == "v2"
    image_caption_repo.revert(db_session, rec.id)
    db_session.commit()
    assert image_caption_repo.get(db_session, rec.id).text == "v1"


def test_revert_walks_back_until_empty(db_session):
    """After reverting past the deepest snapshot, further reverts return None
    and leave current unchanged."""
    rec = ImageRecord(image_hash="x")
    db_session.add(rec); db_session.commit()
    image_caption_repo.upsert(db_session, rec.id, "v1", origin="user")
    image_caption_repo.upsert(db_session, rec.id, "v2", origin="user")
    db_session.commit()
    # current=v2, revisions=[v1]
    assert image_caption_repo.revert(db_session, rec.id) == "v1"
    db_session.commit()
    # current=v1, revisions=[]
    assert image_caption_repo.revert(db_session, rec.id) is None
    db_session.commit()
    assert image_caption_repo.get(db_session, rec.id).text == "v1"


def test_revert_when_no_revision(db_session):
    rec = ImageRecord(image_hash="x")
    db_session.add(rec); db_session.commit()
    assert image_caption_repo.revert(db_session, rec.id) is None


def test_revert_tags_walks_back(db_session):
    rec = ImageRecord(image_hash="x")
    db_session.add(rec); db_session.commit()
    image_tag_repo.replace_all(db_session, rec.id,
                               [{"tag_text": "a", "origin": "user"}])
    image_tag_repo.replace_all(db_session, rec.id,
                               [{"tag_text": "a", "origin": "user"},
                                {"tag_text": "b", "origin": "user"}])
    db_session.commit()
    current = image_tag_repo.list_for_image(db_session, rec.id)
    assert [r.tag_text for r in current] == ["a", "b"]
    image_tag_repo.revert(db_session, rec.id)
    db_session.commit()
    current = image_tag_repo.list_for_image(db_session, rec.id)
    assert [r.tag_text for r in current] == ["a"]
