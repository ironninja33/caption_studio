from src.repositories import autotag_ignore_repo


def test_add_is_idempotent_case_insensitive(db_session):
    a = autotag_ignore_repo.add(db_session, "Score_9_up")
    b = autotag_ignore_repo.add(db_session, "score_9_up")
    db_session.commit()
    assert a.id == b.id
    assert autotag_ignore_repo.list_lower(db_session) == {"score_9_up"}


def test_remove_returns_true_for_existing_false_for_missing(db_session):
    autotag_ignore_repo.add(db_session, "aesthetic")
    db_session.commit()
    assert autotag_ignore_repo.remove(db_session, "AESTHETIC") is True
    assert autotag_ignore_repo.remove(db_session, "aesthetic") is False
    assert not autotag_ignore_repo.is_ignored(db_session, "aesthetic")


def test_is_ignored_case_insensitive(db_session):
    autotag_ignore_repo.add(db_session, "1girl")
    db_session.commit()
    assert autotag_ignore_repo.is_ignored(db_session, "1girl")
    assert autotag_ignore_repo.is_ignored(db_session, "1GIRL")
    assert not autotag_ignore_repo.is_ignored(db_session, "1boy")


def test_list_lower_returns_lowercase_set(db_session):
    for n in ("Foo", "BAR", "baz"):
        autotag_ignore_repo.add(db_session, n)
    db_session.commit()
    assert autotag_ignore_repo.list_lower(db_session) == {"foo", "bar", "baz"}


def test_list_all_sorted(db_session):
    for n in ("zebra", "apple", "mango"):
        autotag_ignore_repo.add(db_session, n)
    db_session.commit()
    rows = autotag_ignore_repo.list_all(db_session)
    assert [r.raw_tag.lower() for r in rows] == ["apple", "mango", "zebra"]


def test_add_empty_raises(db_session):
    import pytest
    with pytest.raises(ValueError):
        autotag_ignore_repo.add(db_session, "")
    with pytest.raises(ValueError):
        autotag_ignore_repo.add(db_session, "   ")
