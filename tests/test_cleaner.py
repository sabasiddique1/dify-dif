from app.cleaner import clean_text


def test_clean_text_removes_extra_spaces():
    text = "Hello   world\n\n\nTest"
    cleaned = clean_text(text)
    assert "Hello world" in cleaned