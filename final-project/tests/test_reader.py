import pytest

from app.reader import make_reader, markdown_to_text, parse_reply
from tools.bakeoff import title_error


def test_parse_plain_json():
    assert parse_reply('{"title": "The Kiss Quotient", "author": "Helen Hoang"}') == ("The Kiss Quotient", "Helen Hoang")


def test_parse_code_fence_and_nulls():
    assert parse_reply('```json\n{"title": "Dune", "author": null}\n```') == ("Dune", "")
    assert parse_reply('{"title": null, "author": null}') == ("", "")
    assert parse_reply('{"title": "unreadable", "author": "N/A"}') == ("", "")


def test_parse_falls_back_to_labelled_lines_and_garbage():
    assert parse_reply("Title: White Bird\nAuthor: R. J. Palacio") == ("White Bird", "R. J. Palacio")
    assert parse_reply("I cannot read this spine.") == ("", "")


def test_unknown_reader_is_rejected():
    with pytest.raises(ValueError):
        make_reader("magic")


def test_title_error_metric():
    assert title_error("Dune", "Dune Frank Herbert") == 0.0
    assert title_error("The Hobbit", "Hobbit The J R R Tolkien") <= 0.4
    assert title_error("Dune", "") == 1.0
    assert title_error("Clean Code", "Cean Code Robert Martn") <= 0.2


def test_markdown_is_flattened_to_words():
    md = "# White Bird\n\n![img](a.png)\n**R. J. Palacio**\n<div>A Wonder Story</div>\n"
    assert markdown_to_text(md) == "White Bird R. J. Palacio A Wonder Story"
