from app.matcher import decide, score
from app.models import Book


def b(title, author, key=None):
    return Book(key=key or title, title=title, authors=[author])


BOOKS = [b("Dune", "Frank Herbert"), b("Dune Messiah", "Frank Herbert"), b("The Hobbit", "J.R.R. Tolkien"),
         b("Clean Code", "Robert C. Martin")]


def test_clean_read_is_confirmed():
    d = decide("The Hobbit J R R Tolkien", BOOKS)
    assert d.status == "confirmed" and d.best.title == "The Hobbit"


def test_ocr_typos_still_match():
    d = decide("Cean Code Robert C Martn", BOOKS)
    assert d.best.title == "Clean Code"


def test_ambiguous_prefix_is_not_silently_accepted():
    # "Dune" alone also fits "Dune Messiah", but fully explains only Dune
    d = decide("Dune", BOOKS)
    assert d.best.title == "Dune" and d.status == "confirmed"
    assert [b.title for b, _ in d.candidates] == ["Dune"]  # Dune Messiah is too weak to offer


def test_stray_letters_never_confirm():
    d = decide("Th", BOOKS)
    assert d.status != "confirmed"


def test_empty_text_is_unread():
    assert decide("  ", BOOKS).status == "unread"


def test_no_candidates_is_uncertain():
    assert decide("Some Title Here", []).status == "uncertain"


def test_duplicate_editions_do_not_kill_the_margin():
    editions = [b("The Hobbit", "J.R.R. Tolkien", "a"), b("The Hobbit", "J.R.R. Tolkien", "b"), b("Dune", "Frank Herbert")]
    assert decide("The Hobbit Tolkien", editions).status == "confirmed"


def test_score_is_bounded():
    assert 0 <= score("anything at all", BOOKS[0]) <= 100


# Real OCR strings from a user's shelf (SAM 3 crops), with the books they got wrongly matched to.
def test_kiss_quotient_is_not_kiss_kiss():
    ocr = "HELEN The) Kiss Qustient HOANG"
    right, wrong = b("The Kiss Quotient", "Helen Hoang"), b("Kiss Kiss", "Roald Dahl")
    assert score(ocr, right) > 85 > 40 > score(ocr, wrong)
    d = decide(ocr, [wrong, right])
    assert d.status == "confirmed" and d.best.title == "The Kiss Quotient"


def test_love_and_other_disasters_beats_a_longer_title_containing_it():
    ocr = "AAITYA Love & Other Disasters"
    right = b("Love & Other Disasters", "Anita Kelly")
    wrong = b("My First Love and Other Disasters", "Francine Pascal")
    assert score(ocr, right) > score(ocr, wrong) + 6
    assert decide(ocr, [wrong, right]).best.title == "Love & Other Disasters"


def test_glued_author_name_and_partial_title_is_offered_not_confirmed():
    ocr = "THE MOST CRIME Y ALLYCARTER"
    right = b("The Most Wanted Crime of the Year", "Ally Carter")
    wrong = b("The Most Dangerous Game", "Richard Connell")
    assert score(ocr, right) > score(ocr, wrong)
    d = decide(ocr, [wrong, right])
    assert d.best.title == "The Most Wanted Crime of the Year" and d.status == "uncertain"


def test_title_buried_in_unexplained_text_does_not_confirm():
    assert decide("Zebra Quartz Hobbit Mango Lemon Piano", BOOKS).status != "confirmed"


def test_white_bird_subtitle_on_the_spine_and_glued_author():
    ocr = "R.J. PalacioWHITE BIRD A WenDER STORY"
    right = Book(key="w", title="White Bird: A Wonder Story", authors=["R. J. Palacio"])
    other = Book(key="o", title="Bird", authors=["Someone Else"])
    assert score(ocr, right) > 85
    d = decide(ocr, [other, right])
    assert d.status == "confirmed" and d.best.title.startswith("White Bird")


def test_subtitle_may_be_missing_from_the_spine():
    right = Book(key="w", title="White Bird: A Wonder Story", authors=["R. J. Palacio"])
    assert score("WHITE BIRD R.J. Palacio", right) > 85
