from rapid_doc.model.table.utils import (
    normalize_table_cell_text,
    normalize_table_html_cell_text,
)


def test_single_digit_spaces_are_joined_in_announcement_number():
    raw = "《进展公告》，公告编号：2 0 1 9-8 5 、1 1 4 ， 详 见巨潮资讯网"
    assert normalize_table_cell_text(raw) == "《进展公告》，公告编号：2019-85、114，详见巨潮资讯网"


def test_grouped_numbers_keep_their_separator():
    assert normalize_table_cell_text("公告编号：2019 24、84") == "公告编号：2019 24、84"


def test_html_cell_normalization_repairs_vertical_digits():
    html = (
        "<table><tr><td></td><td>的公告》及《进展公告》，公告编号："
        "2 0 1 9-8 5 、1 1 4 ， 详 见</td></tr></table>"
    )
    normalized = normalize_table_html_cell_text(html)
    assert "公告编号：2019-85、114，详见" in normalized
