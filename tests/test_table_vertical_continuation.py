from rapid_doc.utils.table_merge import (
    BlockType,
    _build_table_state,
    merge_vertical_continuation_tables,
)


def _table_block(html):
    body = {
        "type": BlockType.TABLE_BODY,
        "lines": [{"spans": [{"html": html}]}],
    }
    return {
        "type": BlockType.TABLE,
        "bbox": [0, 0, 500, 700],
        "blocks": [body],
    }


def test_vertical_text_page_is_absorbed_into_previous_row():
    previous_cells = [""] * 17
    previous_cells[0] = "厦门兴业银行东区支行"
    previous_cells[7] = "包括但不限于货币市场"
    previous_cells[16] = "《关于使用闲置自有资"
    previous = (
        "<table><tr>"
        + "".join(f"<td>{cell}</td>" for cell in previous_cells)
        + "</tr></table>"
    )

    # A continuation page loses two empty columns.  The tall text is emitted
    # in column 7, and the right-hand announcement in column 14.
    current_rows = []
    for left, right in [
        ("工具，银行存款", "金进行现金管理"),
        ("及债务融资工具", ""),
    ]:
        cells = [""] * 15
        cells[7] = left
        if right:
            cells[14] = right
        current_rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")

    pages = [
        {"para_blocks": [_table_block(previous)]},
        {"para_blocks": [_table_block("<table>" + "".join(current_rows) + "</table>")]},
    ]

    merge_vertical_continuation_tables(pages)

    assert not pages[1]["para_blocks"]
    state = _build_table_state(pages[0]["para_blocks"][0])
    assert len(state.rows) == 1
    cells = state.rows[0].find_all("td")
    assert cells[7].get_text("", strip=True) == "包括但不限于货币市场工具，银行存款及债务融资工具"
    assert cells[16].get_text("", strip=True) == "《关于使用闲置自有资金进行现金管理"
