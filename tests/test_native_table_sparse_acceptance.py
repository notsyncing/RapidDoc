"""A mostly-empty native table can still be the complete parse.

Cross-page continuation tables often have one long cell and many empty cells,
so the blank-cell ratio alone rejects the native result (0.89 on the reported
2014 annual reports) and the table falls through to a structure model that
reads the narrow, vertically-wrapped text as a few fragments.  The native
parse must be judged by the text it preserves, not only by how many cells are
empty.
"""
from rapid_doc.backend.pipeline.analyze_utils import (
    _native_line_grid_repair,
    _native_paragraph_repair,
    _native_paragraph_text,
    _native_row_anchor_cuts,
    _native_row_start_grid_repair,
    _native_shallow_grid_repair,
    _native_table_lost_signed_number,
    _native_table_text_coverage,
    _native_text_grid_html,
    _native_vertical_table_repair,
    _native_vertical_text_column,
    _native_vertical_text_evidence,
    _native_vertical_text_fragment,
    _native_vertical_text_table,
    _signed_numbers,
    _table_html_blank_ratio,
    _table_html_grid_shape,
)

BBOX = (0.0, 0.0, 500.0, 700.0)
TEXT = "有关上市规则及《公司章程》的规定，遵循等价、有偿、公平交易的原则，履行合法程序"


def _page(*spans):
    return {
        "blocks": [
            {
                "lines": [
                    {"spans": [{"bbox": [x0, y0, x1, y1], "text": text}
                               for x0, y0, x1, y1, text in spans]}
                ]
            }
        ]
    }


def _sparse_html(text):
    return ("<table><tbody><tr>"
            "<td></td><td></td><td></td>"
            f"<td>{text}</td>"
            "<td></td><td></td><td></td><td></td><td></td>"
            "</tr></tbody></table>")


def test_sparse_native_table_keeps_all_region_text():
    page = _page((240.0, 80.0, 290.0, 680.0, TEXT))
    html = _sparse_html(TEXT)

    assert _table_html_blank_ratio(html) > 0.45
    assert _native_table_text_coverage(page, BBOX, html) == 1.0


def test_native_table_that_drops_text_is_not_credited():
    page = _page((240.0, 80.0, 290.0, 680.0, TEXT))
    html = _sparse_html(TEXT[:10])

    assert _native_table_text_coverage(page, BBOX, html) < 0.9


def test_no_native_text_has_no_coverage():
    assert _native_table_text_coverage({"blocks": []}, BBOX, _sparse_html(TEXT)) is None


def test_char_level_coverage_ignores_spans_outside_the_table():
    page = _vertical_grid_page()
    page["blocks"] = [{"lines": [{"spans": [{
        "bbox": (-20.0, -30.0, 520.0, 310.0),
        "text": "年年度报告全文41" + "".join(
            str(char["char"]) for char in page["chars"]),
    }]}]}]
    bbox = (0.0, 0.0, 500.0, 300.0)
    grid = _native_vertical_text_table(page, bbox)

    assert _native_table_text_coverage(page, bbox, grid) < 0.95
    assert _native_table_text_coverage(page, bbox, grid, char_level=True) == 1.0


def test_vertical_table_repair_uses_char_level_coverage():
    page = _vertical_grid_page()
    page["blocks"] = [{"lines": [{"spans": [{
        "bbox": (-20.0, -30.0, 520.0, 310.0),
        "text": "年年度报告全文41" + "".join(
            str(char["char"]) for char in page["chars"]),
    }]}]}]
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 500.0, 300.0)}

    repaired = _native_vertical_table_repair(res, _sparse_html("公司"))

    assert repaired is not None
    assert "共青城善金谦久创业投资合伙企业" in repaired


def test_vertical_text_strip_is_recognised_as_text():
    # One upright character per line at the page edge: a continuation cell,
    # not a table grid.  Each span is roughly square and stacked vertically.
    page = _page(*[(3.3, 92.0 + index * 13.0, 13.0, 101.5 + index * 13.0, char)
                   for index, char in enumerate("有限责任公司")])
    vertical_bbox = (0.0, 88.0, 842.0, 173.0)

    assert _native_vertical_text_fragment(page, vertical_bbox) == "有限责任公司"


def test_horizontal_text_does_not_become_a_vertical_fragment():
    page = _page((240.0, 80.0, 290.0, 680.0, TEXT))

    assert _native_vertical_text_fragment(page, BBOX) is None


def test_native_table_that_drops_a_minus_sign_is_rejected():
    page = _page((240.0, 80.0, 290.0, 680.0, "（二）所有者投入和减少资本-61,301,849.85"))
    html = _sparse_html("（二）所有者投入和减少资本61,301,849.85")

    assert _native_table_lost_signed_number(page, BBOX, html) is True


def test_native_table_that_keeps_the_minus_sign_is_accepted():
    page = _page((240.0, 80.0, 290.0, 680.0, "（二）所有者投入和减少资本－61,301,849.85"))
    html = _sparse_html("（二）所有者投入和减少资本-61,301,849.85")

    assert _native_table_lost_signed_number(page, BBOX, html) is False


def test_coverage_normalises_typographic_quotes():
    # The native HTML writes ASCII quotes while the PDF text carries the
    # typographic form; that is not lost content.
    page = _page((240.0, 80.0, 290.0, 680.0, "“追加补偿探矿权”"))
    html = _sparse_html('"追加补偿探矿权"')

    assert _native_table_text_coverage(page, BBOX, html) == 1.0


def test_vertical_text_column_accepts_multi_glyph_runs():
    # Wrapped continuation text arrives as multi-character horizontal runs in
    # a narrow column, not one glyph per line.
    text = ("有关上市规则及公司章程的规定遵循等价有偿公平交易的原则履行合法程序"
            "保证信息披露真实准确完整不得有虚假记载误导性陈述或重大遗漏"
            "公司董事会应当勤勉尽责维护公司及全体股东的合法权益")
    rows = [text[index:index + 4] for index in range(0, len(text), 4)]
    page = _page(*[(240.0, 80.0 + index * 17.0, 280.0, 90.0 + index * 17.0, run)
                   for index, run in enumerate(rows)])

    assert _native_vertical_text_column(page, BBOX) == text


def test_wide_horizontal_paragraph_is_not_a_vertical_column():
    text = "有关上市规则及公司章程的规定遵循等价有偿公平交易的原则履行合法程序"
    rows = [text[index:index + 4] for index in range(0, len(text), 4)]
    page = _page(*[(20.0, 80.0 + index * 14.5, 480.0, 90.0 + index * 14.5, run)
                   for index, run in enumerate(rows)])

    assert _native_vertical_text_column(page, BBOX) is None


def _grid_page(rows):
    chars = []
    for y, cells in rows:
        for x, text in cells:
            for offset, char in enumerate(text):
                left = x + offset * 10.0
                chars.append({"char": char, "bbox": (left, y, left + 9.0, y + 9.0)})
    return {"chars": chars}


def test_native_text_grid_rebuilds_rows_and_columns():
    page = _grid_page([
        (5.0, [(5.0, "第一组")]),
        (40.0, [(5.0, "甲乙"), (105.0, "丙丁"), (205.0, "12")]),
        (70.0, [(5.0, "戊己"), (105.0, "庚辛"), (205.0, "34")]),
    ])
    rules = [(0.0, 0.0, 300.0, 0.0), (0.0, 30.0, 300.0, 30.0),
             (0.0, 60.0, 300.0, 60.0), (0.0, 100.0, 300.0, 100.0)]

    html = _native_text_grid_html(page, (0.0, 0.0, 300.0, 100.0), rules=rules)

    assert html is not None
    assert 'colspan="3"' in html
    assert "第一组" in html
    assert "甲乙" in html and "丙丁" in html and "12" in html
    assert "戊己" in html and "庚辛" in html and "34" in html


def test_native_text_grid_needs_more_than_one_column():
    page = _grid_page([(5.0, [(5.0, "只有一列")]), (40.0, [(5.0, "还是这一列")])])
    rules = [(0.0, 0.0, 300.0, 0.0), (0.0, 30.0, 300.0, 30.0),
             (0.0, 100.0, 300.0, 100.0)]

    assert _native_text_grid_html(page, (0.0, 0.0, 300.0, 100.0), rules=rules) is None


def test_table_html_grid_shape_counts_colspan():
    html = ('<table><tr><td colspan="3">标题</td></tr>'
            '<tr><td>a</td><td>b</td><td>c</td></tr></table>')

    assert _table_html_grid_shape(html) == (2, 3)


def _vertical_grid_page():
    chars = []
    for index, char in enumerate("公司共青城善金谦久创业投资合伙企业"):
        y = 10.0 + index * 12.0
        chars.append({"char": char, "bbox": (100.0, y, 109.0, y + 9.0)})
    for index, char in enumerate("负债表日暂未开展项目投资及退出"):
        y = 10.0 + index * 12.0
        chars.append({"char": char, "bbox": (300.0, y, 309.0, y + 9.0)})
    for index, char in enumerate("合计--"):
        x = 20.0 + index * 100.0
        chars.append({"char": char, "bbox": (x, 250.0, x + 9.0, 259.0)})
    return {"chars": chars}


def test_vertical_text_evidence_detects_multiple_columns():
    page = _vertical_grid_page()
    bbox = (0.0, 0.0, 500.0, 300.0)

    assert _native_vertical_text_evidence(page, bbox) is True


def test_vertical_text_evidence_rejects_horizontal_rows():
    page = _grid_page([
        (5.0, [(5.0, "第一组")]),
        (40.0, [(5.0, "甲乙"), (105.0, "丙丁"), (205.0, "12")]),
        (70.0, [(5.0, "戊己"), (105.0, "庚辛"), (205.0, "34")]),
    ])

    assert _native_vertical_text_evidence(page, (0.0, 0.0, 300.0, 100.0)) is False


def test_vertical_text_table_keeps_wrapped_amount_in_one_cell():
    page = _vertical_grid_page()
    for text, y, x0 in (("24,00", 180.0, 165.0), ("0,000", 190.0, 165.0),
                        (".00", 200.0, 174.0)):
        for index, char in enumerate(text):
            x = x0 + index * 9.0
            page["chars"].append({"char": char,
                                  "bbox": (x, y, x + 8.0, y + 8.0)})
    bbox = (0.0, 0.0, 500.0, 300.0)

    html = _native_vertical_text_table(page, bbox)

    assert html is not None
    assert "24,000,000.00" in html
    rows, cols = _table_html_grid_shape(html)
    assert rows == 2
    assert cols >= 2


def _paragraph_page():
    text = ("18、湛江市金顺房地产开发有限公司系本集团子公司之联营公司，于2024年7月22日向银行申请贷款，"
            "公司为前述融资事项提供50%连带责任保证担保，实际担保金额以银行放款金额为准。"
            "2024年12月31日，本集团提供的实际借款担保余额为人民币0.65亿元。"
            "19、南京威智置业有限公司系本集团子公司之合营公司，于2020年8月15日向银行申请贷款，"
            "担保期限为主合同项下债务履行期限届满之日起三年，担保余额为人民币1.48亿元。")
    rows = [text[index:index + 42] for index in range(0, len(text), 42)]
    spans = []
    chars = []
    for index, row in enumerate(rows):
        top = 10.0 + index * 14.0
        spans.append({"bbox": [20.0, top, 480.0, top + 10.0], "text": row})
        for offset, char in enumerate(row):
            left = 20.0 + offset * 10.0
            chars.append({"char": char, "bbox": (left, top, left + 9.0, top + 9.0)})
    page = {"blocks": [{"lines": [{"spans": spans}]}], "chars": chars}
    return page, text


def test_native_paragraph_text_recognises_wide_text_lines():
    page, text = _paragraph_page()

    assert _native_paragraph_text(page, BBOX) == text


def test_sparse_wired_table_is_repaired_by_native_paragraph():
    page, text = _paragraph_page()
    res = {"_page_dict": page, "_table_bbox": BBOX}

    repaired = _native_paragraph_repair(res, _sparse_html("公司"))

    assert repaired is not None
    assert text in repaired
    assert repaired.count("<td>") == 1


def test_wide_truncated_table_is_repaired_by_native_paragraph():
    page, text = _paragraph_page()
    half = text[:len(text) // 2]
    cells = [half] + [""] * 19
    model_html = "<table><tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr></table>"
    res = {"_page_dict": page, "_table_bbox": BBOX}

    repaired = _native_paragraph_repair(res, model_html)

    assert repaired is not None
    assert text in repaired
    assert repaired.count("<td>") == 1


def test_shallow_native_grid_replaces_sparse_model_table():
    rows = [("任晓涛", 5.0), ("黄昊", 105.0), ("杨小雯", 205.0), ("邵亚楼", 305.0)]
    page = _grid_page([(5.0, [(x, name) for name, x in rows])])
    page["blocks"] = [{"lines": [{"spans": [
        {"bbox": [x, 5.0, x + 30.0, 14.0], "text": name}
        for name, x in rows
    ]}]}]
    model_html = "<table><tr><td>任晓涛</td><td></td><td></td><td></td></tr></table>"
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 400.0, 40.0)}

    repaired = _native_shallow_grid_repair(res, model_html)

    assert repaired is not None
    assert "任晓涛" in repaired and "邵亚楼" in repaired
    assert _table_html_grid_shape(repaired) == (1, 4)


def test_row_start_grid_recovers_incomplete_multirow_table():
    chars = []
    spans = []
    rows = [
        ("项目一", "说明一", "100.00"),
        ("项目二", "说明二", "200.00"),
        ("项目三", "说明三", "300.00"),
    ]
    for row_idx, row in enumerate(rows):
        top = 10.0 + row_idx * 24.0
        for col, text in enumerate(row):
            left = 5.0 + col * 150.0
            spans.append({"bbox": [left, top, left + 120.0, top + 10.0], "text": text})
            for offset, char in enumerate(text):
                x = left + offset * 9.0
                chars.append({"char": char, "bbox": (x, top, x + 8.0, top + 9.0)})
    page = {"blocks": [{"lines": [{"spans": spans}]}], "chars": chars}
    model_html = ("<table><tr><td>项目一</td><td>说明一</td><td>100.00</td></tr>"
                  "<tr><td></td><td></td><td></td></tr></table>")
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 500.0, 90.0)}

    repaired = _native_row_start_grid_repair(res, model_html)

    assert repaired is not None
    assert "项目二" in repaired and "300.00" in repaired
    assert _table_html_grid_shape(repaired)[0] >= 2


def test_row_anchor_cuts_align_wrapped_label_rows():
    runs = []
    for row, center in enumerate((30.0, 90.0, 150.0)):
        for offset in (-15.0, 0.0, 15.0):
            runs.append((center + offset, 5.0, 60.0, f"第{row}行标签"))
        runs.append((center, 150.0, 200.0, "100.00"))
        runs.append((center, 250.0, 300.0, "200.00"))

    cuts = _native_row_anchor_cuts(runs, (0.0, 0.0, 400.0, 200.0), 10.0)

    assert cuts == [0.0, 60.0, 120.0, 200.0]


def test_line_grid_repairs_vertical_text_cells():
    chars = []
    spans = []
    cells = [
        (0.0, 0.0, "项目一", True),
        (100.0, 0.0, "100", False),
        (0.0, 50.0, "项目二", True),
        (100.0, 50.0, "200", False),
    ]
    for left, top, text, vertical in cells:
        spans.append({"bbox": [left + 5.0, top + 5.0, left + 90.0, top + 45.0], "text": text})
        for offset, char in enumerate(text):
            x = left + 20.0
            y = top + 10.0 + offset * 14.0 if vertical else top + 20.0
            if not vertical:
                x = left + 20.0 + offset * 20.0
            chars.append({"char": char, "bbox": (x, y, x + 9.0, y + 9.0)})
    page = {
        "chars": chars,
        "blocks": [{"lines": [{"spans": spans}]}],
        "vector_lines": [
            {"x1": 0.0, "y1": 50.0, "x2": 300.0, "y2": 50.0},
            {"x1": 100.0, "y1": 0.0, "x2": 100.0, "y2": 100.0},
        ],
    }
    model_html = ("<table><tr><td>100</td><td></td><td></td></tr>"
                  "<tr><td></td><td></td><td></td></tr>"
                  "<tr><td></td><td></td><td></td></tr></table>")
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 300.0, 100.0)}

    repaired = _native_line_grid_repair(res, model_html)

    assert repaired is not None
    assert "项目一" in repaired and "项目二" in repaired
    assert "100" in repaired and "200" in repaired


def test_line_grid_rejects_collapsing_meaningful_cells():
    text = "合计145,932,055.53补充说明"
    chars = []
    for offset, char in enumerate(text):
        x = 10.0 + offset * 9.0
        chars.append({"char": char, "bbox": (x, 10.0, x + 8.0, 19.0)})
    page = {
        "chars": chars,
        "blocks": [{"lines": [{"spans": [{"bbox": [10.0, 10.0, 290.0, 19.0], "text": text}]}]}],
        "vector_lines": [],
    }
    model_html = ("<table><tr><td>合计</td><td></td><td></td></tr>"
                  "<tr><td></td><td>145,932,055.53</td><td></td></tr>"
                  "<tr><td></td><td></td><td></td></tr></table>")
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 300.0, 40.0)}

    assert _native_line_grid_repair(res, model_html) is None


def test_line_grid_allows_single_character_fragments():
    text = "于签署了"
    chars = []
    for offset, char in enumerate(text):
        y = 5.0 + offset * 14.0
        chars.append({"char": char, "bbox": (10.0, y, 19.0, y + 9.0)})
    page = {
        "chars": chars,
        "blocks": [{"lines": [{"spans": [{"bbox": [10.0, 5.0, 19.0, 47.0], "text": text}]}]}],
        "vector_lines": [],
    }
    model_html = ("<table><tr><td>于</td><td></td><td></td></tr>"
                  "<tr><td>签</td><td></td><td></td></tr>"
                  "<tr><td></td><td></td><td></td></tr></table>")
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 300.0, 60.0)}

    repaired = _native_line_grid_repair(res, model_html)

    assert repaired is not None
    assert "于签署了" in repaired


def test_normal_table_is_not_repaired_by_paragraph():
    page = _grid_page([
        (5.0, [(5.0, "第一组")]),
        (40.0, [(5.0, "甲乙"), (105.0, "丙丁"), (205.0, "12")]),
        (70.0, [(5.0, "戊己"), (105.0, "庚辛"), (205.0, "34")]),
    ])
    model_html = ('<table><tr><td>第一组</td></tr><tr><td>甲乙</td><td>丙丁</td>'
                  '<td>12</td></tr><tr><td>戊己</td><td>庚辛</td><td>34</td></tr></table>')
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 300.0, 100.0), "table_res": {}}

    assert _native_paragraph_repair(res, model_html) is None


def test_table_dash_placeholder_is_not_a_negative_number():
    assert _signed_numbers("----24,000,000.00------0.000.00------") == set()
    assert _signed_numbers("（二）所有者投入和减少资本-61,301,849.85") == {
        "-61,301,849.85"}


def test_vertical_table_repair_keeps_normal_tables():
    page = _grid_page([
        (5.0, [(5.0, "第一组")]),
        (40.0, [(5.0, "甲乙"), (105.0, "丙丁"), (205.0, "12")]),
        (70.0, [(5.0, "戊己"), (105.0, "庚辛"), (205.0, "34")]),
    ])
    model_html = ('<table><tr><td>第一组</td></tr><tr><td>甲乙</td><td>丙丁</td>'
                  '<td>12</td></tr><tr><td>戊己</td><td>庚辛</td><td>34</td></tr></table>')
    res = {"_page_dict": page, "_table_bbox": (0.0, 0.0, 300.0, 100.0)}

    assert _native_vertical_table_repair(res, model_html) is None
