from types import SimpleNamespace

from PIL import Image

from rapid_doc.utils.span_pre_proc import (
    _layout_images_capture_native_text,
    extract_table_fill_image,
)


def _page_with_caption(caption_bbox):
    return {
        "rotate_label": "0",
        "blocks": [
            {
                "lines": [
                    {
                        "spans": [
                            {
                                "text": "手动机械式空调控制器",
                                "bbox": SimpleNamespace(bbox=caption_bbox),
                            }
                        ]
                    }
                ]
            }
        ],
        "ori_image_list": [{"bbox": [0, 0, 100, 70], "uuid": "orig-uuid"}],
    }


def test_layout_image_covering_caption_is_replaced_by_original_bbox():
    page = _page_with_caption([20, 80, 80, 90])
    layout_image = {
        "poly": [0, 0, 100, 0, 100, 100, 0, 100],
        "pil_image": Image.new("RGB", (100, 100), "white"),
        "uuid": "layout-uuid",
    }
    assert _layout_images_capture_native_text(page, [layout_image], 1.0)
    table_res_dict = {
        "table_res": {
            "poly": [0, 0, 0, 0, 100, 100, 100, 100],
            "layout_image_list": [layout_image],
        },
        "useful_list": (0, 0, 0, 0, 100, 100, 100, 100),
    }
    images = extract_table_fill_image(page, table_res_dict, 1.0, False)
    assert len(images) == 1
    assert images[0]["bbox"] == [0, 0, 100, 70]
    assert images[0]["uuid"] == "layout-uuid"
    assert images[0]["pil_image"].size == (100, 70)


def test_caption_outside_image_box_is_not_trimmed():
    page = _page_with_caption([20, 120, 80, 130])
    layout_image = {"poly": [0, 0, 100, 0, 100, 100, 0, 100]}
    assert not _layout_images_capture_native_text(page, [layout_image], 1.0)
