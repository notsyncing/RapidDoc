# Copyright (c) RapidAI. All rights reserved.
"""
批量分析模块
"""
import copy
import difflib
import os
import re
from html import escape, unescape
from typing import List, Dict, Tuple
from collections import Counter, defaultdict
from functools import lru_cache

import cv2
import numpy as np
from loguru import logger
from tqdm import tqdm

from .layout_recovery import _has_foreground_ink
from .model_init import AtomModelSingleton
from .model_list import AtomicModel
from ...model.table.utils import normalize_table_ocr_text
from ...model.table.rule_table import build_rule_table, build_track_table
from ...model.docvortex_adapter import recover_docvortex_table, use_docvortex_table_rules, use_docvortex_ocr_table_rules
from ...model.table.utils import normalize_table_html_cell_text
from ...utils.bbox_utils import normalize_to_int_bbox
from ...utils.boxbase import rotate_table_image
from ...utils.config_reader import get_env_batch_size
from ...utils.openvino_shapes import padded_batches
from ...utils.enum_class import CategoryId
from ...utils.model_utils import crop_img
from ...utils.ocr_utils import (
    merge_det_boxes, update_det_boxes, sorted_boxes, get_rotate_crop_image,
    get_adjusted_mfdetrec_res, get_ocr_result_list, OcrConfidence, get_ocr_result_list_table
)
from ...utils.span_pre_proc import (
    txt_spans_extract, txt_spans_bbox_extract,
    txt_most_angle_extract_table, extract_table_fill_image
)


# =================================== OCR-det ===================================
def _native_row_gaps(image, native_boxes, useful_list):
    pad_x, pad_y, x0, y0, x1, y1, _, _ = useful_list
    bands = sorted((min(p[1] for p in box), max(p[1] for p in box)) for box in native_boxes)
    line_height = float(np.median([bottom - top for top, bottom in bands]))
    if line_height <= 0:
        return []
    # 只检查高度足够容纳另一行的空档。同行内的缺字继续由原生文本负责。
    end = pad_y + y1 - y0
    cursor = pad_y
    for top, bottom in (*bands, (end, end)):
        top = min(top, end)
        if top - cursor >= .8 * line_height and _has_foreground_ink(
            image, (pad_x, cursor, pad_x + x1 - x0, top)
        ):
            return bands
        cursor = max(cursor, bottom)
    return []


def _without_native_rows(boxes, native_bands):
    missing = []
    for box in boxes:
        top, bottom = min(p[1] for p in box), max(p[1] for p in box)
        if bottom > top and not any(
            min(bottom, end) - max(top, start) > .2 * min(bottom - top, end - start)
            for start, end in native_bands
        ):
            missing.append(box)
    return missing


def _extract_text_from_pdf(
        ocr_res_all_page: List[Dict],
        pdf_dict_list: List[Dict],
        scale_list: List[float],
        *,
        recover_missing_rows=False,
):
    """从 PDF 中提取文本框"""
    ocr_res_grouped = {}
    for x in ocr_res_all_page:
        ocr_res_grouped.setdefault(x["page_idx"], []).append(x)

    total_texts = sum(len(texts) for texts in ocr_res_grouped.values())

    with tqdm(total=total_texts, desc="PDF-det Predict") as pbar:
        for page_idx, text_list in ocr_res_grouped.items():
            page_dict = pdf_dict_list[page_idx] if text_list else {}
            scale = scale_list[page_idx] if text_list else 1.0

            for ocr_res_dict in text_list:
                if ocr_res_dict['ocr_enable']:
                    continue
                if page_dict.get("rotate_label") in ["90", "180", "270"]:
                    ocr_res_dict['ocr_enable'] = True
                    continue

                for res in ocr_res_dict['ocr_res_list']:
                    if res.get('native_text'):
                        ocr_res_dict['layout_res'].append({
                            'poly': res['poly'],
                            'category_id': CategoryId.OcrText,
                            'score': 1.0,
                            'text': res['native_text'],
                            'docvortex_native_text': True,
                            'original_label': res.get('original_label'),
                            'original_order': res.get('original_order'),
                        })
                        continue
                    new_image, useful_list = crop_img(
                        res, ocr_res_dict['np_img'], crop_paste_x=50, crop_paste_y=50
                    )

                    adjusted_mfdetrec_res = get_adjusted_mfdetrec_res(
                        ocr_res_dict['single_page_mfdetrec_res'] + ocr_res_dict['checkbox_res'],
                        useful_list
                    )

                    bgr_image = cv2.cvtColor(new_image, cv2.COLOR_RGB2BGR)
                    ocr_res = txt_spans_bbox_extract(
                        page_dict, res, mfd_res=adjusted_mfdetrec_res,
                        scale=scale, useful_list=useful_list
                    )

                    if ocr_res:
                        if recover_missing_rows:
                            native_bands = _native_row_gaps(bgr_image, ocr_res, useful_list)
                            if native_bands:
                                res['_native_ocr_bands'] = native_bands
                        ocr_result_list = get_ocr_result_list(
                            ocr_res, useful_list, ocr_res_dict['ocr_enable'],
                            bgr_image, ocr_res_dict['lang'],
                            res['original_label'], res['original_order']
                        )
                        ocr_res_dict['layout_res'].extend(ocr_result_list)

                pbar.update(1)

def _apply_mask_boxes_to_image(
    bgr_image: np.ndarray,
    mask_boxes: list[dict] | None,
) -> np.ndarray:
    if not mask_boxes:
        return bgr_image

    masked_image = bgr_image.copy()
    image_h, image_w = masked_image.shape[:2]
    for mask_box in mask_boxes:
        bbox = mask_box.get("bbox")
        if bbox is None:
            continue

        int_bbox = normalize_to_int_bbox(bbox, image_size=(image_h, image_w))
        if int_bbox is None:
            continue

        x0, y0, x1, y1 = int_bbox
        masked_image[y0:y1, x0:x1] = 255

    return masked_image


_DET_MEM_BUDGET_MIN = 256 * 1024 ** 2  # 256 MB
_DET_MEM_BUDGET_MAX = 512 * 1024 ** 2  # 512 MB：单批 f32 输入预算


@lru_cache(maxsize=1)
def _gpu_det_mem_budget() -> int:
    """OCR-det 单次推理输入张量的显存预算（字节）。

    Intel GPU 即使总显存很大，单块 buffer 分配也存在上限
    （GPU_DEVICE_MAX_ALLOC_MEM_SIZE，常见 4GB）；同时 det 输入只是整条
    GPU 管线（布局/表格/公式/rec + THROUGHPUT 多请求）的一部分，预算
    需同时受单块上限和总显存比例约束，避免吃满设备显存导致进程 OOM。
    iGPU 共享内存下，f32 输入还会在系统内存里再占一份（预分配 buffer）
    且 GPU 拷贝同样落在系统内存，加上首批 JIT 编译时的激活池峰值，
    预算上限保持 512MB 保守。可用环境变量 RAPID_DOC_DET_MEM_BUDGET_MB
    覆盖（单位 MB）。

    GPU 属性进程内不变，用 lru_cache 保证只查询一次。
    """
    hard_max = _DET_MEM_BUDGET_MAX
    env_mb = os.getenv("RAPID_DOC_DET_MEM_BUDGET_MB")
    if env_mb:
        try:
            hard_max = max(int(env_mb) * 1024 ** 2, _DET_MEM_BUDGET_MIN)
        except ValueError:
            pass
    try:
        from rapid_doc.utils.openvino_core import get_openvino_core
        core = get_openvino_core()
        if 'GPU' in core.available_devices:
            total_mem = int(core.get_property('GPU', 'GPU_DEVICE_TOTAL_MEM_SIZE'))
            budget = int(total_mem * 0.15)
            try:
                max_alloc = int(core.get_property('GPU', 'GPU_DEVICE_MAX_ALLOC_MEM_SIZE'))
                budget = min(budget, int(max_alloc * 0.6))
            except Exception:
                # 该属性在部分 OpenVINO 版本/驱动上不存在，降级为总显存比例预算
                logger.warning(
                    'Failed to query GPU_DEVICE_MAX_ALLOC_MEM_SIZE, '
                    'fall back to total-memory ratio budget'
                )
            return min(max(budget, _DET_MEM_BUDGET_MIN), hard_max)
    except Exception:
        # openvino 未安装 / GPU 不可用 / 查询失败，降级为默认预算
        logger.warning(
            f'Failed to query GPU memory, use default det budget '
            f'{hard_max / (1024 ** 3):.1f}GB'
        )
    return hard_max


def _gpu_safe_det_batch_size(max_h: int, max_w: int, requested: int) -> int:
    """按显存预算限制 OCR-det 的 batch 大小，防止输入张量
    （NCHW f32：batch * 3 * H * W * 4 字节）超过设备单次分配上限。"""
    if requested <= 1:
        return requested
    bytes_per_img = max_h * max_w * 3 * 4
    budget = _gpu_det_mem_budget()
    safe = max(1, budget // max(bytes_per_img, 1))
    return min(requested, safe)

def _run_ocr_det_batch(
        ocr_res_all_page: List[Dict],
        atom_model_manager: AtomModelSingleton,
        ocr_config
):
    """批量 OCR 检测"""
    # OCR 配置
    use_det_mode = ocr_config.get("use_det_mode", "auto")
    ocr_det_base_batch_size = get_env_batch_size(
        'RAPID_DOC_OCR_DET_BATCH_SIZE', ocr_config.get("Det.rec_batch_num", 1)
    )

    # 按语言直接分组，避免额外的全局列表持有 bgr_image 引用，
    # 大文档下全量 crop 可达数 GB，处理完一批即释放。
    lang_groups = defaultdict(list)

    for ocr_res_dict in ocr_res_all_page:
        for res in ocr_res_dict['ocr_res_list']:
            ocr_enable = ocr_res_dict['ocr_enable']
            native_bands = res.pop('_native_ocr_bands', [])

            if not ocr_res_dict['ocr_enable']:
                if res.get('need_ocr_det') or native_bands:
                    ocr_enable = True
                elif use_det_mode == 'txt' or (use_det_mode != 'ocr' and not res.get('need_ocr_det')):
                    continue

            res.pop('need_ocr_det', None)

            new_image, useful_list = crop_img(
                res, ocr_res_dict['np_img'], crop_paste_x=50, crop_paste_y=50
            )

            adjusted_mfdetrec_res = get_adjusted_mfdetrec_res(
                ocr_res_dict['single_page_mfdetrec_res'] + ocr_res_dict['checkbox_res'],
                useful_list
            )

            bgr_image = cv2.cvtColor(new_image, cv2.COLOR_RGB2BGR)

            # NOTE: 不在此生成 det_image（mask 拷贝），改为在推理时按批
            # 即时生成，避免大文档下全量 crop 的额外拷贝驻留系统内存。
            lang_groups[ocr_res_dict['lang']].append((
                bgr_image, None, useful_list, ocr_res_dict,
                adjusted_mfdetrec_res, ocr_res_dict['lang'], res, ocr_enable, native_bands
            ))

    if not lang_groups:
        return

    RESOLUTION_GROUP_STRIDE = 64

    for lang, lang_crop_list in lang_groups.items():
        if not lang_crop_list:
            continue

        ocr_model = atom_model_manager.get_atom_model(
            atom_model_name=AtomicModel.OCR,
            lang=lang,
            ocr_config=ocr_config,
        )

        def _detect_and_collect(group_crops, batch_images, recovered_boxes, batch_results):
            for idx, (info, (dt_boxes, _)) in enumerate(zip(group_crops, batch_results)):
                (bgr_image, _det_image, useful_list, ocr_res_dict, adjusted_mfdetrec_res,
                 _lang, res, ocr_enable, native_bands) = info
                recovered = recovered_boxes.get(idx)
                is_recovered = False
                if (dt_boxes is None or len(dt_boxes) == 0) and recovered is not None and len(recovered) > 0:
                    dt_boxes = recovered
                    is_recovered = True

                if dt_boxes is not None and len(dt_boxes) > 0:
                    dt_boxes_sorted = sorted_boxes(dt_boxes)
                    dt_boxes_merged = merge_det_boxes(dt_boxes_sorted) if dt_boxes_sorted else []
                    dt_boxes_final = (
                        update_det_boxes(dt_boxes_merged, adjusted_mfdetrec_res)
                        if dt_boxes_merged and adjusted_mfdetrec_res
                        else dt_boxes_merged
                    )
                    if native_bands:
                        dt_boxes_final = _without_native_rows(dt_boxes_final, native_bands)

                    if dt_boxes_final:
                        ocr_res = [box.tolist() if hasattr(box, 'tolist') else box for box in dt_boxes_final]
                        ocr_result_list = get_ocr_result_list(
                            ocr_res, useful_list, ocr_enable, bgr_image,
                            _lang, res['original_label'], res['original_order']
                        )
                        if is_recovered:
                            for ocr_item in ocr_result_list:
                                ocr_item["_recovered"] = True
                        ocr_res_dict['layout_res'].extend(ocr_result_list)

        # GPU 模式：所有 crop 统一 pad 到全局最大尺寸 → 单一 GPU shape → 无需重编译
        device = ocr_config.get("Det.device", "cpu")
        if ocr_config.get("sycl_infer") or "gpu" in device.lower() or "openvino" in device.lower():
            # The size scan used to mask/copy every crop and then the batch
            # loop masked it again - two copies of every text region per
            # window, ~90 crops a page.  Keep the first pass's result; the
            # masks are per-window inputs and do not change between the two
            # passes.
            max_h = max_w = 0
            det_images = []
            for info in lang_crop_list:
                bgr_image, _, _, _, adjusted_mfdetrec_res, _, _, _, _ = info
                det_image = _apply_mask_boxes_to_image(bgr_image, adjusted_mfdetrec_res)
                det_images.append(det_image)
                h, w = det_image.shape[:2]
                max_h = max(max_h, ((h + RESOLUTION_GROUP_STRIDE - 1) // RESOLUTION_GROUP_STRIDE) * RESOLUTION_GROUP_STRIDE)
                max_w = max(max_w, ((w + RESOLUTION_GROUP_STRIDE - 1) // RESOLUTION_GROUP_STRIDE) * RESOLUTION_GROUP_STRIDE)

            det_batch_size = min(len(lang_crop_list), ocr_det_base_batch_size)
            det_batch_size = _gpu_safe_det_batch_size(max_h, max_w, det_batch_size)

            # 按批 pad + 推理：避免全量 crop 的 pad 副本驻留系统内存
            # （大文档下可达数 GB），每批推理完立即处理并释放。
            # The batch's images share one (N, max_h, max_w, 3) white buffer:
            # a per-image np.ones allocation was 90 crops x 24 pages of
            # page-sized memset per window.
            for start in tqdm(range(0, len(lang_crop_list), det_batch_size), desc=f"OCR-det {lang}"):
                batch_info = lang_crop_list[start:start + det_batch_size]
                n_batch = len(batch_info)
                canvas = np.full((n_batch, max_h, max_w, 3), 255, dtype=np.uint8)
                batch_images = []
                for j in range(n_batch):
                    det_image = det_images[start + j]
                    h, w = det_image.shape[:2]
                    canvas[j, :h, :w] = det_image
                    det_images[start + j] = None
                    batch_images.append(canvas[j])

                recovered_boxes = {
                    idx: None
                    for idx, info in enumerate(batch_info)
                    if info[6].get("category_id") == CategoryId.Text and not info[4] and not info[8]
                }
                try:
                    batch_results = ocr_model.det_batch_predict(
                        batch_images, det_batch_size, recovered_boxes=recovered_boxes or None
                    )
                except TypeError:
                    recovered_boxes = {}
                    batch_results = ocr_model.det_batch_predict(batch_images, det_batch_size)

                _detect_and_collect(batch_info, batch_images, recovered_boxes, batch_results)

                # 处理完该批立即释放 bgr_image 引用，避免全量驻留
                for i in range(start, start + len(batch_info)):
                    lang_crop_list[i] = None
        else:
            # CPU 模式：按分辨率分组，避免无用 padding 增大计算量
            resolution_groups = defaultdict(list)
            for info in lang_crop_list:
                bgr_image, _, _, _, adjusted_mfdetrec_res, _, _, _, _ = info
                cropped_img = _apply_mask_boxes_to_image(bgr_image, adjusted_mfdetrec_res)
                h, w = cropped_img.shape[:2]
                target_h = ((h + RESOLUTION_GROUP_STRIDE - 1) // RESOLUTION_GROUP_STRIDE) * RESOLUTION_GROUP_STRIDE
                target_w = ((w + RESOLUTION_GROUP_STRIDE - 1) // RESOLUTION_GROUP_STRIDE) * RESOLUTION_GROUP_STRIDE
                resolution_groups[(target_h, target_w)].append(info)

            for (target_h, target_w), group_crops in tqdm(resolution_groups.items(), desc=f"OCR-det {lang}"):
                batch_images = []
                for info in group_crops:
                    bgr_image, _, _, _, adjusted_mfdetrec_res, _, _, _, _ = info
                    img = _apply_mask_boxes_to_image(bgr_image, adjusted_mfdetrec_res)
                    h, w = img.shape[:2]
                    padded_img = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
                    padded_img[:h, :w] = img
                    batch_images.append(padded_img)

                det_batch_size = min(len(batch_images), ocr_det_base_batch_size)
                recovered_boxes = {
                    idx: None
                    for idx, info in enumerate(group_crops)
                    if info[6].get("category_id") == CategoryId.Text and not info[4] and not info[8]
                }
                try:
                    batch_results = ocr_model.det_batch_predict(
                        batch_images, det_batch_size, recovered_boxes=recovered_boxes or None
                    )
                except TypeError:
                    recovered_boxes = {}
                    batch_results = ocr_model.det_batch_predict(batch_images, det_batch_size)

                _detect_and_collect(group_crops, batch_images, recovered_boxes, batch_results)

# =================================== OCR-rec ===================================
def _run_ocr_rec_postprocess(images_layout_res: List[List[Dict]], ocr_config):
    """OCR rec 后处理"""
    atom_model_manager = AtomModelSingleton()

    need_ocr_by_lang = {}
    img_crop_by_lang = {}
    recovered_ocr_by_lang = {}
    recovered_crop_by_lang = {}

    for layout_res in images_layout_res:
        for item in layout_res:
            if item['category_id'] == CategoryId.OcrText:
                if 'np_img' in item and 'lang' in item:
                    lang = item['lang']
                    is_recovered = bool(item.pop('_recovered', False))
                    items_map = recovered_ocr_by_lang if is_recovered else need_ocr_by_lang
                    crops_map = recovered_crop_by_lang if is_recovered else img_crop_by_lang

                    if lang not in items_map:
                        items_map[lang] = []
                        crops_map[lang] = []

                    items_map[lang].append(item)
                    crops_map[lang].append(item['np_img'])

                    item.pop('np_img')
                    item.pop('lang')

    if not img_crop_by_lang and not recovered_crop_by_lang:
        return

    # 补检行单独成批识别，保证原有识别批次的宽度补齐和文本不受影响。
    batches = [
        (lang, need_ocr_by_lang[lang], img_crop_by_lang[lang], True)
        for lang in img_crop_by_lang
        if img_crop_by_lang[lang]
    ] + [
        (lang, recovered_ocr_by_lang[lang], recovered_crop_by_lang[lang], False)
        for lang in recovered_crop_by_lang
        if recovered_crop_by_lang[lang]
    ]

    for lang, item_list, img_crop_list, tqdm_enable in batches:
        ocr_model = atom_model_manager.get_atom_model(
            atom_model_name=AtomicModel.OCR,
            lang=lang,
            ocr_config=ocr_config,
        )

        def _recognize_batch(crops, use_tqdm):
            try:
                results = ocr_model.ocr(crops, det=False, tqdm_enable=use_tqdm)[0]
                if len(results) == len(crops):
                    return results
            except Exception as exc:
                logger.warning(f'OCR-rec batch failed, retry one by one: {exc}')
            results = []
            for img_crop in crops:
                try:
                    one_res = ocr_model.ocr([img_crop], det=False, tqdm_enable=False)[0]
                except Exception as one_exc:
                    logger.warning(f'skip failed OCR-rec crop: {one_exc}')
                    one_res = []
                results.append(one_res[0] if one_res else ("", 0.0))
            return results

        # GPU 模式：按批识别，固定识别 batch 避免重复 JIT 重编译
        device = ocr_config.get("Rec.device", "cpu")
        _orig_n = len(img_crop_list)
        ocr_res_list = []
        use_gpu_batch = (ocr_config.get("sycl_infer")
                         or "gpu" in device.lower() or "openvino" in device.lower())
        if use_gpu_batch:
            rec_batch_override = get_env_batch_size('RAPID_DOC_OCR_REC_BATCH_SIZE')
            GPU_BATCH = 128 if rec_batch_override is None else rec_batch_override
            rec_model = ocr_model.ocr_engine.text_rec
            if hasattr(rec_model, 'cfg') and hasattr(rec_model.cfg, 'rec_batch_num'):
                rec_model.cfg.rec_batch_num = min(GPU_BATCH, _orig_n)
            if hasattr(rec_model, 'rec_batch_num'):
                rec_model.rec_batch_num = min(GPU_BATCH, _orig_n)

            for start in range(0, _orig_n, GPU_BATCH):
                ocr_res_list.extend(_recognize_batch(
                    img_crop_list[start:start + GPU_BATCH], tqdm_enable))
        else:
            ocr_res_list = _recognize_batch(img_crop_list, tqdm_enable)

        assert len(ocr_res_list) == len(item_list)

        for item, (ocr_text, ocr_score) in zip(item_list, ocr_res_list):
            item['text'] = ocr_text
            item['score'] = float(f"{ocr_score:.3f}")

            if ocr_score < OcrConfidence.min_confidence:
                item['category_id'] = CategoryId.LowScoreText
            else:
                # 特殊字符过滤
                bbox = [item['poly'][0], item['poly'][1], item['poly'][4], item['poly'][5]]
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]

                special_texts = ['（204号', '（20', '（2', '（2号', '（20号', '号', '（204']
                if ocr_text in special_texts and ocr_score < 0.8 and width < height:
                    item['category_id'] = CategoryId.LowScoreText

# =================================== OCR-rec ===================================
def _detect_table_text(
        ocr_model,
        det_image: np.ndarray,
        mfd_res,
        retry_padding: int = 8,
        retry_short_side: int = 32,
):
    """Detect table text, retrying boundary-clipped thin crops with white padding."""
    det_res = ocr_model.ocr(det_image, mfd_res=mfd_res, rec=False)[0]
    if det_res is not None and len(det_res) > 0:
        return det_res

    height, width = det_image.shape[:2]
    padding = max(0, int(retry_padding))
    if padding == 0 or min(height, width) >= int(retry_short_side):
        return det_res

    padded_image = cv2.copyMakeBorder(
        det_image,
        padding, padding, padding, padding,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    # Formula regions are already masked in det_image. Omitting mfd_res here
    # avoids mixing original-image coordinates with the padded retry image.
    padded_res = ocr_model.ocr(padded_image, mfd_res=None, rec=False)[0]
    if padded_res is None or len(padded_res) == 0:
        return det_res

    restored = np.asarray(padded_res, dtype=np.float32).copy()
    restored[..., 0] = np.clip(restored[..., 0] - padding, 0, max(0, width - 1))
    restored[..., 1] = np.clip(restored[..., 1] - padding, 0, max(0, height - 1))
    logger.debug(
        f'table OCR-det recovered {len(restored)} box(es) with {padding}px edge padding '
        f'for image shape {det_image.shape}'
    )
    return restored.tolist()


def _recover_rotated_table_boxes(before, after, source_shape, angle):
    """Replace a merged line only when the old boxes align with nearby columns."""
    if not len(before) or not len(after):
        return after
    height, width = source_shape[:2]
    x, y = np.asarray(before, dtype=np.float32).transpose(2, 0, 1)
    if angle == "270":
        projected = np.stack((height - 1 - y, x), axis=-1)[:, [3, 0, 1, 2]]
    else:
        projected = np.stack((y, width - 1 - x), axis=-1)[:, [1, 2, 3, 0]]
    lo, hi = projected.min(axis=1), projected.max(axis=1)
    centers = (lo + hi) / 2
    sizes = hi - lo
    recovered = []
    for box in after:
        left, top = np.min(box, axis=0)
        right, bottom = np.max(box, axis=0)
        w, h = right - left, bottom - top
        if h <= 0 or w < 4 * h:
            recovered.append(box)
            continue
        overlap_y = np.minimum(hi[:, 1], bottom) - np.maximum(lo[:, 1], top)
        ids = np.flatnonzero(
            (centers[:, 0] >= left) & (centers[:, 0] <= right)
            & (overlap_y >= 0.65 * np.maximum(h, sizes[:, 1]))
            & (sizes[:, 0] > 0) & (sizes[:, 0] <= w / 2)
        )
        ids = ids[np.argsort(centers[ids, 0])]
        if (len(ids) < 3 or hi[ids[-1], 0] - lo[ids[0], 0] < 0.8 * w
                or np.any(np.diff(centers[ids, 0]) < 0.7 * np.maximum(sizes[ids[:-1], 0], sizes[ids[1:], 0]))):
            recovered.append(box)
            continue
        # Adjacent rows provide evidence that these are columns rather than
        # fragments of a sentence in a single merged cell.
        center_y = (top + bottom) / 2
        dy = np.abs(centers[:, 1] - center_y)
        peers = centers[(dy >= h) & (dy <= 4 * h), 0]
        aligned = np.any(
            np.abs(centers[ids, 0, None] - peers) <= 0.3 * sizes[ids, 0, None], axis=1,
        )
        if np.count_nonzero(aligned) >= 0.75 * len(ids):
            recovered.extend(projected[ids].tolist())
        else:
            recovered.append(box)
    return recovered


def _verify_table_direction(ocr_model, image, boxes, model_label):
    """Compare the same elongated text crops in both sideways directions."""
    candidates = []
    for box in boxes:
        points = np.asarray(box, dtype=np.float32)
        width = max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3]))
        height = max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2]))
        if width >= 2 and 1.4 * width <= height <= 10 * width:
            candidates.append((height / width, points))
    crops = [get_rotate_crop_image(image, points, rotate_ratio=1.4)
             for _, points in sorted(candidates, key=lambda item: item[0], reverse=True)[:8]]
    # get_rotate_crop_image rotates tall crops counterclockwise.
    crops = [crop for crop in crops if crop.shape[1] > crop.shape[0]]
    if len(crops) < 2:
        return "0"
    flipped = [cv2.rotate(crop, cv2.ROTATE_180) for crop in crops]
    try:
        results = ocr_model.ocr(crops + flipped, det=False)[0]
    except Exception as exc:
        logger.debug(f"Table orientation OCR verification skipped: {exc}")
        return "0"

    def evidence(result):
        text, score = result[:2]
        return score if sum(char.isalpha() for char in text) >= 2 else 0

    left_votes = right_votes = 0
    agreement = set()
    conflict = False
    for left, right in zip(results[:len(crops)], results[len(crops):]):
        lscore, rscore = evidence(left), evidence(right)
        left_votes += lscore >= .8 and lscore - rscore >= .2
        right_votes += rscore >= .8 and rscore - lscore >= .2
        # Compare the same pixels. A wrong orientation may change the text,
        # so corroborate the classifier with distinct, confident OCR results.
        preferred, opposite = (left, right) if model_label == "90" else (right, left)
        preferred_text = "".join(preferred[0].split())
        if sum(char.isalnum() for char in preferred_text) >= 3:
            if preferred[1] >= .95 and preferred[1] - opposite[1] >= .15:
                agreement.add(preferred_text)
        conflict |= (
            sum(char.isalnum() for char in opposite[0]) >= 3
            and opposite[1] >= .95 and opposite[1] - preferred[1] >= .15
        )
    if left_votes >= 2 and not right_votes:
        return "90"
    if right_votes >= 2 and not left_votes:
        return "270"
    if len(agreement) >= 3 and not conflict and not (right_votes if model_label == "90" else left_votes):
        return model_label
    return "0"


def _get_table_ocr_model(atom_model_manager, lang, ocr_config):
    config = copy.deepcopy(ocr_config) if ocr_config is not None else None
    if config is not None:
        config.pop("custom_model", None)
    return atom_model_manager.get_atom_model(
        atom_model_name=AtomicModel.OCR,
        det_db_box_thresh=0.5,
        det_db_unclip_ratio=1.6,
        lang=lang,
        ocr_config=config,
        enable_merge_det_boxes=False,
    )


def _probe_table_direction(table, page, scale, manager, ocr_model, table_config, masks,
                           *, image=None, uniform_det_size=None):
    """Shared direction probe; its boxes can be reused after formula inference."""
    if image is None:
        image = cv2.cvtColor(table['table_img'], cv2.COLOR_RGB2BGR)
    det_image = _apply_mask_boxes_to_image(image, masks) if masks else image
    # GPU 模式：表格检测图统一 pad 到全局最大尺寸 → 单一输入 shape → 一次 JIT
    if uniform_det_size is not None:
        tgt_h, tgt_w = uniform_det_size
        h, w = det_image.shape[:2]
        if h <= tgt_h and w <= tgt_w and (h < tgt_h or w < tgt_w):
            padded = np.ones((tgt_h, tgt_w, 3), dtype=np.uint8) * 255
            padded[:h, :w] = det_image
            det_image = padded
    boxes = _detect_table_text(
        ocr_model, det_image, masks,
        retry_padding=int(table_config.get('ocr_det_retry_padding', 8)),
        retry_short_side=int(table_config.get('ocr_det_retry_short_side', 32)),
    )
    label, angles = '0', []
    if page.get('rotate_label') not in ['90', '180', '270']:
        label, angles = txt_most_angle_extract_table(page, table, scale=scale)
    if not angles:
        model = manager.get_atom_model(atom_model_name=AtomicModel.ImgOrientationCls)
        label = model.predict(
            image, boxes, table_mode=True,
            verify_direction=lambda candidate: _verify_table_direction(ocr_model, image, boxes, candidate),
        )
    return boxes, label


def _table_html_blank_ratio(html_code: str) -> float:
    """Fraction of physical cells with no visible text."""
    if not html_code:
        return 1.0
    cells = re.findall(r"<(?:td|th)\b[^>]*>(.*?)</(?:td|th)>", html_code, flags=re.S | re.I)
    if not cells:
        return 1.0
    blank = sum(
        1 for cell in cells
        if not re.sub(r"<[^>]+>|&nbsp;|\s", "", cell)
    )
    return blank / len(cells)


def _visible_html_text(html_code: str) -> str:
    """Text content of an HTML fragment with tags and whitespace removed."""
    return re.sub(r"<[^>]+>|&nbsp;|\s", "", html_code or "")


def _page_text_in_bbox(page_dict: Dict, bbox) -> str:
    """Native text spans whose centre lies inside a table region."""
    return _visible_html_text("".join(
        text for _, text in _text_spans_in_bbox(page_dict, bbox)))


def _char_text_in_bbox(page_dict: Dict, bbox) -> str | None:
    chars = page_dict.get("chars") or ()
    if not chars:
        return None
    x0, y0, x1, y1 = (float(value) for value in bbox)
    text = []
    for char in chars:
        box = getattr(char.get("bbox"), "bbox", char.get("bbox"))
        if not box or len(box) < 4:
            continue
        try:
            left, top, right, bottom = (float(value) for value in box[:4])
        except (TypeError, ValueError):
            continue
        if x0 <= (left + right) / 2 <= x1 and y0 <= (top + bottom) / 2 <= y1:
            text.append(str(char.get("char") or ""))
    return re.sub(r"\s+", "", "".join(text))


def _text_spans_in_bbox(page_dict: Dict, bbox):
    """Return (bbox, text) for native spans centred inside a region."""
    x0, y0, x1, y1 = (float(value) for value in bbox)
    spans = []
    for block in page_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text") or ""
                if not text.strip():
                    continue
                span_bbox = getattr(span.get("bbox"), "bbox", span.get("bbox"))
                if not span_bbox or len(span_bbox) < 4:
                    continue
                box = [float(value) for value in span_bbox[:4]]
                cx = (box[0] + box[2]) / 2
                cy = (box[1] + box[3]) / 2
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    spans.append((box, text))
    return spans


def _native_vertical_text_fragment(page_dict: Dict, table_bbox):
    """Return the text when a table region is one narrow vertical text column.

    A cross-page table's first cell can continue onto the next page as an
    upright, one-character-per-line column at the page edge.  The layout model
    labels that strip as a table, native table recovery has no grid to recover,
    and the structure model clips the first/last glyphs.  The PDF text itself is
    exact, so emit it as text instead of as a table.
    """
    spans = _text_spans_in_bbox(page_dict, table_bbox)
    if len(spans) < 3:
        return None
    table_w = float(table_bbox[2]) - float(table_bbox[0])
    table_h = float(table_bbox[3]) - float(table_bbox[1])
    if table_w <= 0 or table_h <= 0:
        return None
    text_x0 = min(box[0] for box, _ in spans)
    text_y0 = min(box[1] for box, _ in spans)
    text_x1 = max(box[2] for box, _ in spans)
    text_y1 = max(box[3] for box, _ in spans)
    text_w = text_x1 - text_x0
    text_h = text_y1 - text_y0
    widths = [box[2] - box[0] for box, _ in spans]
    heights = [box[3] - box[1] for box, _ in spans]
    # A vertical column is narrow, spans most of the region's height, and its
    # glyph boxes are at least as tall as they are wide.
    if text_w > 0.1 * table_w or text_h < 0.5 * table_h:
        return None
    if float(np.median(widths)) >= 2.0 * float(np.median(heights)):
        return None
    return _visible_html_text("".join(text for _, text in spans))


def _native_vertical_text_column(page_dict: Dict, table_bbox):
    """Return a narrow, tall text column even when its lines hold several glyphs.

    Wrapped continuation text extracts as multi-character horizontal runs, so
    its individual boxes are wider than they are tall - the shape
    ``_native_vertical_text_fragment`` rejects.  The aggregate column geometry
    still identifies it.  Used only after the structure model has produced a
    lossy result; the early native route keeps the stricter one-glyph rule so
    ordinary tables are never pre-empted.
    """
    spans = _text_spans_in_bbox(page_dict, table_bbox)
    if len(spans) < 5:
        return None
    table_w = float(table_bbox[2]) - float(table_bbox[0])
    table_h = float(table_bbox[3]) - float(table_bbox[1])
    if table_w <= 0 or table_h <= 0:
        return None
    text_w = max(box[2] for box, _ in spans) - min(box[0] for box, _ in spans)
    text_h = max(box[3] for box, _ in spans) - min(box[1] for box, _ in spans)
    heights = [box[3] - box[1] for box, _ in spans]
    median_height = float(np.median(heights))
    if text_w > 0.15 * table_w or text_h < 0.5 * table_h:
        return None
    if median_height > 0 and text_h < 5.0 * median_height:
        return None
    # Keep the PDF stream order: small glyphs (a superscript "2", a bracketed
    # number) sit on a slightly different baseline, so re-sorting by the top
    # edge would split "2、" into "、2".  The stream is already top-to-bottom.
    return _visible_html_text("".join(text for _, text in spans))


_COVERAGE_NORMALISE = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\uff0d": "-",
    "\u200b": None, "\ufeff": None,
})


def _coverage_text(text: str) -> str:
    """Normalise typographic quotes/dashes before comparing character sets.

    The native table HTML uses ASCII quotes where the PDF text carries the
    typographic form, so a byte-for-byte multiset comparison reports a loss
    that is not one.  Both sides are normalised; nothing is discarded except
    zero-width markers.
    """
    return (text or "").translate(_COVERAGE_NORMALISE)


def _native_table_text_coverage(page_dict: Dict, table_bbox, html_code: str,
                                char_level: bool = False):
    """Fraction of the table region's native characters the HTML preserves.

    A cross-page continuation table can legitimately have one dense cell and
    many empty ones.  The blank-cell ratio then rejects a complete native
    parse and sends the table to a structure model, which cannot recover the
    narrow vertical text and emits a mostly-empty grid.  Multiset character
    coverage separates "the native parse kept the text" (accept) from "the
    native parse lost it" (fall back).
    """
    char_text = _char_text_in_bbox(page_dict, table_bbox) if char_level else None
    source_text = _coverage_text(
        char_text if char_text is not None else _page_text_in_bbox(page_dict, table_bbox))
    if len(source_text) < 4:
        return None
    parsed_text = _coverage_text(_visible_html_text(html_code))
    if char_level:
        source_text = re.sub(r"\s+", "", source_text)
        parsed_text = re.sub(r"\s+", "", parsed_text)
        if len(source_text) < 4:
            return None
    source = Counter(source_text)
    parsed = Counter(parsed_text)
    matched = sum(min(count, parsed[char]) for char, count in source.items())
    return matched / len(source_text)


_SIGNED_NUMBER_RE = re.compile(r"(?<![-−－])[-−－]\s*\d[\d,]*(?:\.\d+)?")


def _signed_numbers(text: str) -> set:
    """Signed numeric tokens, with the various PDF minus glyphs normalised."""
    return {
        re.sub(r"\s+", "", match).replace("−", "-").replace("－", "-")
        for match in _SIGNED_NUMBER_RE.findall(text)
    }


def _native_table_lost_signed_number(page_dict: Dict, table_bbox, html_code: str) -> bool:
    """True when the native HTML drops the sign of a source negative number.

    A minus glyph is often only 0.3 pt tall.  The native cell builder's
    thin-glyph filter can discard it while keeping the digits, which turns a
    negative balance into a positive one.  Character coverage cannot see that
    (the sign is still in the region text but may be in another cell), so a
    sparse native table is only trusted when its signed numbers survive.
    """
    source_signed = _signed_numbers(_page_text_in_bbox(page_dict, table_bbox))
    if not source_signed:
        return False
    parsed_signed = _signed_numbers(_visible_html_text(html_code))
    return bool(source_signed - parsed_signed)


def _native_text_runs(page_dict: Dict, table_bbox):
    """Split the region's native characters into visual lines and runs.

    A run is a maximal set of glyphs on one baseline without a horizontal
    gap wider than half a glyph.  Columns in a borderless table are separated
    by gaps of that size, while glyphs inside one cell touch, so the runs
    approximate cells without needing vertical rules.
    """
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    items = []
    for char in page_dict.get("chars") or ():
        char_bbox = getattr(char.get("bbox"), "bbox", char.get("bbox"))
        text = str(char.get("char") or "")
        if not char_bbox or len(char_bbox) < 4 or not text or text in ("\r", "\n"):
            continue
        left, top, right, bottom = (float(value) for value in char_bbox[:4])
        if right - left <= 0.1 and text.isspace():
            continue
        cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            items.append((top, left, right, bottom, text))
    if not items:
        return [], 1.0
    widths = [item[2] - item[1] for item in items if item[2] > item[1]]
    heights = [item[3] - item[0] for item in items if item[3] > item[0]]
    median_width = float(np.median(widths)) if widths else 1.0
    median_height = float(np.median(heights)) if heights else 1.0
    items.sort(key=lambda item: (item[0], item[1]))
    lines = []
    for item in items:
        center_y = (item[0] + item[3]) / 2.0
        if lines and abs(center_y - lines[-1][0]) <= 0.6 * median_height:
            lines[-1][1].append(item)
        else:
            lines.append([center_y, [item]])
    split_gap = max(0.5 * median_width, 1.5)
    runs = []
    for center_y, line_items in lines:
        line_items.sort(key=lambda item: item[1])
        current = [line_items[0]]
        for item in line_items[1:]:
            if item[1] - current[-1][2] <= split_gap:
                current.append(item)
            else:
                runs.append((center_y, current[0][1], current[-1][2],
                             "".join(entry[4] for entry in current)))
                current = [item]
        runs.append((center_y, current[0][1], current[-1][2],
                     "".join(entry[4] for entry in current)))
    return runs, median_height


def _native_table_rule_centers(page_dict: Dict, table_bbox):
    """Y centres of the horizontal rules that can delimit logical table rows."""
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    table_w = x1 - x0
    if table_w <= 0:
        return []
    centers = []
    table_page = page_dict.get("_docvortex_table_page")
    if table_page is not None:
        for rule in getattr(table_page, "drawing_lines", ()) or ():
            rule_bbox = getattr(rule, "bbox", None)
            if not rule_bbox or len(rule_bbox) < 4:
                continue
            orientation = getattr(rule, "orientation", None)
            rule_w = float(rule_bbox[2]) - float(rule_bbox[0])
            rule_h = float(rule_bbox[3]) - float(rule_bbox[1])
            if orientation == "vertical" or rule_h > rule_w:
                continue
            if rule_w < 0.6 * table_w:
                continue
            center = (float(rule_bbox[1]) + float(rule_bbox[3])) / 2.0
            if y0 - 5.0 <= center <= y1 + 5.0:
                centers.append(center)
    else:
        for line in page_dict.get("vector_lines") or ():
            try:
                x_start, y_start = float(line["x1"]), float(line["y1"])
                x_end, y_end = float(line["x2"]), float(line["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(y_start - y_end) > 1.0 or abs(x_end - x_start) < 0.6 * table_w:
                continue
            center = (y_start + y_end) / 2.0
            if y0 - 5.0 <= center <= y1 + 5.0:
                centers.append(center)
    return sorted({round(center, 2) for center in centers})


def _runs_to_cells(runs):
    """Group one logical row's runs into cells by horizontal overlap."""
    run_count = len(runs)
    parent = list(range(run_count))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parent[first] = second

    for i in range(run_count):
        for j in range(i + 1, run_count):
            left = max(runs[i][1], runs[j][1])
            right = min(runs[i][2], runs[j][2])
            smaller = min(runs[i][2] - runs[i][1], runs[j][2] - runs[j][1])
            if smaller > 0 and (right - left) / smaller >= 0.30:
                union(i, j)

    groups = {}
    for index in range(run_count):
        groups.setdefault(find(index), []).append(index)
    cells = []
    for members in groups.values():
        ordered = sorted((runs[index] for index in members),
                         key=lambda item: (item[0], item[1]))
        text = "".join(item[3] for item in ordered).strip()
        cells.append([min(item[1] for item in ordered),
                      max(item[2] for item in ordered), text])
    cells.sort(key=lambda cell: cell[0])
    return cells


def _cluster_cell_columns(bands, table_width):
    """Infer leaf column ranges from the populated cells of the data rows."""
    ranges = []
    for cells in bands:
        if len(cells) < 2:
            continue
        for left, right, text in cells:
            if text and right > left and (right - left) < 0.6 * table_width:
                ranges.append((left, right))
    if not ranges:
        return []
    parent = list(range(len(ranges)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parent[first] = second

    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            left = max(ranges[i][0], ranges[j][0])
            right = min(ranges[i][1], ranges[j][1])
            smaller = min(ranges[i][1] - ranges[i][0], ranges[j][1] - ranges[j][0])
            if smaller > 0 and (right - left) / smaller >= 0.5:
                union(i, j)
    columns = {}
    for index in range(len(ranges)):
        columns.setdefault(find(index), []).append(ranges[index])
    tracks = []
    for members in columns.values():
        tracks.append((min(item[0] for item in members),
                       max(item[1] for item in members)))
    tracks.sort(key=lambda track: (track[0], track[1]))
    return tracks


def _native_text_grid_html(page_dict: Dict, table_bbox, rules=None, row_cuts=None, runs=None):
    """Rebuild a borderless table from its native text and horizontal rules.

    A financial table often has row rules but no vertical separators.  The
    layout model still finds the region, but DocVortex has no column tracks to
    recover and the structure model merges adjacent narrow columns, so the
    HTML loses the cell structure.  The PDF text is exact: rows are the bands
    between the horizontal rules, and within a row the glyph runs separated by
    a visible gap are the cells.  Returns ``None`` unless at least two columns
    can be inferred.
    """
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    table_w = x1 - x0
    if table_w <= 0:
        return None
    if runs is None:
        runs, _median_height = _native_text_runs(page_dict, table_bbox)
    if not runs:
        return None
    rule_centers = _native_table_rule_centers(page_dict, table_bbox) if rules is None else sorted({
        round((float(rule[1]) + float(rule[3])) / 2.0, 2) for rule in rules
    })
    cuts = sorted({round(y0, 2), *rule_centers, *(row_cuts or ()), round(y1, 2)})
    bands = []
    for top, bottom in zip(cuts, cuts[1:]):
        if bottom <= top:
            continue
        band_runs = [run for run in runs if top <= run[0] < bottom]
        if not band_runs:
            continue
        bands.append(_runs_to_cells(band_runs))
    if not bands:
        return None
    columns = _cluster_cell_columns(bands, table_w)
    if len(columns) < 2:
        return None

    def column_for(cell):
        left, right = cell[0], cell[1]
        best = None
        best_overlap = 0.0
        for index, (track_left, track_right) in enumerate(columns):
            overlap = min(right, track_right) - max(left, track_left)
            if overlap > best_overlap:
                best, best_overlap = index, overlap
        if best is not None:
            return best
        center = (left + right) / 2.0
        return min(range(len(columns)),
                   key=lambda index: abs(center - (columns[index][0] + columns[index][1]) / 2.0))

    column_count = len(columns)
    rows = []
    for cells in bands:
        populated = [cell for cell in cells if cell[2]]
        if len(populated) == 1:
            rows.append([(populated[0][2], column_count)])
            continue
        row = [""] * column_count
        for cell in populated:
            index = column_for(cell)
            row[index] = (row[index] + cell[2]) if row[index] else cell[2]
        rows.append([(text, 1) for text in row])
    if sum(1 for row in rows if row) < 1:
        return None
    html_rows = []
    for row in rows:
        cells = []
        for text, colspan in row:
            span = f' colspan="{colspan}"' if colspan > 1 else ""
            cells.append(f"<td{span}>{escape(text)}</td>")
        html_rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>"


def _table_html_cell_count(html_code: str) -> int:
    return len(re.findall(r"<(?:td|th)\b", html_code or "", flags=re.I))


def _table_html_grid_shape(html_code: str):
    """(row count, widest row's column span) of an HTML table fragment."""
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", html_code or "", flags=re.S | re.I)
    width = 0
    for row in rows:
        columns = 0
        for attrs in re.findall(r"<t[dh]\b([^>]*)>", row, flags=re.I):
            span = re.search(r'colspan\s*=\s*"?\s*(\d+)', attrs, flags=re.I)
            columns += int(span.group(1)) if span else 1
        width = max(width, columns)
    return len(rows), width


def _native_text_grid_repair(table_res_dict: Dict, model_html: str) -> str | None:
    """Replace a collapsed or lossy model table with the native text grid.

    Only used when the native route already had this page's text primitives
    and the model output either collapsed the region into a single cell or
    dropped characters.  A model table that preserves the region's text is
    left untouched, so ordinary tables keep their current output.
    """
    page_dict = table_res_dict.get('_page_dict')
    table_bbox = table_res_dict.get('_table_bbox')
    if page_dict is None or table_bbox is None:
        return None
    if '_docvortex_table_page' not in page_dict:
        return None
    grid_html = _native_text_grid_html(page_dict, table_bbox)
    if not grid_html:
        return None
    grid_coverage = _native_table_text_coverage(page_dict, table_bbox, grid_html)
    if grid_coverage is None or grid_coverage < 0.99:
        return None
    if _native_table_lost_signed_number(page_dict, table_bbox, grid_html):
        return None
    model_coverage = _native_table_text_coverage(page_dict, table_bbox, model_html)
    model_cells = _table_html_cell_count(model_html)
    model_blank = _table_html_blank_ratio(model_html)
    grid_rows, grid_cols = _table_html_grid_shape(grid_html)
    # A collapsed region is always worth rebuilding.  A lossy, mostly-empty
    # model output is only rebuilt when the native text also forms a real grid
    # (several rows and columns) - a small or multi-column fragment can be
    # reassembled incorrectly, and those pages are already served well.
    collapsed = model_cells <= 1 and grid_rows * grid_cols >= 2
    dense_rebuild = (
        model_coverage is not None and model_coverage < 0.95
        and model_blank > 0.6 and grid_rows >= 5 and grid_cols >= 5)
    if collapsed or dense_rebuild:
        logger.info(
            f'native text grid replaces model table bbox={tuple(round(float(v), 1) for v in table_bbox)} '
            f'({model_cells} cells, coverage '
            f'{model_coverage if model_coverage is None else round(model_coverage, 3)}, '
            f'blank {round(model_blank, 3)}, grid {grid_rows}x{grid_cols})')
        return grid_html
    return None


def _native_vertical_text_repair(table_res_dict: Dict, model_html: str) -> str | None:
    """Replace a lossy model table with its native vertical text column.

    Continuation pages of a cross-page table carry one wrapped paragraph in a
    narrow grid column.  The structure model keeps only a few clipped glyphs
    (coverage below 5 % on the reported pages), so emitting the exact PDF text
    preserves the paragraph.  A model table that kept the region's text is
    left untouched.
    """
    page_dict = table_res_dict.get('_page_dict')
    table_bbox = table_res_dict.get('_table_bbox')
    if page_dict is None or table_bbox is None:
        return None
    text = _native_vertical_text_column(page_dict, table_bbox)
    if not text:
        return None
    model_coverage = _native_table_text_coverage(page_dict, table_bbox, model_html)
    if model_coverage is not None and model_coverage >= 0.5:
        return None
    logger.info(
        f'native vertical text replaces model table '
        f'bbox={tuple(round(float(v), 1) for v in table_bbox)} '
        f'(coverage {model_coverage if model_coverage is None else round(model_coverage, 3)})')
    return f"<table><tbody><tr><td>{escape(text)}</td></tr></tbody></table>"


def _native_vertical_text_evidence(page_dict: Dict, table_bbox) -> bool:
    runs, median_height = _native_text_runs(page_dict, table_bbox)
    if not runs or median_height <= 0:
        return False
    table_h = float(table_bbox[3]) - float(table_bbox[1])
    if table_h < 8.0 * median_height:
        return False
    short = [run for run in runs if len(run[3]) <= 3
             and (run[2] - run[1]) <= 4.0 * median_height]
    if len(short) < 5:
        return False
    clusters = []
    for center in sorted((run[1] + run[2]) / 2.0 for run in short):
        if clusters and center - clusters[-1][-1] <= 1.2 * median_height:
            clusters[-1].append(center)
        else:
            clusters.append([center])
    tall = [cluster for cluster in clusters if len(cluster) >= 4]
    return bool(tall) and sum(len(cluster) for cluster in tall) >= 0.3 * len(runs)


def _native_vertical_row_cuts(runs, table_bbox, median_height):
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    table_w = x1 - x0
    if table_w <= 0 or median_height <= 0 or not runs:
        return []
    by_y = defaultdict(list)
    for center_y, left, right, _text in runs:
        by_y[round(center_y, 1)].append((left, right))
    wide = []
    for center_y, items in by_y.items():
        span = max(item[1] for item in items) - min(item[0] for item in items)
        if len(items) >= 3 and span >= 0.5 * table_w:
            wide.append(center_y)
    if not wide:
        return []
    wide.sort()
    groups = [[wide[0]]]
    for center_y in wide[1:]:
        if center_y - groups[-1][-1] <= 2.2 * median_height:
            groups[-1].append(center_y)
        else:
            groups.append([center_y])
    cuts = []
    for group in groups:
        top = min(group) - 0.6 * median_height
        bottom = max(group) + 0.6 * median_height
        if top > y0 + median_height and bottom < y1 - median_height:
            cuts.append(round(top, 2))
    return cuts


def _native_merge_vertical_runs(runs, median_height):
    merged = []
    for center_y, left, right, text in sorted(runs, key=lambda run: (run[1], run[0])):
        center_x = (left + right) / 2.0
        for item in merged:
            if (abs(center_x - item[3]) <= 0.8 * median_height
                    and center_y - item[5] <= 2.5 * median_height):
                item[0] = min(item[0], center_y)
                item[1] = min(item[1], left)
                item[2] = max(item[2], right)
                item[4] += text
                item[5] = center_y
                break
        else:
            merged.append([center_y, left, right, center_x, text, center_y])
    return [(item[0], item[1], item[2], item[4]) for item in merged]


def _native_vertical_text_table(page_dict: Dict, table_bbox):
    if not _native_vertical_text_evidence(page_dict, table_bbox):
        return None
    runs, median_height = _native_text_runs(page_dict, table_bbox)
    merged = _native_merge_vertical_runs(runs, median_height)
    cuts = _native_vertical_row_cuts(merged, table_bbox, median_height)
    return _native_text_grid_html(page_dict, table_bbox, rules=[], row_cuts=cuts,
                                  runs=merged)


def _native_vertical_table_repair(table_res_dict: Dict, model_html: str) -> str | None:
    page_dict = table_res_dict.get('_page_dict')
    table_bbox = table_res_dict.get('_table_bbox')
    if page_dict is None or table_bbox is None:
        return None
    model_coverage = _native_table_text_coverage(page_dict, table_bbox, model_html)
    if model_coverage is None or model_coverage >= 0.65:
        return None
    if _table_html_blank_ratio(model_html) <= 0.4:
        return None
    grid_html = _native_vertical_text_table(page_dict, table_bbox)
    if not grid_html:
        return None
    grid_coverage = _native_table_text_coverage(
        page_dict, table_bbox, grid_html, char_level=True)
    if grid_coverage is None or grid_coverage < 0.95:
        return None
    if _native_table_lost_signed_number(page_dict, table_bbox, grid_html):
        return None
    rows, cols = _table_html_grid_shape(grid_html)
    if rows < 1 or cols < 2:
        return None
    logger.info(
        f'native vertical text table replaces model table '
        f'bbox={tuple(round(float(v), 1) for v in table_bbox)} '
        f'(coverage {round(model_coverage, 3)} -> {round(grid_coverage, 3)}, '
        f'blank {round(_table_html_blank_ratio(model_html), 3)}, grid {rows}x{cols})')
    return grid_html


def _native_rule_cuts(page_dict: Dict, table_bbox):
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    table_w = x1 - x0
    table_h = y1 - y0
    if table_w <= 0 or table_h <= 0:
        return [], []
    horizontal = []
    vertical = []
    table_page = page_dict.get('_docvortex_table_page')
    if table_page is not None:
        for rule in getattr(table_page, 'drawing_lines', ()) or ():
            box = getattr(rule, 'bbox', None)
            if not box or len(box) < 4:
                continue
            left, top, right, bottom = (float(value) for value in box[:4])
            orientation = getattr(rule, 'orientation', None)
            if orientation == 'vertical' or (bottom - top) > (right - left):
                center = (left + right) / 2.0
                if (bottom - top) >= 0.5 * table_h and x0 <= center <= x1:
                    vertical.append(center)
            else:
                center = (top + bottom) / 2.0
                if (right - left) >= 0.6 * table_w and y0 <= center <= y1:
                    horizontal.append(center)
    else:
        for line in page_dict.get('vector_lines') or ():
            try:
                xa, ya = float(line['x1']), float(line['y1'])
                xb, yb = float(line['x2']), float(line['y2'])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(ya - yb) <= 1.0:
                center = (ya + yb) / 2.0
                if abs(xb - xa) >= 0.6 * table_w and y0 <= center <= y1:
                    horizontal.append(center)
            elif abs(xa - xb) <= 1.0:
                center = (xa + xb) / 2.0
                if abs(yb - ya) >= 0.5 * table_h and x0 <= center <= x1:
                    vertical.append(center)
    return (sorted({round(value, 2) for value in horizontal}),
            sorted({round(value, 2) for value in vertical}))


def _native_line_grid_html(page_dict: Dict, table_bbox) -> str | None:
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    chars = [char for char in page_dict.get('chars') or ()
             if str(char.get('char') or '').strip()]
    if not chars:
        return None
    horizontal, vertical = _native_rule_cuts(page_dict, table_bbox)
    xs = sorted({round(x0, 2), *vertical, round(x1, 2)})
    ys = sorted({round(y0, 2), *horizontal, round(y1, 2)})
    if len(xs) < 2 or len(ys) < 2:
        return None
    heights = sorted(float(char['bbox'][3]) - float(char['bbox'][1])
                     for char in chars)
    median_height = heights[len(heights) // 2]
    if median_height <= 0:
        return None
    rows = []
    for j in range(len(ys) - 1):
        cells = []
        for i in range(len(xs) - 1):
            cell_chars = []
            for char in chars:
                box = char['bbox']
                cx = (float(box[0]) + float(box[2])) / 2.0
                cy = (float(box[1]) + float(box[3])) / 2.0
                if xs[i] <= cx < xs[i + 1] and ys[j] <= cy < ys[j + 1]:
                    cell_chars.append(char)
            lines = []
            for char in sorted(cell_chars, key=lambda value:
                               (float(value['bbox'][1]) + float(value['bbox'][3])) / 2.0):
                cy = (float(char['bbox'][1]) + float(char['bbox'][3])) / 2.0
                if lines and abs(cy - lines[-1][0]) <= 0.6 * median_height:
                    lines[-1][1].append(char)
                else:
                    lines.append((cy, [char]))
            text = ''.join(
                str(char.get('char') or '')
                for _cy, line in lines
                for char in sorted(line, key=lambda value: float(value['bbox'][0])))
            cells.append(text)
        rows.append(cells)
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return None
    columns = [index for index in range(len(rows[0]))
               if any(row[index].strip() for row in rows)]
    if not columns:
        return None
    rows = [[row[index] for index in columns] for row in rows]
    return "<table>" + "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows) + "</table>"


def _html_nonempty_cell_texts(html_code: str):
    cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", html_code or "",
                       flags=re.S | re.I)
    texts = [_visible_html_text(cell) for cell in cells]
    return [text for text in texts if text]


def _native_line_grid_repair(table_res_dict: Dict, model_html: str) -> str | None:
    page_dict = table_res_dict.get('_page_dict')
    table_bbox = table_res_dict.get('_table_bbox')
    if page_dict is None or table_bbox is None:
        return None
    model_coverage = _native_table_text_coverage(page_dict, table_bbox, model_html)
    if model_coverage is None or model_coverage >= 0.85:
        return None
    if _table_html_blank_ratio(model_html) <= 0.4:
        return None
    grid_html = _native_line_grid_html(page_dict, table_bbox)
    if not grid_html:
        return None
    grid_coverage = _native_table_text_coverage(
        page_dict, table_bbox, grid_html, char_level=True)
    if grid_coverage is None or grid_coverage < 0.95:
        return None
    if _native_table_lost_signed_number(page_dict, table_bbox, grid_html):
        return None
    model_text_len = len(_visible_html_text(model_html))
    grid_text_len = len(_visible_html_text(grid_html))
    if grid_text_len < model_text_len:
        return None
    model_cells = _html_nonempty_cell_texts(model_html)
    grid_cells = _html_nonempty_cell_texts(grid_html)
    if not grid_cells:
        return None
    if len(grid_cells) < len(model_cells):
        lengths = sorted(len(text) for text in model_cells)
        median_len = lengths[len(lengths) // 2] if lengths else 0
        if not (len(grid_cells) == 1 and median_len <= 2):
            return None
    grid_rows, grid_cols = _table_html_grid_shape(grid_html)
    logger.info(
        f'native rule grid replaces model table '
        f'bbox={tuple(round(float(v), 1) for v in table_bbox)} '
        f'(coverage {round(model_coverage, 3)} -> {round(grid_coverage, 3)}, '
        f'blank {round(_table_html_blank_ratio(model_html), 3)}, grid {grid_rows}x{grid_cols})')
    return grid_html


def _native_paragraph_text(page_dict: Dict, table_bbox) -> str | None:
    text = _page_text_in_bbox(page_dict, table_bbox)
    if len(text) < 200:
        return None
    if sum(text.count(mark) for mark in "。；，、") < 6:
        return None
    if _native_vertical_text_evidence(page_dict, table_bbox):
        return None
    x0, _y0, x1, _y1 = (float(value) for value in table_bbox)
    table_w = x1 - x0
    if table_w <= 0:
        return None
    runs, _median_height = _native_text_runs(page_dict, table_bbox)
    if len(runs) < 4:
        return None
    wide = sum(1 for run in runs if (run[2] - run[1]) >= 0.5 * table_w)
    if wide < max(3, int(0.6 * len(runs))):
        return None
    return text


def _native_shallow_grid_repair(table_res_dict: Dict, model_html: str) -> str | None:
    page_dict = table_res_dict.get('_page_dict')
    table_bbox = table_res_dict.get('_table_bbox')
    if page_dict is None or table_bbox is None:
        return None
    model_coverage = _native_table_text_coverage(page_dict, table_bbox, model_html)
    if model_coverage is None or model_coverage >= 0.95:
        return None
    if _table_html_blank_ratio(model_html) <= 0.6:
        return None
    grid_html = _native_text_grid_html(page_dict, table_bbox)
    if not grid_html:
        return None
    grid_coverage = _native_table_text_coverage(
        page_dict, table_bbox, grid_html, char_level=True)
    if grid_coverage is None or grid_coverage < 0.95:
        return None
    if _native_table_lost_signed_number(page_dict, table_bbox, grid_html):
        return None
    grid_rows, grid_cols = _table_html_grid_shape(grid_html)
    if grid_rows > 2 or grid_cols < 3:
        return None
    logger.info(
        f'native shallow grid replaces model table '
        f'bbox={tuple(round(float(v), 1) for v in table_bbox)} '
        f'(coverage {round(model_coverage, 3)} -> {round(grid_coverage, 3)}, '
        f'blank {round(_table_html_blank_ratio(model_html), 3)}, grid {grid_rows}x{grid_cols})')
    return grid_html


def _native_row_start_cuts(runs, table_bbox, median_height):
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    table_w = x1 - x0
    if table_w <= 0 or median_height <= 0 or not runs:
        return []
    left = min(run[1] for run in runs)
    starts = sorted({round(run[0], 1) for run in runs
                     if run[1] <= left + 2.0 * median_height})
    keep = []
    for start in starts:
        same_line = [run for run in runs
                     if abs(run[0] - start) <= 0.6 * median_height]
        if any(run[1] >= left + 0.2 * table_w for run in same_line):
            keep.append(start)
    if len(keep) < 3:
        return []
    cuts = [y0]
    cuts.extend(start - 0.6 * median_height for start in keep
                if y0 + median_height < start < y1 - median_height)
    cuts.append(y1)
    return sorted({round(cut, 2) for cut in cuts})


def _native_row_anchor_cuts(runs, table_bbox, median_height):
    x0, y0, x1, y1 = (float(value) for value in table_bbox)
    table_w = x1 - x0
    if table_w <= 0 or median_height <= 0 or not runs:
        return []
    anchors = []
    for center in sorted({round(run[0], 1) for run in runs}):
        same_line = [run for run in runs if abs(run[0] - center) <= 1.0]
        right = [run for run in same_line if run[1] >= x0 + 0.25 * table_w]
        if len(right) >= 2:
            anchors.append(center)
    if len(anchors) < 2:
        return []
    groups = []
    for center in anchors:
        if groups and center - groups[-1][-1] <= 0.8 * median_height:
            groups[-1].append(center)
        else:
            groups.append([center])
    centers = [sum(group) / len(group) for group in groups]
    if len(centers) < 2:
        return []
    cuts = [y0]
    cuts.extend((left + right) / 2.0 for left, right in zip(centers, centers[1:]))
    cuts.append(y1)
    return sorted({round(cut, 2) for cut in cuts if y0 <= cut <= y1})


def _native_row_start_grid_repair(table_res_dict: Dict, model_html: str) -> str | None:
    page_dict = table_res_dict.get('_page_dict')
    table_bbox = table_res_dict.get('_table_bbox')
    if page_dict is None or table_bbox is None:
        return None
    model_coverage = _native_table_text_coverage(page_dict, table_bbox, model_html)
    if model_coverage is None or model_coverage >= 0.85:
        return None
    if _table_html_blank_ratio(model_html) <= 0.15:
        return None
    runs, median_height = _native_text_runs(page_dict, table_bbox)
    if len(runs) < 8:
        return None
    candidates = []
    for cuts in (_native_row_start_cuts(runs, table_bbox, median_height),
                 _native_row_anchor_cuts(runs, table_bbox, median_height)):
        if len(cuts) < 4:
            continue
        candidate = _native_text_grid_html(page_dict, table_bbox, rules=[],
                                           row_cuts=cuts, runs=runs)
        if candidate:
            candidates.append(candidate)
    if not candidates:
        return None
    grid_html = max(candidates, key=lambda value: _table_html_grid_shape(value)[0])
    grid_coverage = _native_table_text_coverage(
        page_dict, table_bbox, grid_html, char_level=True)
    if grid_coverage is None or grid_coverage < 0.95:
        return None
    if _native_table_lost_signed_number(page_dict, table_bbox, grid_html):
        return None
    grid_rows, grid_cols = _table_html_grid_shape(grid_html)
    if grid_rows < 3 or grid_cols < 3:
        return None
    model_text_len = len(_visible_html_text(model_html))
    grid_text_len = len(_visible_html_text(grid_html))
    if grid_text_len < 1.05 * max(1, model_text_len):
        return None
    logger.info(
        f'native row-start grid replaces model table '
        f'bbox={tuple(round(float(v), 1) for v in table_bbox)} '
        f'(coverage {round(model_coverage, 3)} -> {round(grid_coverage, 3)}, '
        f'blank {round(_table_html_blank_ratio(model_html), 3)}, grid {grid_rows}x{grid_cols})')
    return grid_html


def _native_paragraph_repair(table_res_dict: Dict, model_html: str) -> str | None:
    page_dict = table_res_dict.get('_page_dict')
    table_bbox = table_res_dict.get('_table_bbox')
    if page_dict is None or table_bbox is None:
        return None
    text = _native_paragraph_text(page_dict, table_bbox)
    if text is None:
        return None
    model_coverage = _native_table_text_coverage(page_dict, table_bbox, model_html)
    if model_coverage is None:
        return None
    blank = _table_html_blank_ratio(model_html)
    rows, cols = _table_html_grid_shape(model_html)
    model_text = _visible_html_text(model_html)
    sparse = model_coverage < 0.3 and blank > 0.8
    wide_grid = rows <= 2 and cols >= 5 and model_coverage < 0.65 and blank > 0.6
    reordered_grid = (rows <= 2 and cols >= 3
                      and difflib.SequenceMatcher(None, text, model_text).ratio() < 0.85)
    if not (sparse or wide_grid or reordered_grid):
        return None
    if _native_table_lost_signed_number(page_dict, table_bbox, text):
        return None
    return f"<table><tbody><tr><td>{escape(text)}</td></tr></tbody></table>"


def _count_uncovered_text_boxes(det_res, ocr_result, min_overlap: float = 0.3):
    """Count detected text boxes that native PDF text extraction did not cover.

    Native extraction can miss low-contrast text (for example gray signature
    titles that are still visible in the table crop). When a material share of
    detected boxes has no native text, OCR recognition is more complete.
    """
    if not det_res:
        return 0, 0
    native_boxes = []
    if ocr_result and len(ocr_result) > 0:
        for item in ocr_result[0]:
            pts = np.asarray(item, dtype=np.float32).reshape(-1, 2)
            if pts.size == 0:
                continue
            native_boxes.append((
                float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()),
            ))
    missing = 0
    for box in det_res:
        pts = np.asarray(box, dtype=np.float32).reshape(-1, 2)
        if pts.size == 0:
            continue
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        area = max(1.0, (x1 - x0) * (y1 - y0))
        covered = False
        for nx0, ny0, nx1, ny1 in native_boxes:
            iw = max(0.0, min(x1, nx1) - max(x0, nx0))
            ih = max(0.0, min(y1, ny1) - max(y0, ny0))
            if iw * ih / area >= min_overlap:
                covered = True
                break
            cx, cy = (nx0 + nx1) / 2, (ny0 + ny1) / 2
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                covered = True
                break
        if not covered:
            missing += 1
    return missing, len(det_res)


def _prepare_table_data(
        table_res_dict: Dict,
        page_dict: Dict,
        scale: float,
        atom_model_manager: AtomModelSingleton,
        table_config,
        ocr_config,
        skip_table_rec: bool = False,
        uniform_det_size: Tuple[int, int] = None,
        precomputed_table_class: tuple = None,
):
    """处理单个表格"""
    # 表格配置
    table_force_ocr = table_config.get("force_ocr", False)
    skip_text_in_image = table_config.get("skip_text_in_image", True)
    ocr_rule_candidate = use_docvortex_ocr_table_rules(table_config)
    table_use_word_box = table_config.get("use_word_box", False)
    table_formula_enable = table_config.get("table_formula_enable", True)
    table_image_enable = table_config.get("table_image_enable", True)
    table_extract_original_image = table_config.get("extract_original_image", False)
    use_rule_table = table_config.get("use_rule_table", True)
    rule_table_engine = table_config.get("rule_table_engine", "docvortex")
    rule_table_score_threshold = float(table_config.get("rule_table_score_threshold", 0.90))
    ocr_det_retry_padding = int(table_config.get("ocr_det_retry_padding", 8))
    ocr_det_retry_short_side = int(table_config.get("ocr_det_retry_short_side", 32))


    _lang = table_res_dict['lang']
    useful_list = table_res_dict['useful_list']

    adjusted_mfdetrec_res = None
    if table_formula_enable:
        adjusted_mfdetrec_res = get_adjusted_mfdetrec_res(
            table_res_dict['single_page_mfdetrec_res'] + table_res_dict['checkbox_res'],
            useful_list, return_text=True
        )

    table_class = None
    table_class_score = 1.0
    pdf_not_rotate = page_dict.get("rotate_label") not in ["90", "180", "270"]
    poly = table_res_dict['table_res']['poly']
    table_bbox = (poly[0] / scale, poly[1] / scale, poly[4] / scale, poly[5] / scale)
    # Kept for the post-model native text-grid repair: a borderless table can
    # be rejected by DocVortex and still be fully recoverable from the PDF
    # text, but the model is only asked after the native attempt.
    table_res_dict['_page_dict'] = page_dict
    table_res_dict['_table_bbox'] = table_bbox
    table_bbox_scaled = (poly[0], poly[1], poly[4], poly[5])
    has_embedded_formula = any(
        item.get('bbox') and _box_center_in(table_bbox_scaled, item['bbox'])
        for item in table_res_dict['single_page_mfdetrec_res'] + table_res_dict['checkbox_res']
    )
    has_native_image = any(
        img.get('bbox') and _boxes_overlap(table_bbox, img['bbox'])
        for img in page_dict.get('ori_image_list', [])
    )
    if (not table_res_dict['ocr_enable'] and not has_embedded_formula
            and not has_native_image):
        vertical_text = _native_vertical_text_fragment(page_dict, table_bbox)
        if vertical_text:
            logger.info(
                f'DocVortex vertical text fragment kept as native text '
                f'({len(vertical_text)} chars, bbox='
                f'{tuple(round(float(v), 1) for v in table_bbox)})')
            table_res = table_res_dict['table_res']
            table_res['html'] = (
                f"<table><tbody><tr><td>{escape(vertical_text)}</td></tr></tbody></table>")
            table_res['rule_table_score'] = 1.0
            table_res['table_parse_method'] = 'native_vertical_text'
            table_res.pop('layout_image_list', None)
            return
    if (
        use_docvortex_table_rules(table_config) and not table_res_dict['ocr_enable']
        and pdf_not_rotate and '_source_pdf_bytes' in page_dict
    ):
        poly = table_res_dict['table_res']['poly']
        table_bbox = (poly[0] / scale, poly[1] / scale, poly[4] / scale, poly[5] / scale)
        table_bbox_scaled = (poly[0], poly[1], poly[4], poly[5])
        has_embedded_formula = any(
            item.get('bbox') and _box_center_in(table_bbox_scaled, item['bbox'])
            for item in table_res_dict['single_page_mfdetrec_res'] + table_res_dict['checkbox_res']
        )
        has_native_image = any(
            img.get('bbox') and _boxes_overlap(table_bbox, img['bbox'])
            for img in page_dict.get('ori_image_list', [])
        )
        if not has_embedded_formula and not has_native_image:
            try:
                native_result = recover_docvortex_table(page_dict, table_bbox)
                if (native_result is not None and native_result.html.strip()
                        and native_result.confidence >= rule_table_score_threshold):
                    blank_ratio = _table_html_blank_ratio(native_result.html)
                    text_coverage = _native_table_text_coverage(
                        page_dict, table_bbox, native_result.html)
                    lost_sign = _native_table_lost_signed_number(
                        page_dict, table_bbox, native_result.html)
                    # A cross-page continuation table can be mostly empty cells
                    # around one long (often narrow, vertically-wrapped) cell.
                    # If the native parse preserves essentially all of the
                    # region's embedded text, its sparse-looking grid is real;
                    # sending it to the structure model loses the paragraph.
                    # A dropped minus sign is never acceptable: the native
                    # cell builder can discard the thin minus glyph.
                    if (blank_ratio <= 0.45 or (
                            text_coverage is not None and text_coverage >= 0.99
                            and not lost_sign)):
                        if blank_ratio > 0.45:
                            logger.info(
                                f'DocVortex native sparse table kept by text coverage '
                                f'({blank_ratio:.2f}, {text_coverage:.2f})')
                        table_res_dict['table_res'].pop('layout_image_list', None)
                        table_res_dict['table_res']['html'] = native_result.html
                        table_res_dict['table_res']['rule_table_score'] = native_result.confidence
                        table_res_dict['table_res']['table_parse_method'] = 'docvortex_native'
                        return
                    coverage_text = (
                        f'{text_coverage:.2f}' if text_coverage is not None else 'n/a')
                    logger.info(
                        f'DocVortex native table too sparse ({blank_ratio:.2f}, '
                        f'text coverage {coverage_text}, lost sign {lost_sign}), '
                        f'fallback to model'
                    )
            except ImportError:
                raise
            except Exception as exc:
                logger.warning(f'DocVortex table failed, fallback to model: {exc}')

    # The model is initialized only after the native route declines this table.
    table_model = None if ocr_rule_candidate else atom_model_manager.get_atom_model(
        atom_model_name='table', lang=_lang, ocr_config=ocr_config,
        table_config=table_config,
    )
    native_rule_candidate = (
        use_rule_table and rule_table_engine == "legacy"
        and not table_force_ocr
        and not table_res_dict['ocr_enable']
        and pdf_not_rotate
        and hasattr(table_model, 'rule_table_class')
    )
    if precomputed_table_class is not None:
        table_class, table_class_score = precomputed_table_class
    elif native_rule_candidate:
        try:
            table_class, table_class_score = table_model.rule_table_class(table_res_dict['table_img'])
            if table_class == "wired":
                poly = table_res_dict['table_res']['poly']
                table_bbox = [poly[0] / scale, poly[1] / scale, poly[4] / scale, poly[5] / scale]
                table_bbox_scaled = [poly[0], poly[1], poly[4], poly[5]]
                has_embedded_formula = any(
                    item.get('bbox') and _box_center_in(table_bbox_scaled, item['bbox'])
                    for item in table_res_dict['single_page_mfdetrec_res'] + table_res_dict['checkbox_res']
                )
                # Native images make cell semantics ambiguous. Skip even when
                # table_image_enable is disabled, since this is a rule-parser
                # safety decision rather than an output feature switch.
                has_native_image = any(
                    img.get('bbox') and _boxes_overlap(table_bbox, img['bbox'])
                    for img in page_dict.get('ori_image_list', [])
                )
                if not has_native_image and not has_embedded_formula:
                    rule_result = (
                        build_rule_table(page_dict, table_bbox)
                        or build_track_table(page_dict, table_bbox)
                    )
                    if rule_result and rule_result.score >= rule_table_score_threshold:
                        blank_ratio = _table_html_blank_ratio(rule_result.html)
                        if blank_ratio <= 0.45:
                            table_res_dict['table_res'].pop('layout_image_list', None)
                            table_res_dict['table_res']['html'] = rule_result.html
                            table_res_dict['table_res']['rule_table_score'] = rule_result.score
                            table_res_dict['table_res']['table_parse_method'] = 'pdfium_rule'
                            return None  # rule-based success
                        logger.info(
                            f'PDFium rule table too sparse ({blank_ratio:.2f}), fallback to model'
                        )
        except Exception as exc:
            logger.warning(f'PDFium rule table failed, fallback to model: {exc}')

    ocr_model = _get_table_ocr_model(atom_model_manager, _lang, ocr_config)

    # 获取表格文本框
    bgr_image = cv2.cvtColor(table_res_dict["table_img"], cv2.COLOR_RGB2BGR)
    probe = table_res_dict.pop('_formula_direction_probe', None)
    # A failed PDF formula or an expanded retry can change the text visible to detection.
    probe_boxes = table_res_dict.pop('_formula_probe_boxes', None)
    if probe_boxes is not None and probe_boxes != [hint['bbox'] for hint in adjusted_mfdetrec_res or ()]:
        probe = None
    if probe is None:
        probe = _probe_table_direction(
            table_res_dict, page_dict, scale, atom_model_manager,
            ocr_model, table_config, adjusted_mfdetrec_res,
            image=bgr_image, uniform_det_size=uniform_det_size,
        )
    det_res, rotate_label = probe
    if rotate_label in ["90", "270"]:
        original_boxes = det_res
        original_shape = table_res_dict["table_img"].shape
        rotate_table_image(table_res_dict, rotate_label)
        from .table_formula import rotate_table_hint_boxes
        adjusted_mfdetrec_res = rotate_table_hint_boxes(
            adjusted_mfdetrec_res, original_shape, rotate_label
        )
        # 旋转后的表格需要重新获取文本框
        bgr_image = cv2.cvtColor(table_res_dict["table_img"], cv2.COLOR_RGB2BGR)
        det_image = (
            _apply_mask_boxes_to_image(bgr_image, adjusted_mfdetrec_res)
            if adjusted_mfdetrec_res
            else bgr_image
        )
        det_res = _detect_table_text(
            ocr_model, det_image, adjusted_mfdetrec_res,
            retry_padding=ocr_det_retry_padding, retry_short_side=ocr_det_retry_short_side,
        )
        if original_boxes is not None and det_res is not None:
            det_res = _recover_rotated_table_boxes(original_boxes, det_res, original_shape, rotate_label)

    ocr_result = []

    # 尝试从 PDF 提取文本
    if (not table_force_ocr and not table_res_dict['ocr_enable'] and rotate_label == "0" and pdf_not_rotate):
        ocr_result = _extract_table_text_from_pdf(
            table_res_dict, page_dict, scale, det_res, useful_list, table_use_word_box
        )

    if ocr_result and det_res:
        missing, total = _count_uncovered_text_boxes(det_res, ocr_result)
        if missing and missing / max(1, total) >= 0.25:
            logger.info(
                f'table native text incomplete ({missing}/{total} detected boxes '
                f'uncovered), fallback to OCR recognition'
            )
            ocr_result = []
    needs_rec = not ocr_result and det_res
    if skip_table_rec and needs_rec:
        ocr_result = []
    elif needs_rec:
        if bgr_image is None:
            bgr_image = cv2.cvtColor(table_res_dict["table_img"], cv2.COLOR_RGB2BGR)
        ocr_result = _run_table_ocr(ocr_model, bgr_image, det_res, table_use_word_box)

    fill_image_res = []
    if table_image_enable:
        if not pdf_not_rotate:
            table_extract_original_image = False
        fill_image_res = extract_table_fill_image(
            page_dict, table_res_dict, scale, table_extract_original_image
        )

    # Known formulas and embedded layout images remain on the model route even
    # if their output flags are disabled. A full scanned-page image is not an
    # embedded cell image, so ori_image_list alone is not an exclusion here.
    known_formula = known_image = False
    if ocr_rule_candidate:
        poly = table_res_dict['table_res']['poly']
        table_bbox_scaled = (poly[0], poly[1], poly[4], poly[5])
        known_formula = any(
            item.get('bbox') and _box_center_in(table_bbox_scaled, item['bbox'])
            for item in table_res_dict['single_page_mfdetrec_res'] + table_res_dict['checkbox_res']
        )
        known_image = bool(table_res_dict['table_res'].get('layout_image_list'))
    if ocr_rule_candidate and not (known_formula or known_image or adjusted_mfdetrec_res or fill_image_res):
        from ...model.table.docvortex_ocr import recover_ocr_table, save_ocr_diagnostics

        report = {}
        try:
            rule_result = recover_ocr_table(table_res_dict['table_img'], ocr_result, diagnostics=report)
            if rule_result is not None and rule_result.html.strip() and rule_result.confidence >= rule_table_score_threshold:
                table_res_dict['table_res'].pop('layout_image_list', None)
                table_res_dict['table_res'].update(
                    html=rule_result.html, rule_table_score=rule_result.confidence,
                    table_parse_method='docvortex_ocr', rule_table_source=rule_result.source)
                return
            if rule_result is not None:
                report.update(reason='below_rule_table_score_threshold', accepted=False)
            logger.debug(f'DocVortex OCR table declined: {report.get("reason")}; fallback to model')
        except Exception as exc:
            report.update(reason='adapter_error', error=str(exc), accepted=False)
            logger.warning(f'DocVortex OCR table failed, fallback to model: {exc}')
        finally:
            debug_dir = table_config.get('rule_table_debug_dir')
            if debug_dir:
                try:
                    save_ocr_diagnostics(debug_dir, table_res_dict['table_img'], report)
                except Exception as exc:
                    logger.warning(f'DocVortex OCR diagnostic save failed: {exc}')

    if table_model is None:
        table_model = atom_model_manager.get_atom_model(
            atom_model_name='table', lang=_lang, ocr_config=ocr_config,
            table_config=table_config,
        )

    table_res_dict['table_res'].pop('layout_image_list', None)

    predict_kwargs = dict(
        image=table_res_dict['table_img'],
        ocr_result=ocr_result,
        fill_image_res=fill_image_res,
        mfd_res=adjusted_mfdetrec_res,
        skip_text_in_image=skip_text_in_image,
        skip_table_orientation=True,
    )
    if hasattr(table_model, 'rule_table_class'):
        predict_kwargs.update(table_class=table_class, table_class_score=table_class_score)
        if table_config.get('fallback_model_type') and pdf_not_rotate and page_dict.get('vector_lines'):
            from rapid_doc.model.table.table_evidence import crop_vector_lines

            predict_kwargs['vector_lines'] = crop_vector_lines(
                page_dict['vector_lines'], useful_list, scale, rotate_label,
            )

    if skip_table_rec and needs_rec:
        predict_kwargs['_deferred_rec'] = (ocr_model, bgr_image, det_res, table_use_word_box, ocr_config)

    table_res_dict['_table_scale'] = scale
    table_res_dict['_table_img_boxes'] = [
        [int(coord / scale) for coord in t['ori_bbox']]
        for t in fill_image_res if 'bbox' in t
    ]
    return (table_res_dict, table_model, predict_kwargs)


def _parse_table_config(table_config):
    """提取并返回表格配置参数元组。"""
    table_force_ocr = table_config.get("force_ocr", False)
    skip_text_in_image = table_config.get("skip_text_in_image", True)
    table_use_word_box = table_config.get("use_word_box", False)
    table_formula_enable = table_config.get("table_formula_enable", True)
    table_image_enable = table_config.get("table_image_enable", True)
    table_extract_original_image = table_config.get("extract_original_image", False)
    use_rule_table = table_config.get("use_rule_table", True)
    rule_table_engine = table_config.get("rule_table_engine", "docvortex")
    rule_table_score_threshold = float(table_config.get("rule_table_score_threshold", 0.90))
    ocr_det_retry_padding = int(table_config.get("ocr_det_retry_padding", 8))
    ocr_det_retry_short_side = int(table_config.get("ocr_det_retry_short_side", 32))
    return (table_force_ocr, skip_text_in_image, table_use_word_box,
            table_formula_enable, table_image_enable, table_extract_original_image,
            use_rule_table, rule_table_engine, rule_table_score_threshold,
            ocr_det_retry_padding, ocr_det_retry_short_side)


def _run_batched_table_inference(table_config, batch_data: List[tuple]):
    """对一批预处理后的表格执行分组 batch 推理。"""
    from ...model.table.rapid_table_self import ModelType
    from ...model.table.utils import select_best_table_model

    if not batch_data:
        return

    model_type = table_config.get("model_type", "LYNXTSR")
    is_combined = str(model_type) in ["UNET_SLANET_PLUS", "UNET_UNITABLE"]

    def _batch_htmls(entries, attr_name):
        if not entries:
            return []
        model = getattr(entries[0][1], attr_name, None)
        if model is None:
            return [e[1].predict(**e[2]) for e in entries]
        from ...model.table.rapid_table_self.utils import normalize_ocr_result

        # RapidTable receives raw ndarrays without color conversion, while
        # the single-table path (RapidTableModel.predict) converts RGB to
        # BGR. The pipeline stores table crops as RGB, so batch inference
        # must apply the same conversion or SLANET decodes a wrong grid
        # (e.g. blank leading cells on long financial tables).
        imgs = []
        ocrs = []
        for entry in entries:
            ocr = normalize_ocr_result(entry[2].get('ocr_result'))
            entry[2]['ocr_result'] = ocr
            ocrs.append(ocr)
            img = np.asarray(entry[2]['image'])
            if img.ndim == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            imgs.append(img)

        model_kind = str(getattr(getattr(model, 'cfg', None), 'model_type', '')).lower()
        if 'unet' in model_kind:
            # UNET runs one table at a time internally; padding would repeat
            # the model on dummy images.
            htmls = []
            for img, ocr in zip(imgs, ocrs):
                htmls.extend(model([img], [ocr], batch_size=1).pred_htmls)
            return htmls

        max_batch = max(
            1, get_env_batch_size('RAPID_DOC_TABLE_STRUCTURE_BATCH_SIZE', 16) or 16
        )
        if 'slanet' in model_kind:
            # Keep the ARC/GPU structure model on a static batch shape so it
            # does not recompile for each small table group.
            batches = padded_batches(
                list(zip(imgs, ocrs)), max_batch, buckets=(max_batch,)
            )
        else:
            batches = padded_batches(list(zip(imgs, ocrs)), max_batch)
        htmls = []
        for chunk, bucket, real_count in batches:
            chunk_imgs = [item[0] for item in chunk]
            chunk_ocrs = [item[1] for item in chunk]
            try:
                pred = model(
                    chunk_imgs, chunk_ocrs, batch_size=bucket
                ).pred_htmls[:real_count]
            except Exception:
                return [e[1].predict(**e[2]) for e in entries]
            htmls.extend(pred)
        return htmls

    # SLANET and UNET are both batch-safe. Run both models for normal tables
    # and pick the denser result; this avoids trusting a wrong wired/wireless
    # classifier while still using high-batch table-structure inference.
    if str(model_type) == "UNET_SLANET_PLUS" and os.getenv("RAPID_DOC_TABLE_SINGLE_MODEL") != "1":
        batch_entries, special_entries = [], []
        for entry in batch_data:
            pk = entry[2]
            if pk.get('fill_image_res') or pk.get('mfd_res'):
                special_entries.append(entry)
            else:
                batch_entries.append(entry)

        if os.getenv("RAPID_DOC_TABLE_PER_TABLE") == "1":
            for entry in batch_entries:
                html_code = entry[1].predict(**entry[2])
                normalized = normalize_table_html_cell_text(html_code) if html_code else None
                if not _write_table_result(entry[0], normalized):
                    _fallback_table_to_text(entry[0], entry[2])
            for entry in special_entries:
                html_code = entry[1].predict(**entry[2])
                if not _write_table_result(entry[0], html_code):
                    _fallback_table_to_text(entry[0], entry[2])
            return
        wired_htmls = _batch_htmls(batch_entries, 'wired_table_model')
        wireless_htmls = _batch_htmls(batch_entries, 'wireless_table_model')
        # A batched result can still be the wrong model for a long scanned
        # table, so a sparse grid is re-run at batch 1 with both models.  The
        # retry is per table: batching it changes which of the two grids the
        # comparison picks on some documents (the SLANet decoder's argmax is
        # batch-size sensitive at ties), and the md5 of the pipeline's output
        # is the gate - measured, 002474 and 300408 differed.  Keep it.
        retry_entries = []
        retry_ocr = []
        retry_wired = []
        for entry, wired, wireless in zip(batch_entries, wired_htmls, wireless_htmls):
            ocr_result = entry[2].get('ocr_result') or [[], [], []]
            html_code = select_best_table_model(ocr_result, wired, wireless)
            if html_code and _table_html_blank_ratio(html_code) > 0.4:
                # A sparse grid is retried at batch 1.  Only the *wireless*
                # (SLANet) model can change under the retry - it is the one
                # whose decoder is batch-sensitive, and the wired (UNET)
                # model runs one image at a time on every path.  So when the
                # first pass chose the wired grid, the retry cannot produce a
                # different wired candidate, and the wireless single-table
                # result was measured never to beat it: keep the first-pass
                # grid and skip the retry.  Across the 12-document corpus the
                # wired-selected retries changed the final HTML 0 times (119
                # tables); the wireless-selected ones changed 2 of 12 and
                # still retry.  A retry is a second full batch-1 decoder loop
                # (~0.4 s per table), so this removes most of the retry cost.
                if html_code == wired:
                    normalized = normalize_table_html_cell_text(html_code)
                    if not _write_table_result(entry[0], normalized):
                        _fallback_table_to_text(entry[0], entry[2])
                    continue
                retry_entries.append(entry)
                retry_ocr.append(ocr_result)
                retry_wired.append(wired)
                continue
            normalized = normalize_table_html_cell_text(html_code) if html_code else None
            if not _write_table_result(entry[0], normalized):
                _fallback_table_to_text(entry[0], entry[2])
        for entry, ocr_result, w_single in zip(retry_entries, retry_ocr, retry_wired):
            try:
                img = entry[2]['image']
                ocr = entry[2].get('ocr_result') or []
                l_single = entry[1].wireless_table_model([img], [ocr]).pred_htmls[0]
                html_code = select_best_table_model(ocr or [[], [], []], w_single, l_single)
            except Exception:
                html_code = None
            normalized = normalize_table_html_cell_text(html_code) if html_code else None
            if not _write_table_result(entry[0], normalized):
                _fallback_table_to_text(entry[0], entry[2])

        for entry in special_entries:
            html_code = entry[1].predict(**entry[2])
            if not _write_table_result(entry[0], html_code):
                _fallback_table_to_text(entry[0], entry[2])
        return

    if not is_combined:
        batchable, special = [], []
        for entry in batch_data:
            table_res_dict, table_model, pk = entry
            can_batch = (
                getattr(table_model, "table_model", None) is not None
                and not pk.get("fill_image_res")
                and not pk.get("mfd_res")
                and not pk.get("vector_lines")
                and not getattr(table_model, "fallback_model_type", None)
                and not getattr(table_model, "fallback_to_text", False)
            )
            if can_batch:
                batchable.append(entry)
            else:
                special.append(entry)
        if batchable:
            model = batchable[0][1]
            imgs, ocrs = [], []
            for entry in batchable:
                pk = entry[2]
                image = np.asarray(pk["image"])
                if image.ndim == 3 and image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                ocr = pk.get("ocr_result") or [[], [], []]
                if getattr(model, "model_type", None) in (
                        ModelType.TABLE_TRANSFORMER, ModelType.LYNXTSR):
                    ocr = [ocr[0], [unescape(str(t)) for t in ocr[1]], ocr[2]]
                imgs.append(image)
                ocrs.append(ocr)
            bs = min(len(imgs), get_env_batch_size("RAPID_DOC_TABLE_STRUCTURE_BATCH_SIZE", 16))
            try:
                htmls = model.table_model(imgs, ocrs, batch_size=bs).pred_htmls
            except Exception:
                htmls = [entry[1].predict(**entry[2]) for entry in batchable]
            for entry, html_code in zip(batchable, htmls):
                normalized = normalize_table_html_cell_text(html_code) if html_code else None
                if not _write_table_result(entry[0], normalized):
                    _fallback_table_to_text(entry[0], entry[2])
        for entry in special:
            html_code = entry[1].predict(**entry[2])
            if not _write_table_result(entry[0], html_code):
                _fallback_table_to_text(entry[0], entry[2])
        return

    # Other combined models (UNITABLE) and single-model configurations keep
    # their existing class-based batching path.
    wired_entries, wireless_entries = [], []
    for entry in batch_data:
        table_res_dict, table_model, pk = entry
        needs_compare = (
            getattr(table_model, "use_compare_table", False)
            or pk.get("table_class_score", 1.0)
            < getattr(table_model, "cls_conf_threshold", 0.9)
        )
        if (
            not is_combined
            or needs_compare
            or pk.get('fill_image_res')
            or pk.get('mfd_res')
        ):
            html_code = table_model.predict(**pk)
            if not _write_table_result(table_res_dict, html_code):
                _fallback_table_to_text(table_res_dict, pk)
        elif pk.get('table_class') == "wired":
            wired_entries.append(entry)
        elif pk.get('table_class') == "wireless":
            wireless_entries.append(entry)
        else:
            html_code = table_model.predict(**pk)
            if not _write_table_result(table_res_dict, html_code):
                _fallback_table_to_text(table_res_dict, pk)

    def _batch_group(entries, attr_name):
        if not entries:
            return
        htmls = _batch_htmls(entries, attr_name)
        for entry, html_code in zip(entries, htmls):
            normalized = normalize_table_html_cell_text(html_code) if html_code else None
            if not _write_table_result(entry[0], normalized):
                _fallback_table_to_text(entry[0], entry[2])

    _batch_group(wired_entries, 'wired_table_model')
    _batch_group(wireless_entries, 'wireless_table_model')


def _write_table_result(table_res_dict, html_code):
    from ...model.table.fallback import TextFallback

    text_fallback = isinstance(html_code, TextFallback)
    if text_fallback or (html_code and '<table>' in html_code and '</table>' in html_code):
        if text_fallback:
            html = str(html_code)
            table_res_dict['table_res']['text_fallback'] = True
        else:
            start = html_code.find('<table>')
            end = html_code.rfind('</table>') + len('</table>')
            html = html_code[start:end]
            repaired = _native_paragraph_repair(table_res_dict, html)
            method = 'native_paragraph'
            if repaired is None:
                repaired = _native_shallow_grid_repair(table_res_dict, html)
                method = 'native_shallow_grid'
            if repaired is None:
                repaired = _native_line_grid_repair(table_res_dict, html)
                method = 'native_line_grid'
            if repaired is None:
                repaired = _native_row_start_grid_repair(table_res_dict, html)
                method = 'native_row_start_grid'
            if repaired is None:
                repaired = _native_vertical_text_repair(table_res_dict, html)
                method = 'native_vertical_text'
            if repaired is None:
                repaired = _native_vertical_table_repair(table_res_dict, html)
                method = 'native_vertical_table'
            if repaired is None:
                repaired = _native_text_grid_repair(table_res_dict, html)
                method = 'native_text_grid'
            if repaired is not None:
                html = repaired
                existing = table_res_dict['table_res'].get('table_parse_method')
                table_res_dict['table_res']['table_parse_method'] = existing or method
                table_res_dict['table_res']['rule_table_score'] = 1.0
        table_res_dict['table_res']['html'] = html
        scale = table_res_dict.pop('_table_scale', None) or 1
        img_boxes = table_res_dict.pop('_table_img_boxes', None) or []
        formula_boxes = [
            t['bbox'] for t in table_res_dict.get('single_page_mfdetrec_res', []) + table_res_dict.get('checkbox_res', [])
            if 'bbox' in t
        ]
        if formula_boxes:
            table_res_dict['table_res']['formula_boxes'] = [
                [int(coord / scale) for coord in bbox] for bbox in formula_boxes
            ]
        if img_boxes:
            table_res_dict['table_res']['img_boxes'] = img_boxes
        return True
    table_res_dict.pop('_table_scale', None)
    table_res_dict.pop('_table_img_boxes', None)
    logger.warning('table recognition processing fails')
    return False


def _fallback_table_to_text(table_res_dict, predict_kwargs):
    """表格结构识别为空时，把该区域还原成普通文本，避免整段丢失。"""
    ocr_result = predict_kwargs.get('ocr_result')
    if not ocr_result or len(ocr_result) < 2:
        return False
    texts = [text for text in ocr_result[1] if text and str(text).strip()]
    if not texts:
        return False
    table_res = table_res_dict.get('table_res', {})
    table_res['category_id'] = CategoryId.OcrText
    table_res['text'] = ' '.join(str(text) for text in texts)
    table_res.pop('html', None)
    return True


def _process_single_table(
        table_res_dict: Dict,
        page_dict: Dict,
        scale: float,
        atom_model_manager: AtomModelSingleton,
        table_config,
        ocr_config,
):
    """处理单个表格"""
    result = _prepare_table_data(table_res_dict, page_dict, scale,
                                 atom_model_manager, table_config, ocr_config)
    if result is None:
        return  # rule-based success
    table_res_dict, table_model, predict_kwargs = result
    kwargs = dict(predict_kwargs)
    html_code = table_model.predict(
        kwargs.pop('image'),
        kwargs.pop('ocr_result'),
        kwargs.pop('fill_image_res'),
        kwargs.pop('mfd_res'),
        kwargs.pop('skip_text_in_image'),
        **kwargs,
    )
    if not _write_table_result(table_res_dict, html_code):
        _fallback_table_to_text(table_res_dict, predict_kwargs)


def _boxes_overlap(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _box_center_in(container, item) -> bool:
    cx, cy = (item[0] + item[2]) / 2, (item[1] + item[3]) / 2
    return container[0] <= cx <= container[2] and container[1] <= cy <= container[3]

def _extract_table_text_from_pdf(
        table_res_dict: Dict,
        page_dict: Dict,
        scale: float,
        det_res: List,
        useful_list: List,
        table_use_word_box
) -> List:
    """从 PDF 中提取表格文本"""
    if not det_res:
        return []

    try:
        ocr_spans = get_ocr_result_list_table(det_res, useful_list, scale)
        poly = table_res_dict['table_res']['poly']
        table_bboxes = [[
            int(poly[0] / scale), int(poly[1] / scale),
            int(poly[4] / scale), int(poly[5] / scale),
            None, None, None, 'text', None, None, None, None, 1
        ]]

        txt_spans_extract(
            page_dict, ocr_spans, table_res_dict['table_img'], scale,
            table_bboxes, [], return_word_box=table_use_word_box,
            useful_list=table_res_dict['useful_list']
        )

        if table_use_word_box:
            filtered = [
                (w[2], normalize_table_ocr_text(w[0]), w[1])
                for item in ocr_spans
                for group in [item.get('word_result')]
                if group
                for w in group
                if w and w[2] != ""
            ]
        else:
            filtered = [
                [item['ori_bbox'], normalize_table_ocr_text(item['content']), item['score']]
                for item in ocr_spans if item.get('content')
            ]

        return [list(x) for x in zip(*filtered)] if filtered else []
    except Exception:
        logger.warning('table ocr_result get from pdf error')
        return []

def _run_table_ocr(
        ocr_model,
        bgr_image: np.ndarray,
        det_res: List,
        table_use_word_box,
) -> List:
    """执行表格 OCR"""
    rec_img_list = []
    for dt_box in det_res:
        rec_img_list.append({
            "cropped_img": get_rotate_crop_image(bgr_image, np.asarray(dt_box, dtype=np.float32)),
            "dt_box": np.asarray(dt_box, dtype=np.float32),
        })

    cropped_img_list = [item["cropped_img"] for item in rec_img_list]
    # GPU batch: 固定大小 power-of-2，余数 padd → 所有 batch 同 shape → 一次 JIT
    rec_model = getattr(getattr(ocr_model, 'ocr_engine', None), 'text_rec', None)
    _tbl_n = len(cropped_img_list)
    if rec_model is not None and hasattr(rec_model, 'cfg') and hasattr(rec_model.cfg, 'rec_batch_num'):
        rec_batch_override = get_env_batch_size('RAPID_DOC_TABLE_REC_BATCH_SIZE')
        GPU_BATCH = 128 if rec_batch_override is None else rec_batch_override
        if _tbl_n > GPU_BATCH:
            pad = (GPU_BATCH - _tbl_n % GPU_BATCH) % GPU_BATCH
            if pad:
                dummy = np.zeros_like(cropped_img_list[0])
                cropped_img_list = cropped_img_list + [dummy] * pad
            rec_model.cfg.rec_batch_num = GPU_BATCH
        else:
            rec_model.cfg.rec_batch_num = _tbl_n
        if rec_batch_override is not None and hasattr(rec_model, 'rec_batch_num'):
            rec_model.rec_batch_num = min(GPU_BATCH, _tbl_n)

    ocr_res_list = None
    try:
        ocr_res_list = ocr_model.ocr(
            cropped_img_list, det=False, tqdm_enable=False,
            return_word_box=table_use_word_box, ori_img=bgr_image, dt_boxes=det_res
        )[0]
    except Exception as exc:
        if table_use_word_box:
            logger.warning(f'table OCR word-box recognition failed, retry line-level OCR: {exc}')
            table_use_word_box = False
            try:
                ocr_res_list = ocr_model.ocr(
                    cropped_img_list, det=False, tqdm_enable=False,
                    return_word_box=False, ori_img=bgr_image, dt_boxes=det_res
                )[0]
            except Exception as retry_exc:
                logger.warning(f'table OCR batch recognition failed, retry one by one: {retry_exc}')
        else:
            logger.warning(f'table OCR batch recognition failed, retry one by one: {exc}')

    if ocr_res_list is None:
        ocr_res_list = []
        rec_img_list_safe = []
        for img_dict in rec_img_list:
            try:
                one_res = ocr_model.ocr(
                    [img_dict["cropped_img"]], det=False, tqdm_enable=False,
                    return_word_box=False, ori_img=bgr_image, dt_boxes=[img_dict["dt_box"]]
                )[0]
            except Exception as exc:
                logger.warning(f'skip failed table OCR crop: {exc}')
                continue
            if not one_res:
                continue
            ocr_res_list.append(one_res[0])
            rec_img_list_safe.append(img_dict)
        rec_img_list = rec_img_list_safe

    ocr_result = []
    for img_dict, ocr_res in zip(rec_img_list, ocr_res_list):
        if table_use_word_box:
            ocr_result.extend([
                [word_result[2], normalize_table_ocr_text(word_result[0]), word_result[1]]
                for word_result in ocr_res[2]
            ])
        else:
            ocr_result.append([img_dict["dt_box"], normalize_table_ocr_text(ocr_res[0]), ocr_res[1]])

    return [list(x) for x in zip(*ocr_result)] if ocr_result else []
