import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple
from PIL import Image
from loguru import logger

from .model_init import MineruPipelineModel
from ...cli.common import convert_pdf_to_bytes_by_pypdfium2
from ...utils.config_reader import get_device, get_env_batch_size
from ...utils.enum_class import ImageType
from ...utils.hash_utils import make_hashable
from ...utils.pdf_classify import classify
from ...utils.pdf_image_tools import load_images_from_pdf, get_ori_image
from ...utils.model_utils import get_vram, clean_memory
from ...utils.pdf_text_tool import PdfGlyphResolver, get_page
from ...model.docvortex_adapter import analyze_docvortex_layout, get_docvortex_mode, use_docvortex_table_rules
from ...utils import PyPDFium2Parser
from ...utils.pdfium_guard import close_pdfium_child, close_pdfium_document

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'  # 让mps可以fallback
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'  # 禁止albumentations检查更新

class ModelSingleton:
    _instance = None
    _models = {}

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_model(
        self,
        lang=None,
        formula_enable=None,
        table_enable=None,
        layout_config=None,
        ocr_config=None,
        formula_config=None,
        table_config=None,
    ):
        key = (get_device(), lang, formula_enable, table_enable, make_hashable(layout_config), make_hashable(ocr_config), make_hashable(formula_config), make_hashable(table_config))
        if key not in self._models:
            self._models[key] = custom_model_init(
                lang=lang,
                formula_enable=formula_enable,
                table_enable=table_enable,
                layout_config=layout_config,
                ocr_config=ocr_config,
                formula_config=formula_config,
                table_config=table_config,
            )
        return self._models[key]


def _apply_engine_env(layout_config, ocr_config, formula_config, table_config):
    """Route every model family to the in-process sycl-infer executor.

    The Python API selects this with ``RapidDoc(inference_engine=...)``, but
    the HTTP service and ``do_parse`` build ``ModelSingleton`` directly.  The
    ``RAPID_DOC_ENGINE`` environment variable is the process-wide switch for
    those entry points; an explicit engine in a caller's config is replaced,
    matching ``RapidDoc.__init__``.
    """
    engine = str(os.getenv("RAPID_DOC_ENGINE", "")).lower().replace("-", "_")
    if engine not in ("sycl_infer", "sycl_infer_onnx"):
        return layout_config, ocr_config, formula_config, table_config

    from ...model.layout.rapid_layout_self import EngineType as LayoutEngineType
    from ...model.formula.rapid_formula_self import EngineType as FormulaEngineType
    from ...model.table.rapid_table_self import EngineType as TableEngineType

    device = os.getenv("SYCL_INFER_ONNX_DEVICE", "GPU")
    layout_config = dict(layout_config or {})
    ocr_config = dict(ocr_config or {})
    formula_config = dict(formula_config or {})
    table_config = dict(table_config or {})

    layout_config["engine_type"] = LayoutEngineType.SYCL_INFER
    layout_cfg = dict(layout_config.get("engine_cfg") or {})
    layout_cfg.setdefault("device", device)
    # Only the V2/V3 detector's third output is the [N, 200, 200] int32 mask
    # stack; V4's is the int64 query-index vector.
    layout_model_type = str(layout_config.get("model_type") or "").lower()
    if (layout_model_type in ("pp_doclayoutv2", "pp_doclayoutv3")
            and os.getenv("RAPID_DOC_LAYOUT_MASK_U8", "1") != "0"):
        layout_cfg.setdefault("output_modes", {"2": "u8"})
    layout_config["engine_cfg"] = layout_cfg

    formula_engine = os.getenv("RAPID_DOC_FORMULA_ENGINE", "").lower()
    if formula_engine in ("onnxruntime", "cpu"):
        # Explicit A/B only.  The sycl formula Loop now carries the chained
        # value's shape and bounds its body pool, so the default is sycl.
        formula_config["engine_type"] = FormulaEngineType.ONNXRUNTIME
        formula_config["engine_cfg"] = dict(formula_config.get("engine_cfg") or {})
    else:
        formula_config["engine_type"] = FormulaEngineType.SYCL_INFER
        formula_cfg = dict(formula_config.get("engine_cfg") or {})
        formula_cfg.setdefault("device", device)
        formula_config["engine_cfg"] = formula_cfg

    logger.info("[RapidFormula] Using engine_name: {}",
                getattr(formula_config["engine_type"], "value",
                        formula_config["engine_type"]))
    logger.info("[RapidLayout] Using engine_name: {}",
                getattr(layout_config["engine_type"], "value",
                        layout_config["engine_type"]))
    table_config["engine_type"] = TableEngineType.SYCL_INFER
    table_cfg = dict(table_config.get("engine_cfg") or {})
    table_cfg.setdefault("device", device)
    table_config["engine_cfg"] = table_cfg

    ocr_config["engine_type"] = "sycl_infer"
    ocr_config["sycl_device"] = device
    ocr_config["sycl_infer"] = True
    return layout_config, ocr_config, formula_config, table_config


def custom_model_init(
    lang=None,
    formula_enable=True,
    table_enable=True,
    layout_config=None,
    ocr_config=None,
    formula_config=None,
    table_config=None,
):
    model_init_start = time.time()
    # 从配置文件读取model-dir和device
    device = get_device()

    layout_config, ocr_config, formula_config, table_config = _apply_engine_env(
        layout_config, ocr_config, formula_config, table_config
    )

    final_formula_config = {"enable": formula_enable}
    if formula_config is not None:
        final_formula_config.update(formula_config)  # 合并传入的配置
    final_table_config = {"enable": table_enable}
    if table_config is not None:
        final_table_config.update(table_config)  # 合并传入的配置

    model_input = {
        'device': device,
        'layout_config': layout_config,
        'ocr_config': ocr_config,
        'table_config': final_table_config,
        'formula_config': final_formula_config,
        'lang': lang,
    }

    custom_model = MineruPipelineModel(**model_input)

    if device == 'openvino_gpu' and os.getenv('RAPID_DOC_OPENVINO_PRECOMPILE') == '1':
        try:
            from ...utils.openvino_warmup import warmup_openvino_gpu_pipeline
            warmup_openvino_gpu_pipeline(custom_model)
        except Exception as exc:
            logger.warning(f'OpenVINO GPU precompile failed: {exc}')

    model_init_cost = time.time() - model_init_start
    logger.info(f'model init cost: {model_init_cost}')

    return custom_model


def doc_analyze(
        pdf_bytes_list_all,
        lang_list: list[str] = None,
        parse_method: str = 'auto',
        formula_enable=True,
        table_enable=True,
        layout_config=None,
        ocr_config=None,
        formula_config=None,
        table_config=None,
        checkbox_config=None,
        start_page_id=None, end_page_id=None, pdf_pages_batch=None, image_config=None
):
    file_end_list = []
    if pdf_pages_batch:
        pdf_bytes_list = []
        for idx, pdf_bytes in enumerate(pdf_bytes_list_all):
            new_pdf_bytes, file_end = convert_pdf_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id, pdf_pages_batch)
            pdf_bytes_list.append(new_pdf_bytes)
            file_end_list.append(file_end)
    else:
        pdf_bytes_list = pdf_bytes_list_all
    """
    适当调大MIN_BATCH_INFERENCE_SIZE可以提高性能，更大的 MIN_BATCH_INFERENCE_SIZE会消耗更多内存，
    可通过环境变量RAPID_DOC_PAGE_BATCH_SIZE设置，默认值为384；
    兼容旧环境变量MINERU_MIN_BATCH_INFERENCE_SIZE。
    """
    # -------- 参数归一化 --------
    original_image_list = []
    page_strategies_list = []
    # 先判断是否有 dict
    contains_dict = any(isinstance(item, dict) for item in pdf_bytes_list)
    if contains_dict:
        normalized_pdf_bytes_list = []
        for idx, item in enumerate(pdf_bytes_list):
            if isinstance(item, dict):
                normalized_pdf_bytes_list.append(item["pdf_bytes"])
                original_image_list.append(item.get("original_image"))
                page_strategies_list.append(item.get("page_strategies"))
            else:
                normalized_pdf_bytes_list.append(item)
                original_image_list.append(None)
                page_strategies_list.append(None)
        pdf_bytes_list = normalized_pdf_bytes_list

    if lang_list is None:
        lang_list = ["ch"] * len(pdf_bytes_list)
    page_batch_size = get_env_batch_size('RAPID_DOC_PAGE_BATCH_SIZE')
    if page_batch_size is None:
        min_batch_inference_size = int(os.environ.get('MINERU_MIN_BATCH_INFERENCE_SIZE', 384))
    else:
        min_batch_inference_size = page_batch_size

    # 收集所有页面信息
    all_pages_info = []  # 存储(dataset_index, page_index, img, ocr, lang, width, height)

    all_image_lists = []
    all_pdf_docs = []
    ocr_enabled_list = []
    use_docvortex_layout = get_docvortex_mode(layout_config) != "off"
    use_docvortex_table = use_docvortex_table_rules(table_config)
    need_original_pixels = bool(
        (image_config or {}).get("extract_original_image", False)
        or (table_config or {}).get("extract_original_image", False)
    )
    for pdf_idx, pdf_bytes in enumerate(pdf_bytes_list):
        render_pool = ThreadPoolExecutor(max_workers=1)
        render_future = render_pool.submit(
            load_images_from_pdf, pdf_bytes, image_type=ImageType.PIL
        )
        strategies = page_strategies_list[pdf_idx] if page_strategies_list else None
        _ocr_enable = False
        page_ocr_enabled = None
        if parse_method == 'auto' and strategies is not None:
            page_ocr_enabled = tuple(
                strategy in {"extract_image", "render_page"} or classify(pdf_bytes, page_index=i) == 'ocr'
                for i, strategy in enumerate(strategies)
            )
            logger.info(f"Page OCR routing: {page_ocr_enabled}  pdf_id: {pdf_idx}")
        elif parse_method == 'auto':
            _ocr_enable = classify(pdf_bytes) == 'ocr'
        elif parse_method == 'ocr':
            _ocr_enable = True
        if page_ocr_enabled is None:
            logger.info(f"_ocr_enable result: {_ocr_enable}  pdf_id: {pdf_idx}")
        ocr_enabled_list.append(_ocr_enable if page_ocr_enabled is None else page_ocr_enabled)
        _lang = lang_list[pdf_idx]

        native_layout_pages = None
        # OCR decides how to read characters, not how to obtain layout regions.
        if use_docvortex_layout:
            try:
                native_layout_pages = analyze_docvortex_layout(pdf_bytes)
            except ImportError:
                raise
            except Exception as exc:
                logger.warning(f"DocVortex layout failed; falling back to model: {exc}")

        # 收集每个数据集中的页面
        # load_images_start = time.time()
        images_list, pdf_doc_list = render_future.result()
        render_pool.shutdown(wait=False)
        # load_images_time = round(time.time() - load_images_start, 2)
        # speed = len(images_list) / (load_images_time + 1e-6)
        # logger.info(f"load images cost: {round(load_images_time, 4)}, speed: {round(speed, 3)} images/s")

        if original_image_list and original_image_list[pdf_idx]:
            pdf_img_width = images_list[0]['img_pil'].width
            pdf_img_height = images_list[0]['img_pil'].height
            if original_image_list[pdf_idx].size != (pdf_img_width, pdf_img_height):
                # Resize原图以匹配PDF转图片的尺寸
                images_list[0]['img_pil'] = original_image_list[pdf_idx].resize((pdf_img_width, pdf_img_height), Image.Resampling.LANCZOS)
        all_pdf_dict = []
        glyph_resolver = PdfGlyphResolver(pdf_bytes)
        try:
            with PyPDFium2Parser.lock:
                pdf_page_count = len(pdf_doc_list)
            if page_ocr_enabled is not None and len(page_ocr_enabled) != pdf_page_count:
                raise ValueError("Pagination mapping count differs from the PDF page count")
            for page_index in range(pdf_page_count):
                use_ocr = _ocr_enable if page_ocr_enabled is None else page_ocr_enabled[page_index]
                pdf_page = None
                try:
                    with PyPDFium2Parser.lock:
                        pdf_page = pdf_doc_list[page_index]
                    # 获取pdf的文字和图片的字典对象
                    page_dict = get_page(pdf_page, glyph_resolver=glyph_resolver, page_index=page_index)
                    if native_layout_pages is not None and page_index < len(native_layout_pages):
                        native_blocks = native_layout_pages[page_index]
                        if use_ocr and not page_dict['blocks']:
                            # Scanned pages have no native text geometry. Supply an OCR region,
                            # rather than classifying the entire scan as an unread image.
                            native_blocks = [{"type": "text", "bbox": [0, 0, 1, 1], "content": ""}]
                        page_dict['_docvortex_layout'] = native_blocks
                        page_dict['_docvortex_ocr'] = use_ocr
                        page_dict['_source_page_index'] = page_index
                    if use_docvortex_table and not use_ocr and page_dict['blocks']:
                        page_dict['_source_pdf_bytes'] = pdf_bytes
                        page_dict.setdefault('_source_page_index', page_index)
                    if not use_ocr and page_dict['blocks'] and (
                        not use_docvortex_table or (table_config or {}).get('fallback_model_type')
                    ):
                        from rapid_doc.utils.pdf_text_tool import get_page_vector_lines
                        page_dict['vector_lines'] = get_page_vector_lines(pdf_page)
                    if page_dict['blocks']:
                        page_dict['ori_image_list'] = get_ori_image(
                            pdf_page, decode=need_original_pixels
                        ) # 从 PDF 中提取所有原始图片；默认仅取 bbox 元数据
                    else:
                        page_dict['ori_image_list'] = [] # 提取不到文字视为扫描版，不需要提取图片
                    all_pdf_dict.append(page_dict)
                finally:
                    close_pdfium_child(pdf_page)
        except Exception:
            # 本轮不会返回这些图片，立即释放 PIL/native 缓冲区。
            for image_dict in images_list:
                pil_image = image_dict.get('img_pil')
                if pil_image is not None:
                    pil_image.close()
            for page_dict in all_pdf_dict:
                for image_dict in page_dict.get('ori_image_list', []):
                    pil_image = image_dict.get('pil_image')
                    if pil_image is not None:
                        pil_image.close()
            raise
        finally:
            close_pdfium_document(pdf_doc_list)

        all_image_lists.append(images_list)
        all_pdf_docs.append(all_pdf_dict)
        for page_idx in range(len(images_list)):
            img_dict = images_list[page_idx]
            all_pages_info.append((
                pdf_idx, page_idx,
                img_dict['img_pil'], img_dict['scale'],
                _ocr_enable if page_ocr_enabled is None else page_ocr_enabled[page_idx], _lang,
            ))

    # 准备批处理
    images_with_extra_info = [(info[2], info[3], info[4], info[5], all_pdf_docs[info[0]][info[1]]) for info in all_pages_info]
    batch_size = min_batch_inference_size
    batch_images = [
        images_with_extra_info[i:i + batch_size]
        for i in range(0, len(images_with_extra_info), batch_size)
    ]

    # 执行批处理
    results = []
    processed_images_count = 0
    for index, batch_image in enumerate(batch_images):
        processed_images_count += len(batch_image)
        logger.info(
            f'Batch {index + 1}/{len(batch_images)}: '
            f'{processed_images_count} pages/{len(images_with_extra_info)} pages'
        )
        batch_results = batch_image_analyze(batch_image, formula_enable, table_enable, layout_config, ocr_config, formula_config, table_config, checkbox_config, image_config)
        results.extend(batch_results)

    for document_pages in all_pdf_docs:
        for page_dict in document_pages:
            page_dict.pop('_docvortex_layout', None)
            page_dict.pop('_docvortex_ocr', None)
            page_dict.pop('_docvortex_table_page', None)
            page_dict.pop('_source_pdf_bytes', None)
            page_dict.pop('_source_page_index', None)

    # 构建返回结果
    infer_results = []

    for _ in range(len(pdf_bytes_list)):
        infer_results.append([])

    for i, page_info in enumerate(all_pages_info):
        pdf_idx, page_idx, pil_img, _, _, _ = page_info
        result = results[i]

        page_info_dict = {'page_no': page_idx, 'width': pil_img.width, 'height': pil_img.height}
        source_page = all_pdf_docs[pdf_idx][page_idx]
        quarter_turns = source_page.pop("_layout_quarter_turns", 0)
        if quarter_turns:
            page_info_dict["_layout_quarter_turns"] = quarter_turns
        if source_page.pop("_layout_preserve_v4_regions", False):
            page_info_dict["_layout_preserve_v4_regions"] = True
        page_dict = {'layout_dets': result, 'page_info': page_info_dict}

        infer_results[pdf_idx].append(page_dict)

    if pdf_pages_batch:
        return infer_results, all_image_lists, all_pdf_docs, lang_list, ocr_enabled_list, file_end_list
    else:
        return infer_results, all_image_lists, all_pdf_docs, lang_list, ocr_enabled_list

def batch_image_analyze(
        images_with_extra_info: List[Tuple[Image.Image, float, bool, str, dict]],
        formula_enable=True,
        table_enable=True,
        layout_config=None,
        ocr_config=None,
        formula_config=None,
        table_config=None,
        checkbox_config=None, image_config=None):

    from .batch_analyze import BatchAnalyze

    model_manager = ModelSingleton()

    # The table model is built lazily from BatchAnalyze's config (after the
    # native table route declines a table), so the engine selection has to be
    # in these dicts before BatchAnalyze copies them, not only in
    # custom_model_init.
    layout_config, ocr_config, formula_config, table_config = _apply_engine_env(
        layout_config, ocr_config, formula_config, table_config
    )

    batch_ratio = 1
    device = get_device()

    if device == 'openvino_gpu':
        from ...model.layout.rapid_layout_self import EngineType as LayoutEngineType
        from ...model.table.rapid_table_self import EngineType as TableEngineType
        from rapidocr import EngineType as OCREngineType

        # Inject OpenVINO GPU config before BatchAnalyze so that ALL code
        # paths (including _process_single_table → get_atom_model) use it.
        if layout_config is None:
            layout_config = {}
        layout_config.setdefault('engine_type', LayoutEngineType.OPENVINO)
        layout_cfg = layout_config.setdefault('engine_cfg', {})
        layout_cfg.setdefault('device', 'GPU')
        layout_cfg.setdefault('performance_hint', 'THROUGHPUT')
        layout_cfg.setdefault('performance_num_requests', 4)

        if ocr_config is None:
            ocr_config = {}
        ocr_config.setdefault('Det.engine_type', OCREngineType.OPENVINO)
        ocr_config.setdefault('Rec.engine_type', OCREngineType.OPENVINO)
        ocr_config.setdefault('Cls.engine_type', OCREngineType.OPENVINO)
        ocr_config.setdefault('Det.device', 'GPU')
        ocr_config.setdefault('Rec.device', 'GPU')
        ocr_config.setdefault('Cls.device', 'GPU')
        # GPU 上增加 OCR batch 大小，让小模型也能充分利用 GPU 吞吐
        ocr_config.setdefault('Det.rec_batch_num', 32)
        ocr_config.setdefault('Rec.rec_batch_num', 32)
        ocr_config.setdefault('Cls.cls_batch_num', 32)

        if table_config is None:
            table_config = {}
        table_config.setdefault('engine_type', TableEngineType.OPENVINO)
        table_cfg = table_config.setdefault('engine_cfg', {})
        # Keep table inference on the GPU by default. A single process-wide
        # Core plus one shared OCR engine keeps the GPU context stable; set
        # RAPID_DOC_TABLE_CPU=1 only as a diagnostic/fallback.
        table_device = 'CPU' if os.getenv('RAPID_DOC_TABLE_CPU') == '1' else 'GPU'
        table_cfg.setdefault('device', table_device)
        table_config.setdefault('wireless_device', table_device)
        table_cfg.setdefault('performance_hint', 'THROUGHPUT')
        table_cfg.setdefault('performance_num_requests', 4)

        # The persistent GPU blob cache is opt-in: a stale or partially written
        # blob makes the plugin return empty OCR detections (see
        # openvino_core.get_gpu_cache_dir).  In-memory shape buckets remain.
        from ...utils.openvino_core import get_gpu_cache_dir
        cache_dir = get_gpu_cache_dir()
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            layout_cfg.setdefault('cache_dir', cache_dir)
            table_cfg.setdefault('cache_dir', cache_dir)
            logger.info(f'OpenVINO GPU cache dir: {cache_dir}')

        # batch_ratio 固定为 1：OpenVINO 各模型的输入张量和激活池都随
        # batch 线性增长并驻留，放大 batch 会同步放大整条 GPU 管线的
        # 内存峰值（iGPU 共享内存下直接计入系统内存，8 倍放大曾导致
        # 64 页大文档 OOM）。batch_ratio=1 + det 显存预算限制已在
        # test2.pdf 全流程验证：峰值 9.3GB，系统可用内存全程 ≥3.7GB。
        # 吞吐可通过 Det.rec_batch_num 等 batch 配置单独调节。
        batch_ratio = 1

    if str(device).startswith('npu'):
        try:
            import torch_npu
            if torch_npu.npu.is_available():
                torch_npu.npu.set_compile_mode(jit_compile=False)
        except Exception as e:
            raise RuntimeError(
                "NPU is selected as device, but torch_npu is not available. "
                "Please ensure that the torch_npu package is installed correctly."
            ) from e

    if str(device).startswith('npu') or str(device).startswith('cuda'):
        if str(device).startswith('npu'):
            # onnxruntime-cann要在torch-npu之前初始化
            vram = int(os.getenv('MINERU_VIRTUAL_VRAM_SIZE', -1))
        else:
            vram = get_vram(device)
        if vram is not None and vram > 0:
            gpu_memory = int(os.getenv('MINERU_VIRTUAL_VRAM_SIZE', round(vram)))
            if gpu_memory >= 16:
                batch_ratio = 16
            elif gpu_memory >= 12:
                batch_ratio = 8
            elif gpu_memory >= 8:
                batch_ratio = 4
            elif gpu_memory >= 6:
                batch_ratio = 2
            else:
                batch_ratio = 1
            logger.info(f'gpu_memory: {gpu_memory} GB, batch_ratio: {batch_ratio}')
        else:
            # Default batch_ratio when VRAM can't be determined
            batch_ratio = 1
            logger.info(f'Could not determine GPU memory, using default batch_ratio: {batch_ratio}')

    batch_model = BatchAnalyze(model_manager, batch_ratio, formula_enable, table_enable, layout_config, ocr_config, formula_config, table_config, checkbox_config, image_config)
    results = batch_model(images_with_extra_info)

    clean_memory(get_device())

    return results
