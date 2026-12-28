"""ONNX compatibility preparation for the in-process SYCL executor.

The SYCL ONNX executor covers the operators the document pipeline needs, but
some newer models use FP16 constants or a handful of canonical constructs
(Size inside a Loop body, ReduceMax without an axes list) that the executor
does not implement.  Prepare a temporary FP32/compatible ONNX copy at session
load so the model can still run through sycl-infer without changing the
model download cache.
"""
from __future__ import annotations

import atexit
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_PREPARED: Dict[Tuple[str, int, int], str] = {}
_TEMP_FILES = []


def _cleanup() -> None:
    for path in _TEMP_FILES:
        try:
            os.unlink(path)
        except OSError:
            pass


atexit.register(_cleanup)


def _contains_fp16_or_rewrites(graph: Any, tensorproto: Any, attrproto: Any) -> Tuple[bool, bool, bool]:
    fp16 = False
    has_size = False
    has_reduce_axes = False
    for init in graph.initializer:
        if init.data_type == tensorproto.FLOAT16:
            fp16 = True
            break
    if not fp16:
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == attrproto.TENSOR and attr.t.data_type == tensorproto.FLOAT16:
                    fp16 = True
                    break
            if fp16:
                break
    for node in graph.node:
        if node.op_type == "Size":
            has_size = True
        if node.op_type in ("ReduceMax", "ReduceMin", "ReduceMean", "ReduceSum"):
            has_axes_attr = any(a.name == "axes" for a in node.attribute)
            has_axes_input = len(node.input) > 1 and bool(node.input[1])
            if not has_axes_attr and not has_axes_input:
                has_reduce_axes = True
        for attr in node.attribute:
            if attr.type == attrproto.GRAPH:
                a, b, c = _contains_fp16_or_rewrites(attr.g, tensorproto, attrproto)
                fp16 |= a
                has_size |= b
                has_reduce_axes |= c
            elif attr.type == attrproto.GRAPHS:
                for sg in attr.graphs:
                    a, b, c = _contains_fp16_or_rewrites(sg, tensorproto, attrproto)
                    fp16 |= a
                    has_size |= b
                    has_reduce_axes |= c
    return fp16, has_size, has_reduce_axes


def _convert_fp16_graph(graph: Any, onnx: Any, numpy_helper: Any) -> bool:
    changed = False
    for init in graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init)
            new = numpy_helper.from_array(arr.astype("float32"), name=init.name)
            init.CopyFrom(new)
            changed = True
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == onnx.TensorProto.FLOAT16:
                arr = numpy_helper.to_array(attr.t)
                new = numpy_helper.from_array(arr.astype("float32"), name=attr.t.name or "")
                attr.t.CopyFrom(new)
                changed = True
            elif attr.type == onnx.AttributeProto.GRAPH:
                changed |= _convert_fp16_graph(attr.g, onnx, numpy_helper)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs:
                    changed |= _convert_fp16_graph(sg, onnx, numpy_helper)
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
            changed = True
    return changed


def _fold_gather_cast(graph: Any, consts: Dict[str, Any], onnx: Any,
                      numpy_helper: Any, inherited: Dict[str, Any]) -> bool:
    """Fold constant Gather/Cast chains (FP16 weight unpacking).

    The old sycl-infer constant folder evaluates Gather without a workspace
    (the executor only allocates one in the main run), and FP16 Gather is not
    implemented at all.  Once FP16 constants are FP32, unpacking a weight map
    is plain numpy.take(); doing it here leaves ordinary initializers for the
    executor and avoids that path entirely.
    """
    import numpy as np

    changed = False
    consts = dict(consts)
    for init in graph.initializer:
        consts.setdefault(init.name, numpy_helper.to_array(init))
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    for out in node.output:
                        consts[out] = numpy_helper.to_array(attr.t)
                elif attr.name == "value_int":
                    for out in node.output:
                        consts[out] = np.asarray(attr.i, dtype=np.int64)
                elif attr.name == "value_ints":
                    for out in node.output:
                        consts[out] = np.asarray(attr.ints, dtype=np.int64)
                elif attr.name == "value_float":
                    for out in node.output:
                        consts[out] = np.asarray(attr.f, dtype=np.float32)
                elif attr.name == "value_floats":
                    for out in node.output:
                        consts[out] = np.asarray(attr.floats, dtype=np.float32)

    graph_inputs = {i.name for i in graph.input}
    graph_outputs = {o.name for o in graph.output}
    kept = []
    for node in graph.node:
        has_subgraph = any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                           for a in node.attribute)
        if has_subgraph:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    changed |= _fold_gather_cast(attr.g, consts, onnx, numpy_helper, inherited)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        changed |= _fold_gather_cast(sg, consts, onnx, numpy_helper, inherited)
            kept.append(node)
            continue

        if len(node.output) != 1 or node.output[0] in graph_outputs:
            kept.append(node)
            continue
        out_name = node.output[0]
        inputs = list(node.input)
        if any(not name or name in graph_inputs for name in inputs):
            kept.append(node)
            continue

        def _value(name: str) -> Optional[Any]:
            if name in consts:
                return consts[name]
            if name in inherited:
                return inherited[name]
            return None

        vals = [_value(name) for name in inputs]
        result = None
        if node.op_type == "Gather" and len(vals) == 2 and vals[0] is not None and vals[1] is not None:
            axis = 0
            for attr in node.attribute:
                if attr.name == "axis":
                    axis = int(attr.i)
            data = vals[0]
            indices = vals[1]
            if data.ndim == 0:
                data = data.reshape(1)
            result = np.take(data, indices.astype(np.int64), axis=axis)
        elif node.op_type == "Cast" and len(vals) == 1 and vals[0] is not None:
            to = None
            for attr in node.attribute:
                if attr.name == "to":
                    to = int(attr.i)
            if to is not None:
                arr = vals[0]
                if to == onnx.TensorProto.BOOL:
                    result = (arr != 0).astype(np.bool_)
                else:
                    dtype = {
                        onnx.TensorProto.FLOAT: np.float32,
                        onnx.TensorProto.DOUBLE: np.float64,
                        onnx.TensorProto.FLOAT16: np.float16,
                        onnx.TensorProto.INT64: np.int64,
                        onnx.TensorProto.INT32: np.int32,
                        onnx.TensorProto.INT16: np.int16,
                        onnx.TensorProto.INT8: np.int8,
                        onnx.TensorProto.UINT8: np.uint8,
                        onnx.TensorProto.UINT16: np.uint16,
                        onnx.TensorProto.UINT32: np.uint32,
                        onnx.TensorProto.UINT64: np.uint64,
                    }.get(to)
                    if dtype is not None:
                        result = arr.astype(dtype)
        if result is None:
            kept.append(node)
            continue
        graph.initializer.append(numpy_helper.from_array(result, name=out_name))
        consts[out_name] = result
        changed = True

    if changed:
        del graph.node[:]
        graph.node.extend(kept)
    return changed


def _rewrite_size_and_reduce(graph: Any, onnx: Any, helper: Any, numpy_helper: Any) -> bool:
    import numpy as np

    changed = False
    graph_inputs = {i.name for i in graph.input}
    existing = {o for n in graph.node for o in n.output}
    existing |= {i.name for i in graph.initializer}
    existing |= graph_inputs

    def _fresh(base: str) -> str:
        i = 0
        name = base
        while name in existing:
            i += 1
            name = f"{base}_{i}"
        existing.add(name)
        return name

    new_nodes = []
    for node in graph.node:
        has_subgraph = any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                           for a in node.attribute)
        if has_subgraph:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    changed |= _rewrite_size_and_reduce(attr.g, onnx, helper, numpy_helper)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        changed |= _rewrite_size_and_reduce(sg, onnx, helper, numpy_helper)
            new_nodes.append(node)
            continue

        if node.op_type == "Size" and len(node.input) == 1 and len(node.output) == 1:
            inp = node.input[0]
            out = node.output[0]
            shape_out = _fresh(f"{out}_sycl_shape")
            idx_out = _fresh(f"{out}_sycl_idx")
            shape_node = helper.make_node("Shape", [inp], [shape_out], name=f"{out}_sycl_shape_node")
            const_node = helper.make_node(
                "Constant", [], [idx_out], name=f"{out}_sycl_idx_node",
                value=numpy_helper.from_array(np.asarray(0, dtype=np.int64)),
            )
            gather_node = helper.make_node(
                "Gather", [shape_out, idx_out], [out], axis=0, name=f"{out}_sycl_gather_node"
            )
            new_nodes.extend([const_node, shape_node, gather_node])
            changed = True
            continue

        if node.op_type in ("ReduceMax", "ReduceMin", "ReduceMean", "ReduceSum"):
            has_axes_attr = any(a.name == "axes" for a in node.attribute)
            has_axes_input = len(node.input) > 1 and bool(node.input[1])
            keepdims = 1
            for attr in node.attribute:
                if attr.name == "keepdims":
                    keepdims = int(attr.i)
            if not has_axes_attr and not has_axes_input and keepdims == 0 and node.input:
                # The SYCL shape function rejects an implicit axes list.
                # Flatten to a rank-1 vector first, then reduce axis 0.
                # Reshape([-1]) works for any input rank, including rank 0.
                flat_shape = _fresh(f"{node.output[0]}_sycl_flat_shape")
                flat_out = _fresh(f"{node.output[0]}_sycl_flat")
                axes_name = _fresh(f"{node.output[0]}_sycl_axes")
                graph.initializer.append(
                    numpy_helper.from_array(np.asarray([-1], dtype=np.int64), name=flat_shape)
                )
                graph.initializer.append(
                    numpy_helper.from_array(np.asarray([0], dtype=np.int64), name=axes_name)
                )
                new_nodes.append(helper.make_node(
                    "Reshape", [node.input[0], flat_shape], [flat_out],
                    name=f"{node.output[0]}_sycl_flatten",
                ))
                # Opset 18 takes axes as a second input; the old SYCL shape
                # reader accepts either that constant input or an attribute.
                new_attrs = [a for a in node.attribute if a.name not in ("axes", "keepdims")]
                rewritten = helper.make_node(
                    node.op_type, [flat_out, axes_name], list(node.output),
                    name=node.name or f"{node.output[0]}_sycl_reduce",
                    keepdims=0,
                )
                for a in new_attrs:
                    rewritten.attribute.append(a)
                new_nodes.append(rewritten)
                changed = True
                continue
        new_nodes.append(node)

    if changed:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return changed


def _rewrite_where(graph: Any, onnx: Any, helper: Any, numpy_helper: Any,
                   outer_consts: Dict[str, Any]) -> bool:
    """Rewrite Where(cond, scalar_const, scalar_const) as arithmetic.

    The SYCL Where kernel uses flat indexing without broadcasting, so a
    scalar branch (the formula decoder's attention penalty and zero) reads
    past its buffer.  cond is stored as a float 0/1 in SYCL (all boolean ops
    produce float); cond ? a : b is cond*(a-b)+b, and Add/Mul support scalar
    broadcasting.
    """
    import numpy as np

    consts = dict(outer_consts)
    for init in graph.initializer:
        consts[init.name] = numpy_helper.to_array(init)
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                for out in node.output:
                    consts[out] = numpy_helper.to_array(attr.t)
            elif attr.name == "value_float":
                for out in node.output:
                    consts[out] = np.asarray(attr.f, dtype=np.float32)

    existing = {o for n in graph.node for o in n.output}
    existing |= {i.name for i in graph.initializer}
    existing |= {i.name for i in graph.input}

    def _fresh(base: str) -> str:
        i = 0
        name = base
        while name in existing:
            i += 1
            name = f"{base}_{i}"
        existing.add(name)
        return name

    changed = False
    new_nodes = []
    for node in graph.node:
        has_subgraph = any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                           for a in node.attribute)
        if has_subgraph:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    changed |= _rewrite_where(attr.g, onnx, helper, numpy_helper, consts)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        changed |= _rewrite_where(sg, onnx, helper, numpy_helper, consts)
            new_nodes.append(node)
            continue
        if node.op_type == "Where" and len(node.input) == 3 and len(node.output) == 1:
            a = consts.get(node.input[1])
            b = consts.get(node.input[2])
            if (a is not None and b is not None and a.ndim == 0 and b.ndim == 0
                    and a.dtype.kind == "f" and b.dtype.kind == "f"):
                # Clamp non-finite mask values to large finite float32 scalars
                # so 0 * penalty does not become NaN in the arithmetic form.
                limit = float(np.finfo(np.float32).max)
                av = float(a)
                bv = float(b)
                if np.isnan(av) or np.isnan(bv):
                    new_nodes.append(node)
                    continue
                av = max(-limit, min(limit, av))
                bv = max(-limit, min(limit, bv))
                diff = np.float32(av - bv)
                if not np.isfinite(float(diff)):
                    diff = np.float32(np.sign(av - bv) * limit)
                out = node.output[0]
                cond_float = _fresh(f"{out}_sycl_cond")
                diff_name = _fresh(f"{out}_sycl_diff")
                mul_name = _fresh(f"{out}_sycl_mul")
                b_name = _fresh(f"{out}_sycl_b")
                new_nodes.append(helper.make_node(
                    "Constant", [], [diff_name],
                    value=numpy_helper.from_array(np.asarray(diff, dtype=np.float32)),
                    name=f"{out}_sycl_where_diff",
                ))
                new_nodes.append(helper.make_node(
                    "Constant", [], [b_name],
                    value=numpy_helper.from_array(np.asarray(bv, dtype=np.float32)),
                    name=f"{out}_sycl_where_b",
                ))
                new_nodes.append(helper.make_node(
                    "Cast", [node.input[0]], [cond_float], to=onnx.TensorProto.FLOAT,
                    name=f"{out}_sycl_where_cast",
                ))
                new_nodes.append(helper.make_node(
                    "Mul", [cond_float, diff_name], [mul_name],
                    name=f"{out}_sycl_where_mul",
                ))
                new_nodes.append(helper.make_node(
                    "Add", [mul_name, b_name], [out],
                    name=f"{out}_sycl_where_add",
                ))
                changed = True
                continue
        new_nodes.append(node)
    if changed:
        del graph.node[:]
        graph.node.extend(new_nodes)
    return changed


def prepare_onnx_for_sycl(path: str) -> str:
    """Return a model path the SYCL executor can run (possibly a temp copy)."""
    try:
        p = Path(path)
        stat = p.stat()
        key = (str(p.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        return path
    if key in _PREPARED:
        return _PREPARED[key]

    try:
        import onnx
        from onnx import helper, numpy_helper
    except Exception:
        return path

    try:
        model = onnx.load(str(p))
    except Exception:
        return path
    fp16, has_size, has_reduce = _contains_fp16_or_rewrites(
        model.graph, onnx.TensorProto, onnx.AttributeProto
    )
    if not (fp16 or has_size or has_reduce):
        _PREPARED[key] = path
        return path

    changed = False
    if fp16:
        if _convert_fp16_graph(model.graph, onnx, numpy_helper):
            changed = True
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except Exception:
        inferred = model

    try:
        if _fold_gather_cast(inferred.graph, {}, onnx, numpy_helper, {}):
            changed = True
        if _rewrite_size_and_reduce(inferred.graph, onnx, helper, numpy_helper):
            changed = True
        if _rewrite_where(inferred.graph, onnx, helper, numpy_helper, {}):
            changed = True
        if _fold_gather_cast(inferred.graph, {}, onnx, numpy_helper, {}):
            changed = True
    except Exception:
        return path

    if not changed:
        _PREPARED[key] = path
        return path

    fd, tmp_name = tempfile.mkstemp(prefix="sycl_flat_", suffix=".onnx")
    os.close(fd)
    try:
        onnx.save(inferred, tmp_name)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return path
    _TEMP_FILES.append(tmp_name)
    _PREPARED[key] = tmp_name
    return tmp_name
