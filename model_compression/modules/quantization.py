"""训练后动态 INT8 量化。"""

from __future__ import annotations

import copy
from typing import Any, Mapping


def quantize_dynamic_int8(model: Any, config: Mapping[str, Any] | None = None):
    """复制模型后对 Linear/LSTM/GRU 做动态 INT8 量化。

    动态量化通常对 CPU 推理更有帮助；模块会把实际处理的层数量写入元数据，
    不把“调用了量化 API”误报成性能提升。
    """

    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError("动态量化需要 PyTorch") from exc
    if (config or {}).get("dtype", "qint8") != "qint8":
        raise ValueError("动态 INT8 量化要求 compression.dtype 为 qint8")
    supported = {torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU, torch.nn.LSTMCell, torch.nn.GRUCell}
    mapping = torch.ao.quantization.get_default_dynamic_quant_module_mappings()
    quantized_types = tuple(mapping[layer] for layer in supported)
    before = sum(type(module) in supported for module in model.modules())
    if not before:
        raise ValueError("动态 INT8 量化未找到可转换的 Linear、LSTM、GRU 或循环单元")
    existing = sum(isinstance(module, quantized_types) for module in model.modules())
    source = copy.deepcopy(model).cpu().eval()
    # PyTorch replaces child modules. Wrap the root so a standalone layer is converted too.
    result = torch.ao.quantization.quantize_dynamic(
        torch.nn.Sequential(source),
        qconfig_spec=supported,
        dtype=torch.qint8,
        mapping=mapping,
        inplace=True,
    )[0]
    after = sum(isinstance(module, quantized_types) for module in result.modules()) - existing
    if after <= 0:
        raise RuntimeError("动态 INT8 量化未转换任何新层")
    return result, {"method": "dynamic_int8", "candidate_layer_count": before, "quantized_layer_count": after, "device": "cpu"}


__all__ = ["quantize_dynamic_int8"]
