"""Measure YOLO stage sensitivity and select a width/depth pruning plan."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from ..core.metrics import within_map_drop
from ..core.run_manager import write_json
from .dependency_pruning import _protected_stages, _stage_candidates, prune_detector_dependency_aware


_PROBE_PERCENTAGES = (12, 25, 37, 50)


def _residual_blocks(model: Any) -> list[str]:
    from ultralytics.nn.modules.block import Bottleneck

    return [
        f"model.{index}.{name}"
        for index, stage in enumerate(list(model.model)[:-1])
        for name, block in stage.named_modules()
        if name and type(block) is Bottleneck and block.add
        and block.cv1.conv.in_channels == block.cv2.conv.out_channels
    ]


def _probe_counts(width: int, alignment: int) -> list[int]:
    maximum = (width // 2 // alignment) * alignment
    if maximum == 0:
        return []
    return sorted({max(alignment, width * percent // (100 * alignment) * alignment)
                   for percent in _PROBE_PERCENTAGES})


def _rank(record: Mapping[str, Any]) -> tuple[float, float, int]:
    return record["paired_gain"], record["map50_95"], -record["parameter_count"]


def search_detector(
    detector: Any,
    config: Mapping[str, Any],
    run_dir: Path,
    baseline_map: float,
    calibrate: Callable[[Any, str], None],
    evaluate: Callable[[Any, str], Mapping[str, Any]],
    benchmark: Callable[[Any, Any], Mapping[str, Any]],
) -> tuple[Any, dict[str, Any]]:
    import torch

    section = config["compression"]["structured"]
    limit = int(section.get("search_candidates", 8))
    minimum = float(section.get("min_latency_gain", 0.05))
    max_drop = float(section.get("max_map50_95_drop", 0.05))
    alignment = int(section.get("channel_round", 8))
    max_layers = int(section.get("max_pruned_layers", 6))
    if not 1 <= limit <= 32 or not 0 < minimum < 1 or not 0 <= max_drop <= 1:
        raise ValueError("速度搜索要求 search_candidates 为 1–32、min_latency_gain 为 (0,1)、精度容许下降为 [0,1]。")
    if alignment < 1 or max_layers < 1 or not math.isfinite(baseline_map):
        raise ValueError("速度搜索需要正的通道对齐数、组合层数和有效的基线 mAP。")

    model = detector.model
    parameters = sum(parameter.numel() for parameter in model.parameters())
    protected = _protected_stages(section)
    stages = {index: int(layer.out_channels) for index, layer in _stage_candidates(model, include_block_outputs=True)
              if index not in protected}
    widths = sum(stages.values())
    blocks = [path for path in reversed(_residual_blocks(model)) if int(path.split(".")[1]) not in protected]
    report = run_dir / "latency-search.json"
    records = []
    stage_results = {index: {"stage": index, "module": type(model.model[index]).__name__,
                             "original_channels": width, "coarse_counts": _probe_counts(width, alignment)}
                     for index, width in stages.items()}
    excluded_stages = [{"stage": index, "module": type(block).__name__,
                        "reason": "protected" if index in protected else "unsupported_output"}
                       for index, block in enumerate(model.model) if index not in stages]
    tested = set()
    best_model = best_record = None
    baseline_gradients = None

    def save_report():
        write_json(report, {
            "baseline_map50_95": baseline_map,
            "min_latency_gain": minimum,
            "max_map50_95_drop": max_drop,
            "protected_stages": sorted(protected),
            "excluded_stages": excluded_stages,
            "stage_sensitivity": list(stage_results.values()),
            "combination_budget": limit,
            "candidates": records,
            "selected_for_recheck": best_record["name"] if best_record else None,
            "recommendation": best_record,
        })

    def trial(plan: dict[int, int], removed_blocks: tuple[str, ...], phase: str) -> dict[str, Any]:
        nonlocal best_model, best_record
        tested.add((tuple(sorted(plan.items())), removed_blocks))
        name = f"search-{len(records) + 1}"
        record = {
            "name": name,
            "phase": phase,
            "root_stage": next(iter(plan)) if len(plan) == 1 else None,
            "stage_plan": [{"stage": index, "requested_channels": count, "original_channels": stages[index],
                            "requested_ratio": count / stages[index]} for index, count in sorted(plan.items())],
            "removed_blocks": list(removed_blocks),
        }
        records.append(record)
        print(f"[智能剪枝] {name} {phase}: stages={plan}, blocks={removed_blocks}", flush=True)

        first_stage = True

        def calibrate_trial(model, method):
            nonlocal baseline_gradients, first_stage
            if not first_stage:
                calibrate(model, method)
                return
            first_stage = False
            # Every trial starts from the same checkpoint. After the first edit,
            # refresh gradients on the modified model before pruning another stage.
            if baseline_gradients is None:
                calibrate(model, method)
                baseline_gradients = {name: parameter.grad.detach().to(device="cpu", copy=True)
                                      for name, parameter in model.named_parameters() if parameter.grad is not None}
            else:
                for name, parameter in model.named_parameters():
                    gradient = baseline_gradients.get(name)
                    parameter.grad = gradient.to(device=parameter.device, copy=True) if gradient is not None else None

        try:
            candidate = copy.deepcopy(detector)
            if plan:
                candidate.model, details = prune_detector_dependency_aware(
                    candidate.model, config, run_dir, method="taylor",
                    calibrate=calibrate_trial if calibrate is not None else None,
                    stage_channels=plan,
                )
                record.update(pruned_layers=details["pruned_layers"])
                applied = {item["layer_index"]: item["channels_pruned"] for item in details["pruned_layers"]}
                if applied != plan:
                    raise ValueError("依赖图未完整应用候选方案的通道数。")
                candidate.model.cpu()
            for path in removed_blocks:
                candidate.model.set_submodule(path, torch.nn.Identity())
            record["parameter_count"] = sum(parameter.numel() for parameter in candidate.model.parameters())
            if record["parameter_count"] >= parameters:
                raise ValueError("候选没有实际减少参数。")
            record["parameter_reduction"] = 1 - record["parameter_count"] / parameters
            record["root_channel_reduction"] = sum(plan.values()) / widths if widths else 0.0
            accuracy = float(evaluate(copy.deepcopy(candidate), name)["evaluation_map50_95"])
            if not math.isfinite(accuracy):
                raise ValueError("候选 mAP50–95 无效。")
            record["map50_95"] = accuracy
            record["map50_95_drop"] = baseline_map - accuracy
            if not within_map_drop(record["map50_95_drop"], max_drop):
                record["status"] = "rejected_accuracy"
                return record
            timing = benchmark(detector, candidate)
            if not all(math.isfinite(timing[key]) for key in ("paired_gain", "candidate_p95", "baseline_p95")):
                raise ValueError("候选测速结果无效。")
            record.update(timing)
            if timing["paired_gain"] < minimum or timing["candidate_p95"] > timing["baseline_p95"]:
                record["status"] = "rejected_latency"
                return record
            record["status"] = "qualified"
            if best_record is None or _rank(record) > _rank(best_record):
                best_model, best_record = candidate, record
        except (ValueError, RuntimeError, AssertionError, IndexError) as error:
            record.update(status="failed", error=str(error))
        finally:
            save_report()
        return record

    ranked_stages = []
    for index, summary in stage_results.items():
        coarse = summary["coarse_counts"]
        measured = [(count, trial({index: count}, (), "sensitivity")) for count in coarse]
        usable = [(count, record) for count, record in measured if "paired_gain" in record]
        if not usable:
            summary["status"] = "no_usable_probe" if coarse else "below_channel_alignment"
            continue
        center, fastest = max(usable, key=lambda item: _rank(item[1]))
        counts = list(coarse)
        if center == coarse[-1] and fastest["paired_gain"] > 0:
            for percent in (62, 75):
                count = stages[index] * percent // (100 * alignment) * alignment
                if count > counts[-1]:
                    counts.append(count)
                    record = trial({index: count}, (), "extension")
                    if "paired_gain" in record:
                        usable.append((count, record))
            center, _ = max(usable, key=lambda item: _rank(item[1]))
        position = counts.index(center)
        neighbors = counts[max(0, position - 1):position] + counts[position + 1:position + 2]
        midpoints = sorted({(center + count) // (2 * alignment) * alignment for count in neighbors} - set(counts))
        for count in midpoints:
            record = trial({index: count}, (), "refinement")
            if "paired_gain" in record:
                usable.append((count, record))
        best_count, fastest = max(usable, key=lambda item: _rank(item[1]))
        conservative_count, _ = max(usable, key=lambda item: (item[1]["map50_95"], -item[0]))
        summary.update(status="measured", best_probe=fastest["name"], best_count=best_count)
        ranked_stages.append((index, best_count, conservative_count, _rank(fastest)))

    depth = tuple(blocks[:2])
    depth_records = [trial({}, plan, "depth") for plan in dict.fromkeys([depth] + [(block,) for block in depth]) if plan]
    measured_depth = [record for record in depth_records if "paired_gain" in record]
    ranked_stages.sort(key=lambda item: item[3], reverse=True)
    mix = []
    if ranked_stages and measured_depth:
        index, count, _, _ = ranked_stages[0]
        mix.append(({index: count}, tuple(max(measured_depth, key=_rank)["removed_blocks"])))
    cap = min(max_layers, len(ranked_stages))
    plans = []
    for size in dict.fromkeys([cap, *range(2, cap)]):
        if size < 2:
            continue
        group = ranked_stages[:size]
        plans.extend([({index: count for index, count, _, _ in group}, ()),
                      ({index: safe for index, _, safe, _ in group}, ())])
    combinations = 0
    for plan, removed_blocks in plans[:2] + mix + plans[2:]:
        if combinations >= limit:
            break
        if (tuple(sorted(plan.items())), removed_blocks) not in tested:
            trial(plan, removed_blocks, "combination")
            combinations += 1

    save_report()
    if best_record is None:
        raise ValueError(f"没有候选同时通过精度和延迟门禁，建议保留原模型。候选记录：{report}")
    return best_model, {"method": "latency_search", "search_report_path": str(report),
                        "search_winner": best_record, "parameter_reduction": best_record["parameter_reduction"],
                        "root_channel_reduction": best_record["root_channel_reduction"]}
