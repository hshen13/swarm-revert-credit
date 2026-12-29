"""Report Amendment 35 in registration order, including partial blocks."""

import argparse
from statistics import mean

from . import ours_a35 as a35
from .information import Bootstrap
from .ours_a25_report import paired, task_metrics
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

PREDICTIONS = {1: (1, 2, 3, 4, 5), 2: (6,), 3: (7, 8, 9)}


def prediction(values, passed):
    return {"values": values, "status": "met" if passed else "missed"}


def predictions(block, rows):
    result = {f"V{number}": {"values": {}, "status": "n/a"} for number in PREDICTIONS[block]}
    direct = rows.get("direct-4096", {}).get("H300")
    default = rows.get("default-4096", {}).get("H300")
    if block == 1:
        if direct:
            result["V4"] = prediction({"EM": direct["em"]}, abs(direct["em"] - .323) <= .02)
        if default:
            em, cut, time = (default[field] for field in ("em", "cut_share", "mean_seconds"))
            delta = default["paired_s_minus_reference"]
            new_cut_em = default["previously_cut_em"]
            result["V1"] = prediction({"EM": em, "cut share": cut}, .47 <= em <= .57 and cut <= .05)
            result["V2"] = prediction({"S minus reference": delta}, -.16 <= delta["mean"] <= -.04
                                      and delta["ci95"][1] < 0)
            result["V5"] = prediction({"EM on previously cut": new_cut_em,
                                       "previously cut": default["previously_cut"]}, new_cut_em >= .30)
            if "s_time_over_reference" in default:
                ratio = default["s_time_over_reference"]["raw"]
                result["V3"] = prediction({"reference seconds": time, "S time / reference time": ratio},
                                          time >= 7.1 and ratio <= .20)
    elif block == 2:
        if direct and default:
            result["V6"] = prediction({"direct EM": direct["em"], "default EM": default["em"]},
                                      abs(direct["em"] - .517) <= .01 and .56 <= default["em"] <= .62)
    else:
        if direct:
            result["V7"] = prediction({"EM": direct["em"], "cut share": direct["cut_share"]},
                                      .52 <= direct["em"] <= .66 and direct["cut_share"] <= .10)
        if default:
            result["V8"] = prediction({"EM": default["em"], "cut share": default["cut_share"]},
                                      .53 <= default["em"] <= .67 and default["cut_share"] <= .10)
            delta = default["paired_s_minus_reference"]
            result["V9"] = prediction({"S minus reference": delta},
                                      delta["mean"] <= -.05 and delta["ci95"][1] < 0)
    return result


def timing(anchor, reference, ids):
    def average(data, normalize=False):
        return mean(data["tasks"][key]["seconds"] /
                    (data["probe_seconds_per_step"][data["tasks"][key]["block"] - 1] if normalize else 1)
                    for key in ids)

    return {"raw": average(anchor) / average(reference),
            "probe_normalized": average(anchor, True) / average(reference, True)}


def summarize(block, label, split, ids):
    path = a35.folder(block, label) / split / "a25_summary.json"
    if not path.is_file():
        return None
    summary = read(path)
    if list(summary["tasks"]) != ids:
        raise ValueError(f"{path}: order differs from the staged split")
    result = {**task_metrics(summary), "questions": len(ids), "mean_seconds": summary["mean_seconds"],
              "mean_completion_tokens": mean(row["completion_tokens"] for row in summary["tasks"].values()),
              "inputs": [source(path)]}
    saved = a35.saved_folder(block, label, split)
    if saved is not None and (original := saved / "a25_summary.json").is_file():
        old = read(original)
        cut = [key for key in ids if old["tasks"][key]["cut_calls"]]
        result.update(previously_cut=len(cut),
                      previously_cut_em=mean(summary["tasks"][key]["em"] for key in cut) if cut else None)
        result["inputs"].append(source(original))

    saved_s = a35.saved_folder(block, "S u8", split)
    original_s = saved_s / "a25_summary.json"
    if original_s.is_file():
        saved_em = {key: row["em"] for key, row in read(original_s)["tasks"].items()}
        result["inputs"].append(source(original_s))
    else:
        # A25 E1 covered H300. The registered dev50 anchor is the Stage D evaluation.
        items = a35.items_for(a35.BLOCKS[block][1])[split]
        files = [a35.row_file(saved_s, item) for item in items]
        saved_em = {row["problem"]: row["em"] for row in map(read, files)}
        result["inputs"].extend(map(source, files))
    result["registered_s_em"] = mean(saved_em[key] for key in ids)
    if label != "S u8" and split == "H300":
        result["paired_s_minus_reference"] = paired(
            Bootstrap.create(ids, seed=a35.SEED), saved_em,
            {key: row["em"] for key, row in summary["tasks"].items()})
        anchor = a35.folder(block, "S u8") / split / "a25_summary.json"
        if anchor.is_file():
            result["s_time_over_reference"] = timing(read(anchor), summary, ids)
            result["inputs"].append(source(anchor))
    return result


def gather(plan, block):
    cell = plan["blocks"][str(block)]
    rows = {}
    for label in cell["order"]:
        rows[label] = {split: value for split, ids in cell["splits"].items()
                       if (value := summarize(block, label, split, ids)) is not None}
    saved = {label: {split: sum((a35.folder(block, label) / split / f"{key.replace(':', '_')}.json").is_file()
                               for key in ids)
                     for split, ids in cell["splits"].items()} for label in cell["order"]}
    ledger = a35.OUT / f"block_{block}" / "gpu_holds.json"
    holds = [{"seconds": int((end - start).total_seconds()) + 1, "log": str(path.relative_to(ROOT)),
              "start": start.isoformat(), "end": end.isoformat()}
             for path, start, end in gpu_holds(ROOT / "logs", f"a35_b{block}_*_link*.log")]
    if not ledger.is_file() or read(ledger) != holds:
        write_json(ledger, holds)
    return {"base": cell["base"], "benchmark": cell["benchmark"], "order": cell["order"], "rows": rows,
            "predictions": predictions(block, rows), "gpu_holds": source(ledger), "saved_questions": saved,
            "gpu_lock_seconds": sum(hold["seconds"] for hold in holds)}


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, dict):
        lo, hi = value["ci95"]
        return f'{value["mean"]:+.3f} [{lo:+.3f}, {hi:+.3f}]'
    return str(value) if isinstance(value, int) else f"{value:.3f}"


def render(blocks, capped_block=None):
    lines = ["## Amendment 35", ""]
    for block, data in blocks.items():
        lines += [f'### Block {block} · {data["base"]} · {data["benchmark"]}', "",
                  f'Execution order was {", ".join(data["order"])}. '
                  f'The block used {data["gpu_lock_seconds"]:,} GPU-lock seconds.', "",
                  "| Row | Split | Questions | EM | F1 | Cut share | Unparsable share | Completion tokens | s/question | Registered S EM | S minus reference EM [95% CI] | Previously cut | EM on previously cut | S time / reference | Probe-normalized |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
        for label in data["order"]:
            for split in a35.SPLITS:
                row = data["rows"][label].get(split)
                if row is None:
                    saved = data["saved_questions"][label][split]
                    lines.append(f"| {label} | {split} | {saved} saved |" + " — |" * 12)
                    continue
                columns = [row.get(field) for field in ("questions", "em", "f1", "cut_share", "unparsable_share",
                           "mean_completion_tokens", "mean_seconds", "registered_s_em", "paired_s_minus_reference",
                           "previously_cut", "previously_cut_em")]
                ratio = row.get("s_time_over_reference", {})
                lines.append(f"| {label} | {split} | " +
                             " | ".join(map(fmt, [*columns, ratio.get("raw"), ratio.get("probe_normalized")])) + " |")
        if int(block) == 1:
            lines += ["", "The original E1 reference calls cover H300. The dev50 references use requests rendered "
                      "with the original settings and the registered development list."]
        if block == capped_block:
            lines += ["", "The 10 GPU-hour cap ended this block. Saved counts for unfinished splits appear in the table."]
        lines += ["", "| Prediction | Observed | Result |", "| --- | --- | --- |"]
        for key, value in data["predictions"].items():
            observed = ", ".join(f"{name} {fmt(measure)}" for name, measure in value["values"].items()) or "—"
            lines.append(f'| {key} | {observed} | {value["status"]} |')
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("through", type=int, choices=a35.BLOCKS)
    parser.add_argument("--cap-reached", action="store_true")
    args = parser.parse_args()
    plan_path = a35.OUT / "plan.json"
    plan = read(plan_path)
    blocks = {str(block): gather(plan, block) for block in range(1, args.through + 1)}
    result = {"blocks": blocks, "cap_reached": args.cap_reached, "inputs": [source(plan_path), source(a35.CHECK),
              source(ROOT / "code/swarm/ours_a35_report.py"), source(ROOT / "code/swarm/ours_a35.py")]}
    write_json(a35.OUT / "summary.json", result)
    machine = ROOT / "results/report_data.json"
    write_json(machine, {**read(machine), "amendment_35": result})
    for filename, selected in (("TRAIN_A13_REPORT.md", ("1",)), ("GRID_REPORT.md", ("2", "3"))):
        subset = {key: blocks[key] for key in selected if key in blocks}
        if not subset:
            continue
        report = ROOT / filename
        original = report.read_text()
        before, _, after = original.partition("\n## Amendment 35\n")
        following = after.find("\n## ")
        capped_block = str(args.through) if args.cap_reached else None
        updated = (before.rstrip() + "\n\n" + render(subset, capped_block) +
                   (after[following:] if following >= 0 else ""))
        if updated != original:
            report.write_text(updated)


if __name__ == "__main__":
    guarded(main)
