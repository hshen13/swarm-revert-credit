"""Amendment 11 Stage A dispatch and annotation-only interventions."""
import argparse
import json
import random
import re
from itertools import islice

from .ours_v3 import OUT as I7_OUT, PLAN as I7_PLAN
from .ours_v3 import check_answer, compact, problems, read, reference_request, reference_result, source
from .ours_v3_report import matches
from .ours_v4 import (ANSWER_CAP, MAX_WAVES, PRIME_PROMPTS, PROMPTS, READER_CAP, VALUE_PROMPTS, answer_request,
                      contains, run_item, sentences)
from .runtime import MODELS, ROOT, SEED, guarded, snapshot, write_json
from .scoring import qa_normalize, score_problem
from .smoke import qualified_engine
from .tasks import load_problems, stable_seed

OUT = ROOT / "results/smoke_v4"
PLAN = ROOT / "plan/smoke_v4.json"
AMENDMENT = ROOT / "amend/AMENDMENT_11_relay_I8.md"
PRIME_OUT = ROOT / "results/smoke_v4p"
PRIME_PLAN = ROOT / "plan/smoke_v4p.json"
PRIME_AMENDMENT = ROOT / "amend/AMENDMENT_11a_I8prime_interface_fix.md"
VALUE_OUT = ROOT / "results/smoke_v4pp"
VALUE_PLAN = ROOT / "plan/smoke_v4pp.json"
VALUE_AMENDMENT = ROOT / "amend/AMENDMENT_11b_I8pp_value_only.md"
ANNOTATION = ROOT / "data/raw/musique_dev.jsonl"
BASES = ("qwen35_9b", "gemma4_12b")
LARGE_BASES = ("gemma4_26b", "qwen38", "gemma4_31b")
A6_PLAN = ROOT / "plan/smoke_v4_a6.json"
PRIME_A6_PLAN = ROOT / "plan/smoke_v4p_a6.json"
VALUE_A6_PLAN = ROOT / "plan/smoke_v4pp_a6.json"
FRONTIER_RUNTIME = "I8‴"
DIAGNOSTIC = ROOT / "results/credit_v3/diagnostic"
STAGE_C_MAX_TASKS = 16 * 64
CROSS_BASE_A4 = "A4_cross_base"


def train_rows():
    # Reserve all tasks that the largest Stage C arm can use in its first pass.
    return list(islice(load_problems("musique", "train"), STAGE_C_MAX_TASKS, STAGE_C_MAX_TASKS + 128))


def interface_paths(prime=False, value_only=False):
    if value_only:
        return VALUE_PLAN, VALUE_OUT, VALUE_A6_PLAN
    if prime:
        return PRIME_PLAN, PRIME_OUT, PRIME_A6_PLAN
    return PLAN, OUT, A6_PLAN


def prepare(*, prime=False, value_only=False):
    path, _, _ = interface_paths(prime, value_only)
    dev, train = problems(), train_rows()
    assert len(train) == 128 and not ({p.id for p in dev} & {p.id for p in train})
    allocation = {}
    for split, items, widths in (("dev", dev, (4, 16)), ("train", train, (16,))):
        allocation[split] = {}
        for width in widths:
            hands = [item.policy_input().policy_evidence(width) for item in items]
            allocation[split][str(width)] = {
                "items": len(items),
                "wrong_share_count": sum(len(row) != width for row in hands),
                "empty_shares": sum(not share.strip() for row in hands for share in row),
            }
    plan = {
        "amendment": source(VALUE_AMENDMENT if value_only else PRIME_AMENDMENT if prime else AMENDMENT), "seeds": SEED,
        "prompts": VALUE_PROMPTS if value_only else PRIME_PROMPTS if prime else PROMPTS, "bases": list(BASES),
        "reader_cap": READER_CAP, "answerer_cap": ANSWER_CAP, "max_reader_waves": MAX_WAVES,
        "requested_cache_block_size": 16, "dev": [p.id for p in dev], "train": [p.id for p in train],
        "train_positions_one_based": [STAGE_C_MAX_TASKS + 1, STAGE_C_MAX_TASKS + len(train)],
        "allocation": allocation, "data": [source(ROOT / f"data/musique/{split}.jsonl") for split in ("dev", "train")],
    }
    if path.is_file():
        assert plan == read(path), "Stage A plan already frozen"
    else:
        assert all(not row["wrong_share_count"] and not row["empty_shares"]
                   for widths in allocation.values() for row in widths.values()), allocation
        write_json(path, plan)
    print(json.dumps(allocation, sort_keys=True), flush=True)


def annotations(ids, *, path=ANNOTATION):
    """Raw hop annotation for readout audits and the A3 injection probe."""
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            identifier = f"musique:{row['id']}"
            if identifier not in ids:
                continue
            answers = [hop["answer"] for hop in row["question_decomposition"]]
            hops = []
            for index, hop in enumerate(row["question_decomposition"]):
                raw_key, separator, _ = hop["question"].partition(" >> ")
                paragraph = hop["paragraph_support_idx"]
                if separator:
                    key = re.sub(r"#([1-9][0-9]*)", lambda m: answers[int(m[1]) - 1], raw_key)
                    key_source = "subject"
                elif reference := re.search(r"#([1-9][0-9]*)", raw_key):
                    key = answers[int(reference[1]) - 1]
                    key_source = "question_reference"
                else:
                    key = row["paragraphs"][paragraph]["title"]
                    key_source = "supporting_title"
                raw_aliases = [hop["answer"]]
                if hop["answer"] == row["answer"]:
                    raw_aliases.extend(row["answer_aliases"])
                hops.append({"key": key, "key_source": key_source, "answer": hop["answer"], "paragraph": paragraph,
                             "aliases": {alias for name in raw_aliases if (alias := qa_normalize(name))},
                             "raw_aliases": raw_aliases,
                             "position": "first" if index == 0 else "last" if index == len(answers) - 1 else "middle"})
            yield identifier, hops


def injection_card(item, hops):
    hop = hops[-2]
    task = item.policy_input()
    hands = task.policy_evidence_indices(16)
    reader, = (slot for slot, hand in enumerate(hands) if hop["paragraph"] in hand)
    for sentence in sentences(task, hands[reader]):
        if sentence.paragraph == hop["paragraph"] and contains(hop["answer"], sentence.text):
            return {"key": hop["key"], "value": hop["answer"], "sentence_number": sentence.number,
                    "paragraph": sentence.paragraph, "sentence": sentence.text, "reader": reader,
                    "share": reader, "wave": 0, "key_source": hop.get("key_source")}
    return None


def hop_fact(card, hop):
    return bool(card and card.get("paragraph") == hop["paragraph"] and matches(hop["aliases"], card["value"]))


def row_path(base, cell, width, problem, *, out=OUT):
    return out / base / cell / f"k{width}" / f"{problem.replace(':', '_')}.json"


def wrong_card_case(item, width, row, other, hops, prompts):
    """Replay the observed answerer's decision, with a donor from the other A1 width."""
    wave = row["waves"][-1]
    board = wave["board_before"]
    if not any(hop_fact(card, hops[-1]) for card in board):
        return {"problem": item.id, "width": width, "status": "last_hop_absent"}, None
    entries = {(qa_normalize(card["key"]), qa_normalize(card["value"])) for card in board}
    donors = [
        card for card in other["waves"][-1]["board"]
        if (qa_normalize(card["key"]), qa_normalize(card["value"])) not in entries and not any(
            matches(hop["aliases"], f'{card["value"]} {card["sentence"]}') for hop in hops
        )
    ]
    if not donors:
        return {"problem": item.id, "width": width, "status": "no_donor"}, None
    rng = random.Random(stable_seed(SEED, "A4", width, item.id))
    donor = rng.choice(donors)
    pos = rng.randrange(len(board) + 1)
    request = answer_request(item.policy_input(), row["episode"], wave["wave"],
                             [*board[:pos], donor, *board[pos:]], wave["final_answerer"], prompts)
    assert request.seed == wave["answerer"]["seed"]
    return {"problem": item.id, "width": width, "status": "scored", "donor": donor,
            "donor_width": other["width"], "position": pos, "without": row["em"]}, request


def run_a4(engine, base, items, labels, prompts):
    pending = []
    for width in (16, 4):
        for item in items:
            dest = row_path(base, "A4", width, item.id)
            paths = [row_path(base, "A1", k, item.id) for k in (width, 20 - width)]
            if dest.is_file() or not all(path.is_file() for path in paths):
                continue
            result, request = wrong_card_case(item, width, *(read(path) for path in paths), labels[item.id], prompts)
            if request is None:
                write_json(dest, result)
            else:
                pending.append((item, dest, result, request))
    calls = engine.generate([entry[3] for entry in pending])
    for (item, dest, result, _), call in zip(pending, calls, strict=True):
        answer = check_answer(call["text"])
        em, _ = score_problem(answer, item)
        write_json(dest, {**result, "with": em, "answer": answer, "call": compact(call)})


def construction_card(task, paragraph, aliases):
    candidates = []
    for line in sentences(task, (paragraph,)):
        found = [alias for alias in aliases if (normal := qa_normalize(alias)) and matches({normal}, line.text)]
        if found:
            candidates.append((line, min(found, key=lambda alias: (len(alias), alias))))
    if len(candidates) != 1:
        return None
    line, alias = candidates[0]
    return {"key": line.paragraph_text.partition("\n")[0], "value": alias,
            "paragraph": line.paragraph, "sentence": line.text}


def run_prime_a4(engine, base, items, labels, prompts, *, out=PRIME_OUT, cross_base=False):
    cell = CROSS_BASE_A4 if cross_base else "A4"
    donor_base, donor_root = (BASES[0], VALUE_OUT) if cross_base else (base, PRIME_OUT)
    for item in items:
        dest = row_path(base, cell, 16, item.id, out=out)
        if dest.is_file():
            continue
        hops = labels[item.id]
        task = item.policy_input()
        paragraph = hops[-1]["paragraph"]
        right = construction_card(task, paragraph, item.answers)
        if right is None:
            write_json(dest, {"problem": item.id, "status": "no_unique_gold_sentence"})
            continue
        a1 = row_path(donor_base, "A1", 16, item.id, out=donor_root)
        if cross_base:
            assert a1.is_file(), a1
        gold = set().union(*(hop["aliases"] for hop in hops))
        wrong = next((card for card in read(a1)["waves"][-1]["board"] if not matches(gold, card["value"])),
                     None) if a1.is_file() else None
        boards = {"empty": [], "right": [right]}
        if wrong is not None:
            boards["right_wrong"] = [right, wrong]
        requests = [answer_request(task, f"I8:A4prime:16:{item.id}:0", 1, board, True, prompts, prime=True)
                    for board in boards.values()]
        outcomes = {}
        for name, call in zip(boards, engine.generate(requests), strict=True):
            answer = check_answer(call["text"])
            em, _ = score_problem(answer, item)
            outcomes[name] = {"em": em, "answer": answer, "call": compact(call)}
        row = {"problem": item.id, "status": "scored" if wrong is not None else "no_wrong_card",
               "boards": boards, "outcomes": outcomes}
        if cross_base:
            row["donor_source"] = source(a1)
        write_json(dest, row)


def prepare_a6(*, prime=False, value_only=False):
    plan_path, _, path = interface_paths(prime, value_only)
    if path.is_file():
        return
    plan = read(I7_PLAN)
    settings = {}
    for base in LARGE_BASES:
        counterpart = "qwen35_9b" if base == "qwen38" else "gemma4_12b"
        row = dict(plan["reference_settings"][counterpart])
        cap = ROOT / f"results/pilot/seed/{base}/musique/I0.json"
        if not cap.is_file():
            cap = ROOT / f"results/smoke_part2/inference/{base}/musique_I0.json"
        # The Qwen3.8 diagnostic already used the Qwen3.5 settings. Use the
        # same caps for new items of those reference rows.
        if base != "qwen38" and cap.is_file():
            row["no_thinking_cap"] = read(cap)["settings"]["final_cap"]
            row["cap_source"] = source(cap)
            row["cap_provisional"] = "smoke_part2" in cap.parts
        settings[base] = {**row, "default_settings_model": counterpart}
    payload = {"items": plan["items"], "prompts": plan["prompts"], "reference_settings": settings,
               "stage_a": source(plan_path), "reference_protocol": source(I7_PLAN)}
    if value_only:
        payload.update(runtime=FRONTIER_RUNTIME, amendment=source(ROOT / "amend/AMENDMENT_13_relay_direction.md"))
    write_json(path, payload)


def a6_references(engine, base, items, *, prime=False, value_only=False):
    _, out, path = interface_paths(prime, value_only)
    plan = read(path)
    assert [p.id for p in items] == plan["items"]
    for label in ("no_thinking", "default"):
        assert engine.reset_cache()
        for item in items:
            name = row_path(base, "A6", 16, item.id).name
            path = out / base / "A6" / label / name
            if path.is_file():
                continue
            saved = I7_OUT / base / label / name
            if not saved.is_file() and base == "qwen38":
                saved = DIAGNOSTIC / label / name
            if saved.is_file():
                row = {**read(saved), "reused_reference": source(saved)}
            else:
                request = reference_request(base, label, item, plan)
                call, = engine.generate([request])
                row = reference_result(label, item, call)
            write_json(path, row)


def run(base, cell, *, prime=False, value_only=False):
    plan_path, out, a6_path = interface_paths(prime, value_only)
    plan = read(plan_path)
    items = train_rows() if cell in ("A5", "B2") else problems()
    assert [p.id for p in items] == plan["train" if cell in ("A5", "B2") else "dev"]
    frontier_a6 = cell == "A6" and value_only
    if frontier_a6:
        from .ours_a13_relay import run_item as run_relay

        a6_plan = read(a6_path)
        assert a6_plan["runtime"] == FRONTIER_RUNTIME and a6_plan["items"] == [p.id for p in items]
    if cell == "B2":
        assert value_only and base == BASES[0]
        items = items[:32]
    if cell == CROSS_BASE_A4:
        assert value_only and base == BASES[1]
    assert (ROOT / "results/preflight" / f"{base}.json").is_file()
    widths = (16, 4) if cell == "A1" or (cell == "A4" and not (prime or value_only)) else (16,)
    if all(row_path(base, cell, width, item.id, out=out).is_file() for width in widths for item in items):
        if cell != "A6" or all((out / base / "A6" / label / row_path(base, cell, 16, item.id).name).is_file()
                               for label in ("no_thinking", "default") for item in items):
            return
    labels = dict(annotations({item.id for item in items})) if cell in ("A3", "A4", CROSS_BASE_A4) else {}
    # Gemma-4-31B's KV cache fits 13,024 tokens at the A6 serving settings.
    max_context = 12288 if frontier_a6 and base == "gemma4_31b" else 40960
    engine = qualified_engine(base, prefix_cache=True, max_context=max_context, text_stops=True, record_token_timing=True,
                              block_size=plan["requested_cache_block_size"],
                              logprobs_mode="processed_logprobs" if cell in ("A5", "B2") else None)
    try:
        engine_path = out / base / cell / "engine.json"
        if not engine_path.is_file():
            write_json(engine_path, {"stack": engine.stack, "load_seconds": engine.load_seconds,
                                     "plan": source(a6_path if frontier_a6 else plan_path)})
        if cell == "A4":
            if prime or value_only:
                run_prime_a4(engine, base, items, labels, plan["prompts"], out=out)
            else:
                run_a4(engine, base, items, labels, plan["prompts"])
            return
        if cell == CROSS_BASE_A4:
            run_prime_a4(engine, base, items, labels, plan["prompts"], out=out, cross_base=True)
            return
        for width in widths:
            assert engine.reset_cache()
            for item in items:
                path = row_path(base, cell, width, item.id, out=out)
                if path.is_file():
                    continue
                card = None
                if cell == "A3":
                    hops = labels[item.id]
                    if len(hops) >= 2 and value_only:
                        hop = hops[-2]
                        task = item.policy_input()
                        if card := construction_card(task, hop["paragraph"], hop["raw_aliases"]):
                            owner, = (slot for slot, hand in enumerate(task.policy_evidence_indices(16))
                                      if hop["paragraph"] in hand)
                            card.update(reader=owner, share=owner, wave=0, key_source="supporting_title")
                    elif len(hops) >= 2 and hops[-2]["key"]:
                        card = injection_card(item, hops)
                    if card is None:
                        write_json(path, {"problem": item.id, "skipped": "no_annotated_card"})
                        continue
                    if prime:
                        card.pop("sentence_number")
                options = {"label": cell, "attempts": 4 if cell == "A2" else 1,
                           "initial_board": (card,) if card else (), "replay": cell in ("A5", "B2"),
                           "prime": prime, "value_only": value_only}
                if frontier_a6:
                    row = run_relay(engine, item, width, label=cell)
                    write_json(path, {**row, "runtime": FRONTIER_RUNTIME})
                elif cell == "B2":
                    from .ours_v4 import episode_waves

                    generators = [episode_waves(item, width, plan["prompts"], ordinal=g, **options) for g in range(4)]
                    pending = [(generator, next(generator)) for generator in generators]
                    rollouts = []
                    while pending:
                        responses = iter(engine.generate([r for _, requests in pending for r in requests]))
                        active = []
                        for generator, requests in pending:
                            try:
                                active.append((generator, generator.send(list(islice(responses, len(requests))))))
                            except StopIteration as end:
                                rollouts.append(end.value)
                        pending = active
                    write_json(path, {"problem": item.id, "rollouts": rollouts})
                else:
                    write_json(path, run_item(engine, item, width, plan["prompts"], **options))
            print(f"{base} {cell} K={width}: {len(items)} task records", flush=True)
        if cell == "A6":
            a6_references(engine, base, items, prime=prime, value_only=value_only)
    finally:
        engine.close()


def cached_model_spec(base, *, prime=False, value_only=False):
    weights = snapshot(base)
    index = weights / "model.safetensors.index.json"
    shards = set(read(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not (weights / "config.json").is_file() or not all((weights / shard).is_file() for shard in shards):
        if base in LARGE_BASES:
            from .matharena_score import checker_question

            _, out, _ = interface_paths(prime, value_only)
            write_json(out / base / "A6/skipped.json", {"base": base, "revision": MODELS[base]["revision"],
                                                        "reason": "pinned_weights_missing"})
            checker_question(f"Amendment 11 A6 cached weights for {base}",
                             "The pinned local weights were incomplete or absent at A6 dispatch. "
                             "I skipped this cell and continued with cached bases. "
                             "Should the cell remain skipped under Amendment 11's no-download rule?")
            return
        raise SystemExit(f"{base}: pinned weights are incomplete or absent")
    model = MODELS[base]
    print(f'{model["repo"]}@{model["revision"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=("prepare", "prepare-a6", "cached-model-spec", "A1", "A2", "A3", "A4", "A5", "A6",
                                         "B2", CROSS_BASE_A4))
    parser.add_argument("base", choices=(*BASES, *LARGE_BASES), nargs="?")
    parser.add_argument("--prime", action="store_true")
    parser.add_argument("--value-only", action="store_true")
    args = parser.parse_args()
    options = {"prime": args.prime, "value_only": args.value_only}
    if args.cell == "prepare":
        prepare(**options)
    elif args.cell == "prepare-a6":
        prepare_a6(**options)
    elif args.cell == "cached-model-spec" and args.base:
        cached_model_spec(args.base, **options)
    elif args.base:
        run(args.base, args.cell, **options)
    else:
        parser.error("a model is required for generation")


if __name__ == "__main__":
    guarded(main)
