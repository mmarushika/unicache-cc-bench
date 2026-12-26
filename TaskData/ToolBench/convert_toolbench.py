
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert tuandunghcmut/toolbench-v1 into the JSON that prepare_data.py reads.

Output: {group_key: [{"prompt": str, "output": str, "id": str}, ...], ...}

The Hugging Face "default" config mixes G1, G2 and G3. G1 (single-tool) rows are
identified from the tools listed in the system message.

This is a reconstruction: it will not be identical to the UCSD/Preble file.

  pip install datasets
  python convert_toolbench.py                      # downloads from Hugging Face
  python convert_toolbench.py --input rows.parquet # or use a local copy
"""
import argparse
import ast
import json
import re
import statistics
import os
from collections import Counter, defaultdict

API_MARKER = "\nSpecifically, you have access to the following APIs: "
# Tolerates "of"/"to" and any whitespace, including non-breaking spaces.
TOOL_MARKER = re.compile(r"You\s+have\s+access\s+(?:of|to)\s+the\s+following\s+tools\s*:")
# Copied from prepare_data.py, which strips exactly this text from each prompt.
SYSTEM_PROMPT = """System: You are AutoGPT, you can use many tools(functions) to do the following task.
First I will give you the task description, and your task start.
At each step, you need to give your thought to analyze the status now and what to do next, with a function call to actually excute your step.
After the call, you will get the call result, and you are now in a new state.
Then you will analyze your status now, then decide what to do next...
After many (Thought-call) pairs, you finally perform the task, then you can give your finial answer.
Remember: 
1.the state change is irreversible, you can't go back to one of the former state, if you want to restart the task, say "I give up and restart".
2.All the thought is short, at most in 5 sentence.
3.You can do more then one trys, so if your plan is to continusly try some conditions, you can do one of the conditions per try.
Let's Begin!
Task description: You should use functions to help handle the real time user querys. Remember:
1.ALWAYS call "Finish" function at the end of the task. And the final answer should contain enough information to show to the user,If you can't handle the task, or you find that function calls always fail(the function is not valid now), use function Finish->give_up_and_restart.
2.Do not use origin tool names, use only subfunctions' names."""
ROLES = {"system": "System", "user": "User", "assistant": "Assistant", "function": "Function"}


def standardize(name):
    """Same normalisation ToolBench applies to tool names."""
    s = re.sub(r"[^\u4e00-\u9fa5^a-z^A-Z^0-9^_]", "_", name)
    s = re.sub(r"(_)\1+", "_", s).lower().strip("_")
    return "get_" + s if s[:1].isdigit() else s


def turns_of(row):
    conv = row["conversations"]
    if isinstance(conv, dict):  # {"from": [...], "value": [...]}
        return list(zip(conv["from"], conv["value"]))
    return [(t["from"], t["value"]) for t in conv]


def parse_system(system):
    """Return (tool names, API names), or None if the message can't be parsed."""
    head, sep, api_text = system.rpartition(API_MARKER)
    marker = TOOL_MARKER.search(head)
    if not sep or not marker:
        return None
    try:
        apis = [f["name"] for f in ast.literal_eval(api_text.strip())]
    except (ValueError, SyntaxError, KeyError, TypeError):
        return None
    apis = [a for a in apis if a != "Finish"]
    listed = re.findall(r"(?m)^\d+\.([^:\n]+):", head[marker.end():])
    # A numbered line counts as a tool only if some API belongs to it, so that
    # numbered lists inside tool descriptions are ignored.
    tools = {t for t in listed if any(a.endswith("_for_" + standardize(t)) for a in apis)}
    covered = all(any(a.endswith("_for_" + standardize(t)) for t in tools) for a in apis)
    if not apis or not covered:
        return None
    return sorted(tools), sorted(apis)


def load_rows(args):
    from datasets import load_dataset

    if args.input:
        ext = args.input.rsplit(".", 1)[-1]
        kind = "parquet" if ext == "parquet" else "json"
        print(f"[DEBUG] Loading local file: {args.input}, format: {kind}")
        return load_dataset(kind, data_files=args.input, split="train")
    print(f"[DEBUG] Loading Hugging Face dataset: tuandunghcmut/toolbench-v1")
    print(f"[DEBUG] Config: default, split: {args.split}")
    return load_dataset("tuandunghcmut/toolbench-v1", "default", split=args.split)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", help="local .parquet/.json/.jsonl instead of downloading")
    ap.add_argument("--split", default="train")
    ap.add_argument("--output", default="G1_workload_updated_input_output_lengths_4096.json")
    ap.add_argument("--groups", choices=["g1", "all"], default="g1")
    ap.add_argument("--turns", choices=["first", "all"], default="first",
                    help="first: only the first model call of each task (default)")
    ap.add_argument("--group-by", choices=["apis", "tool"], default="apis")
    ap.add_argument("--tokenizer", help="if set, drop rows longer than --max-tokens")
    ap.add_argument("--max-tokens", type=int, default=4096, help="prompt + output limit")

    # DEBUG OPTIONS
    ap.add_argument("--debug", action="store_true",
                    help="Print detailed diagnostic information")
    ap.add_argument("--debug-limit", type=int, default=5,
                    help="Maximum number of sample rows/examples to print")

    args = ap.parse_args()

    print("\n========== CONFIGURATION ==========")
    print("[DEBUG] Input:", args.input or "Hugging Face")
    print("[DEBUG] Split:", args.split)
    print("[DEBUG] Groups:", args.groups)
    print("[DEBUG] Turns:", args.turns)
    print("[DEBUG] Group by:", args.group_by)
    print("[DEBUG] Tokenizer:", args.tokenizer)
    print("[DEBUG] Max tokens:", args.max_tokens)
    print("[DEBUG] Output:", os.path.abspath(args.output))
    print("[DEBUG] Debug:", args.debug)
    print("===================================\n")

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        print("[DEBUG] Loading tokenizer:", args.tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        print("[DEBUG] Tokenizer loaded.")

    groups, seen, stats = defaultdict(list), set(), Counter()
    debug_examples = defaultdict(list)

    dataset = load_rows(args)

    print("[DEBUG] Dataset loaded.")
    print("[DEBUG] Dataset size:", len(dataset))
    print("[DEBUG] Dataset columns:", dataset.column_names)

    for row_index, row in enumerate(dataset):
        stats["rows read"] += 1

        if args.debug and row_index < args.debug_limit:
            print(f"\n========== DEBUG ROW {row_index} ==========")
            print("[DEBUG] Keys:", list(row.keys()))
            print("[DEBUG] ID:", row.get("id"))
            print("[DEBUG] Conversations type:", type(row.get("conversations")))
            print("[DEBUG] Conversations:", str(row.get("conversations"))[:2000])

        turns = turns_of(row)

        if args.debug and row_index < args.debug_limit:
            print("[DEBUG] Number of turns:", len(turns))
            print("[DEBUG] Roles:", [r for r, _ in turns])

        if len(turns) < 3 or turns[0][0] != "system" or turns[-1][0] != "assistant":
            stats["skipped: unexpected shape"] += 1
            if len(debug_examples["unexpected shape"]) < args.debug_limit:
                debug_examples["unexpected shape"].append({
                    "id": row.get("id"),
                    "roles": [r for r, _ in turns]
                })
            continue

        if args.turns == "first" and sum(r == "assistant" for r, _ in turns) != 1:
            stats["skipped: later step"] += 1
            if len(debug_examples["later step"]) < args.debug_limit:
                debug_examples["later step"].append({
                    "id": row.get("id"),
                    "roles": [r for r, _ in turns],
                    "assistant_count": sum(r == "assistant" for r, _ in turns)
                })
            continue

        system = turns[0][1]

        if args.debug and row_index < args.debug_limit:
            print("[DEBUG] System message length:", len(system))
            print("[DEBUG] API marker present:", API_MARKER in system)
            print("[DEBUG] Tool marker present:", bool(TOOL_MARKER.search(system)))
            print("[DEBUG] System message:", system[:3000])

        parsed = parse_system(system)

        if parsed is None:
            stats["skipped: tool list not parsed"] += 1
            if len(debug_examples["parse failure"]) < args.debug_limit:
                debug_examples["parse failure"].append({
                    "id": row.get("id"),
                    "system": system[:3000],
                    "has_api_marker": API_MARKER in system,
                    "has_tool_marker": bool(TOOL_MARKER.search(system)),
                    "api_marker_position": system.find(API_MARKER),
                    "tool_marker_position": (
                        TOOL_MARKER.search(system).start()
                        if TOOL_MARKER.search(system) else -1
                    )
                })
            continue

        tools, apis = parsed

        if args.debug and stats["kept"] < args.debug_limit:
            print("[DEBUG] Parsed tools:", tools)
            print("[DEBUG] Parsed APIs:", apis)

        if args.groups == "g1" and len(tools) != 1:
            stats["skipped: multi-tool (G2/G3)"] += 1
            if len(debug_examples["multi-tool"]) < args.debug_limit:
                debug_examples["multi-tool"].append({
                    "id": row.get("id"),
                    "tools": tools,
                    "apis": apis
                })
            continue

        # Use prepare_data.py's preamble verbatim so that its startswith() matches.
        tool_section = system[TOOL_MARKER.search(system).start():]
        history = [(ROLES[r], v) for r, v in turns[1:-1]]
        prompt = SYSTEM_PROMPT + "\n" + tool_section + "\n" + "".join(f"{r}: {v}\n" for r, v in history) + "Assistant: "
        output = turns[-1][1].strip()

        if prompt in seen:
            stats["skipped: duplicate prompt"] += 1
            continue
        seen.add(prompt)

        if tokenizer and len(tokenizer(prompt).input_ids) + len(tokenizer(output).input_ids) > args.max_tokens:
            stats["skipped: too long"] += 1
            continue

        key = json.dumps(tools if args.group_by == "tool" else apis, ensure_ascii=False)
        groups[key].append({"prompt": prompt, "output": output, "id": row["id"]})
        stats["kept"] += 1

        if args.debug and stats["kept"] <= args.debug_limit:
            print("\n[DEBUG] RECORD KEPT")
            print("[DEBUG] ID:", row.get("id"))
            print("[DEBUG] Group:", key)
            print("[DEBUG] Prompt length (characters):", len(prompt))
            print("[DEBUG] Output length (characters):", len(output))
            print("[DEBUG] Prompt preview:", prompt[:1000])
            print("[DEBUG] Output preview:", output[:500])

    # DEBUG SUMMARY
    print("\n========== PROCESSING SUMMARY ==========")
    for name, n in stats.items():
        print(f"{name:42s} {n}")

    print("\n========== FILTERING EXAMPLES ==========")
    for category, examples in debug_examples.items():
        print(f"\n[DEBUG] {category}:")
        for example in examples:
            print(json.dumps(example, ensure_ascii=False, indent=2)[:3000])

    print("\n========== GROUP SUMMARY ==========")
    print("[DEBUG] Number of groups:", len(groups))
    print("[DEBUG] Total retained records:", sum(len(v) for v in groups.values()))

    if not groups:
        raise SystemExit(f"Nothing kept, no file written. Counts: {dict(stats)}")

    sizes = [len(v) for v in groups.values()]
    print(f"groups {len(sizes)}, mean size {statistics.mean(sizes):.1f}, "
          f"median {statistics.median(sizes)}, max {max(sizes)}, "
          f"over 200 (prepare_data.py drops these) {sum(s > 200 for s in sizes)}")

    # DEBUG OUTPUT WRITING
    output_path = os.path.abspath(args.output)
    print("\n========== WRITING OUTPUT ==========")
    print("[DEBUG] Output path:", output_path)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False)

    print("[DEBUG] File exists:", os.path.isfile(output_path))
    if os.path.isfile(output_path):
        print("[DEBUG] File size:", os.path.getsize(output_path), "bytes")

    print("wrote", output_path)


if __name__ == "__main__":
    main()
