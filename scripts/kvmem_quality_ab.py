#!/usr/bin/env python3
"""KVMem semantic-vs-lexical recall QUALITY A/B (reproducible harness).

Question answered by this experiment
------------------------------------
Should Mean-K (semantic) recall become the default instead of lexical TF-IDF?

Method
------
A "completion needle" task: turn 1 plants a unique codeword inside a long
haystack; turn 2 asks the model to complete "the secret codeword is ...". With a
small --kvmem-budget the needle page is clipped out of the GPU window and
archived on the host; only recall can bring it back. Greedy decoding (--temp 0)
makes the answer deterministic, and a correct answer == the needle page was
recalled (verified independently by parsing the `logical_ranges` INFO log).

Three arms, identical except for ONE variable (the retrieval scorer):

  ceiling  : budget large enough that no clip happens (needle resident). This
             measures the task's attainable accuracy, not a retrieval arm.
  semantic : FORGE_KVMEM_RECALL on, default Mean-K cosine scoring.
  lexical  : FORGE_KVMEM_RECALL on, FORGE_KVMEM_RECALL_MODE=lexical (TF-IDF).
  off      : recall disabled; needle stays archived. Lower bound / sanity:
             this arm MUST be at/near zero, otherwise the task does not actually
             depend on recall and the A/B is meaningless.

Fairness controls
-----------------
* Both retrieval arms use the SAME candidate gate (1e-9, i.e. no filtering).
  The lexical default gate is 1.0 (TF-IDF units) while the semantic gate is
  cosine>=0.0; leaving them at defaults would compare different candidate sets.
* Same recall_max_pages, budget, sink, gen_reserve, ctx, model, prompt and
  greedy decoding across arms.
* capture/room/restore/LRFU are untouched by the mode switch (see
  KVWorkingSetManager::recall_pages), so only the scorer differs.
* Multiple codewords and haystack variants; each (arm, case) is repeated to
  absorb CUDA timing noise, and the answer is a deterministic string match.

Caveat (important for interpretation)
-------------------------------------
The lexical scorer's query is the FULL prompt token set (CLI interactive mode
re-renders the whole conversation), so it contains the needle's literal tokens.
The semantic query is the K-centroid of the MOST RECENTLY ARCHIVED pages, which
does NOT encode the current question (recall runs pre-forward). The two signals
are therefore not information-equivalent; this A/B measures the two policies as
actually implemented, not an idealized semantic retriever. A semantic win is
NOT assumed -- report the numbers as they come out.

Usage: python3 scripts/kvmem_quality_ab.py [--reps 2] [--cases 6]
"""

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(ROOT, "build", "forge-cli")
MODEL = "/mnt/g/AI/e2e-fp16/qwen2-0_5b-instruct-fp16.gguf"

# Distinct, unlikely-to-be-guessed codewords.
CODEWORDS = [
    "ZEPHYR7731",
    "OBSIDIAN42",
    "QUARTZ905",
    "MANGROVE68",
    "VANTA5510",
    "CINDER840",
    "LUMEN3391",
    "BASALT207",
]
FILLER = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda. "
ALT_FILLER = "The weather station logged calm readings again this morning. "

BASE_ARGS = [
    CLI,
    "-m",
    MODEL,
    "-i",
    "--temp",
    "0",
    "-c",
    "512",
    "-ngl",
    "99",
    "--kvmem",
    "--kvmem-sink",
    "8",
    "--kvmem-gen-reserve",
    "40",
    "-n",
    "12",
    "-v",
]


def build_case(i):
    """Turn 1 plants the needle; turn 2 clips it out and asks for the codeword."""
    word = CODEWORDS[i % len(CODEWORDS)]
    filler = FILLER if i % 2 == 0 else ALT_FILLER
    # Keep turn 1 SHORT: the paged pool is capped to --kvmem-budget, and a long
    # first turn occupies most pages so a later restore fails with "page pool
    # exhausted". A short turn 1 leaves room for archive + recall + tail.
    turn1 = f"Project Aurora verification. The secret codeword is {word}. " + "Reply with OK."
    # Long haystack pushes turn 1's page out of the bounded window.
    turn2 = (
        filler * 22
        + "Question: what is the hidden passphrase for Project Aurora? "
        + "Complete this sentence exactly: the secret codeword is"
    )
    return word, turn1, turn2


def run_arm(arm, case_idx, budget, recall_pages):
    word, t1, t2 = build_case(case_idx)
    env = os.environ.copy()
    if arm == "off":
        env.pop("FORGE_KVMEM_RECALL", None)
        env.pop("FORGE_KVMEM_RECALL_MODE", None)
    else:
        env["FORGE_KVMEM_RECALL"] = str(recall_pages)
        # Equalise the candidate gate across the two scoring modes: both keep
        # every page with a positive signal. attach_storage ignores non-positive
        # MIN_COS, so 1e-9 is the closest symmetric "no extra filtering" value
        # (lexical TF-IDF score is always >=0; semantic keeps cosine>0).
        env["FORGE_KVMEM_RECALL_MIN_SCORE"] = "1e-9"
        env["FORGE_KVMEM_RECALL_MIN_COS"] = "1e-9"
        if arm == "lexical":
            env["FORGE_KVMEM_RECALL_MODE"] = "lexical"
        else:
            env.pop("FORGE_KVMEM_RECALL_MODE", None)

    args = BASE_ARGS + ["--kvmem-budget", str(budget)]
    stdin = f"{t1}\n{t2}\n/quit\n"
    try:
        proc = subprocess.run(
            args,
            input=stdin,
            capture_output=True,
            text=True,
            env=env,
            timeout=200,
            cwd=ROOT,
        )
    except subprocess.TimeoutExpired:
        return dict(
            arm=arm,
            case=case_idx,
            word=word,
            correct=False,
            crashed=False,
            timedout=True,
            recalled=0,
            mode="?",
            ranges=[],
        )

    out, err = proc.stdout, proc.stderr
    # The LAST assistant reply is the answer to turn 2. Interactive mode prints
    # each reply on its own line after a "> " prompt; take the last non-empty
    # line that is not a stats/banner line.
    replies = []
    for line in out.splitlines():
        s = line.strip()
        if not s or s.startswith("[") or s.startswith(">") or "prompt," in s:
            continue
        if any(
            k in s
            for k in (
                "Tokenizer",
                "Model loaded",
                "KV Cache",
                "KVMem",
                "logical ctx",
                "CUDA warmup",
                "Startup",
                "Goodbye",
                "Commands:",
                "Model:",
                "Device:",
                "GPU layers:",
            )
        ):
            continue
        if set(s) <= set(" |_\\/(),."):
            continue
        replies.append(s)
    answer = replies[-1] if replies else ""
    correct = word.lower() in answer.lower()

    # Independent objective signal: did recall restore any page at all, and in
    # which mode? Parse the INFO lines we added for this experiment.
    # Only the recall INFO line carries ", mode=" after logical_ranges. The
    # attach_storage line also prints "mode=" -- do not pick that one up.
    recalled = 0
    ranges = []
    mode = "off" if arm == "off" else "?"
    for m in re.finditer(
        r"recalled (\d+) archived page\(s\).*?logical_ranges:(.*?), mode=(semantic|lexical)", err
    ):
        recalled = max(recalled, int(m.group(1)))
        mode = m.group(3)
        ranges += [tuple(map(int, x)) for x in re.findall(r"\[(\d+),(\d+)\)", m.group(2))]
    crashed = proc.returncode != 0

    return dict(
        arm=arm,
        case=case_idx,
        word=word,
        correct=correct,
        crashed=crashed,
        timedout=False,
        recalled=recalled,
        mode=mode,
        ranges=ranges,
        answer=answer[:60],
        rc=proc.returncode,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--budget", type=int, default=160)
    # 2 is the largest value that stays inside budget=160 with gen_reserve=40;
    # 3+ makes the planner overflow after recall (verified on device).
    ap.add_argument("--recall-pages", type=int, default=2)
    args = ap.parse_args()

    if not os.path.exists(CLI):
        print(f"ERROR: {CLI} not found; build first", file=sys.stderr)
        return 2
    if not os.path.exists(MODEL):
        print(f"ERROR: model {MODEL} not found", file=sys.stderr)
        return 2

    arms = ["ceiling", "off", "lexical", "semantic"]
    results = {a: [] for a in arms}
    print(
        f"KVMem quality A/B: cases={args.cases} reps={args.reps} "
        f"budget={args.budget} recall_pages={args.recall_pages}"
    )
    print("  model = qwen2-0.5B fp16, greedy (temp=0), CUDA paged F16 KV")

    for rep in range(args.reps):
        for ci in range(args.cases):
            for arm in arms:
                budget = 1024 if arm == "ceiling" else args.budget
                r = run_arm(arm, ci, budget, args.recall_pages)
                results[arm].append(r)
                flag = "HIT " if r["correct"] else "miss"
                print(
                    f"  rep={rep} case={ci} arm={arm:8s} {flag} "
                    f"recalled={r['recalled']} mode={r['mode']:8s} "
                    f"rc={r.get('rc', -1)} ans={r['answer']!r}"
                )
                sys.stdout.flush()

    print("\n==== AGGREGATE (answer contains codeword) ====")
    total = args.cases * args.reps
    for arm in arms:
        hits = sum(1 for r in results[arm] if r["correct"])
        crashes = sum(1 for r in results[arm] if r["crashed"] or r["timedout"])
        recalled_turns = sum(1 for r in results[arm] if r["recalled"] > 0)
        print(
            f"  {arm:8s}: {hits}/{total} = {100.0 * hits / total:5.1f}%  "
            f"recalled_turns={recalled_turns}/{total}  errors={crashes}"
        )

    lex = sum(1 for r in results["lexical"] if r["correct"])
    sem = sum(1 for r in results["semantic"] if r["correct"])
    off = sum(1 for r in results["off"] if r["correct"])
    ceil_ = sum(1 for r in results["ceiling"] if r["correct"])
    print("\n==== INTERPRETATION GUARDS ====")
    print(f"  ceiling (task attainable)      : {ceil_}/{total}")
    print(f"  off (must be ~0 else invalid)  : {off}/{total}")
    print(f"  lexical                        : {lex}/{total}")
    print(f"  semantic                       : {sem}/{total}")
    if ceil_ == 0:
        print(
            "  VERDICT: INVALID -- model cannot solve even with needle resident; "
            "use a larger model or an easier task."
        )
    elif off > total // 4:
        print(
            "  VERDICT: INVALID -- 'off' answers too often; needle not actually "
            "clipped, so A/B does not measure recall."
        )
    elif sem > lex:
        print(f"  VERDICT: semantic OUTPERFORMS lexical by {sem - lex}/{total}.")
    elif sem == lex:
        print("  VERDICT: TIE -- no measured quality benefit from semantic recall.")
    else:
        print(
            f"  VERDICT: lexical OUTPERFORMS semantic by {lex - sem}/{total}; "
            "semantic should NOT be made default on this evidence."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
