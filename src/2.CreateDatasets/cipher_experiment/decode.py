"""Step 2: ask Gemma (via Ollama) to decrypt every cipher. Resumable; one results file per condition.

A "condition" is one fixed model + thinking setting (e.g. think_default, think_off).
Results go to work/decode_<condition>.jsonl. Every attempt is recorded with a status:
  ok          the model returned an answer
  incomplete  no answer (empty content or hit the token limit: usually the reasoning used up the budget)
Incomplete attempts are kept, not dropped: score.py reports them as a completion rate and uses the
tokens spent as an effort measure.

Runs (a) the full ciphertext for every cipher, and (b) prefix runs (first N words only) for key 0 of
each plaintext, to test the "accuracy jumps early = recall" signature.

Retrying: at temperature 0 with a fixed seed, re-running an incomplete job with the same token budget
would fail the same way, so incomplete jobs are skipped unless you pass --retry-incomplete AND a larger
--num-predict than the one that failed. (Raise --num-ctx too: it must cover prompt + answer.)
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

PROMPT = """The following text was encrypted with a monoalphabetic substitution cipher (an Aristocrat cipher). Every plaintext letter was replaced by one other letter, consistently throughout the text. Spaces and punctuation were left unchanged. Decrypt it.

Respond with only the decrypted plaintext in capital letters, with no explanation and no extra text.

CIPHERTEXT:
{ct}"""


def host_url(h):
    return h if h.startswith("http") else "http://" + h


def classify(rec):
    ok = bool(str(rec.get("raw") or "").strip()) and rec.get("done_reason") != "length"
    return "ok" if ok else "incomplete"


def ask(session, args, ct):
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": PROMPT.format(ct=ct)}],
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0, "seed": 0, "num_predict": args.num_predict, "num_ctx": args.num_ctx},
    }
    if args.think != "default":
        payload["think"] = args.think == "on"
    last = None
    for attempt in range(4):
        try:
            r = session.post(f"{host_url(args.host)}/api/chat", json=payload, timeout=args.timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa
            last = e
            time.sleep(2 ** attempt)
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--model", default="gemma4", help="exact tag from `ollama list`")
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--workers", type=int, default=1, help="match OLLAMA_NUM_PARALLEL")
    ap.add_argument("--prefix-words", default="3,5,8,12", help="comma list; '' to disable")
    ap.add_argument("--think", choices=["default", "on", "off"], default="default",
                    help="send Ollama's think flag; fixed within a condition")
    ap.add_argument("--condition", default=None, help="name for this run's results file (default: think_<think>)")
    ap.add_argument("--num-predict", type=int, default=8192)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--retry-incomplete", action="store_true",
                    help="re-run incomplete jobs, only those that failed with a smaller --num-predict")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--per-group-limit", type=int, default=0, help="pilot: only first N plaintexts per group")
    args = ap.parse_args()
    condition = args.condition or f"think_{args.think}"

    ciphers = pd.read_csv(os.path.join(args.work, "ciphers.csv"))
    if args.per_group_limit:
        keep = ciphers.drop_duplicates("pid").groupby("group").head(args.per_group_limit)["pid"]
        ciphers = ciphers[ciphers["pid"].isin(keep)]
    prefixes = [int(x) for x in args.prefix_words.split(",") if x.strip()]

    jobs = []
    for r in ciphers.itertuples():
        jobs.append((r.cipher_id, 0, r.ciphertext))
        if r.key_idx == 0:
            toks = r.ciphertext.split()
            jobs += [(r.cipher_id, n, " ".join(toks[:n])) for n in prefixes if n < len(toks)]

    out_path = os.path.join(args.work, f"decode_{condition}.jsonl")
    state = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                d["status"] = d.get("status") or classify(d)
                if d.get("model") != args.model or d.get("think") != args.think:
                    raise SystemExit(f"{out_path} holds results for model={d.get('model')!r}, think={d.get('think')!r}, "
                                     f"but this run uses model={args.model!r}, think={args.think!r}. "
                                     f"Use a different --condition name, or archive the file.")
                state[(d["cipher_id"], d["prefix"])] = d  # last record per job wins

    todo, skipped_incomplete = [], 0
    for j in jobs:
        prev = state.get((j[0], j[1]))
        if prev is None:
            todo.append(j)
        elif prev["status"] == "incomplete":
            if args.retry_incomplete and (prev.get("num_predict") or 0) < args.num_predict:
                todo.append(j)
            else:
                skipped_incomplete += 1
    n_ok = sum(1 for d in state.values() if d["status"] == "ok")
    print(f"condition {condition}: {len(todo)} jobs to run | {n_ok} ok and {skipped_incomplete} incomplete already on file"
          f" (incomplete ones are skipped unless --retry-incomplete with a larger --num-predict)")

    session = requests.Session()
    fout = open(out_path, "a")
    t0 = time.time()

    def work(job):
        cid, n, ct = job
        resp = ask(session, args, ct)
        msg = resp.get("message", {})
        rec = dict(cipher_id=cid, prefix=n, shown=ct, raw=msg.get("content", ""),
                   thinking_chars=len(msg.get("thinking", "") or ""),
                   eval_count=resp.get("eval_count"), model=args.model,
                   done_reason=resp.get("done_reason"), think=args.think,
                   num_predict=args.num_predict, num_ctx=args.num_ctx, condition=condition)
        rec["status"] = classify(rec)
        return rec

    n_ok_run = n_inc = n_err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:  # noqa  (not recorded, so it is retried on the next run)
                n_err += 1
                print("request failed after retries:", e)
                continue
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if rec["status"] == "ok":
                n_ok_run += 1
            else:
                n_inc += 1
                print(f"Incomplete: {rec['cipher_id']} prefix={rec['prefix']} reason={rec['done_reason']} tokens={rec['eval_count']}")
            if (n_ok_run + n_inc) % 25 == 0:
                print(f"{n_ok_run + n_inc}/{len(todo)}  {time.time() - t0:.0f}s")
    fout.close()
    print(f"done: {n_ok_run} ok, {n_inc} incomplete, {n_err} request errors (will be retried next run)")


if __name__ == "__main__":
    main()