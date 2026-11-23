"""Step 2: ask Gemma (via Ollama) to decrypt every cipher. Resumable.

Runs (a) the full ciphertext for every cipher, and (b) prefix runs (only the first
N words of the ciphertext) for key 0 of each plaintext, to test the
"accuracy jumps early = recall" signature.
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
            r = session.post(f"{args.host}/api/chat", json=payload, timeout=args.timeout)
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
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--workers", type=int, default=4, help="match OLLAMA_NUM_PARALLEL")
    ap.add_argument("--prefix-words", default="3,5,8,12", help="comma list; '' to disable")
    ap.add_argument("--think", choices=["default", "on", "off"], default="default",
                    help="send Ollama's think flag; keep the same for every run")
    ap.add_argument("--num-predict", type=int, default=1024)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--per-group-limit", type=int, default=0, help="pilot: only first N plaintexts per group")
    args = ap.parse_args()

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

    out_path = os.path.join(args.work, "decode_results.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                d = json.loads(line)
                done.add((d["cipher_id"], d["prefix"]))
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    print(f"{len(jobs)} jobs to run ({len(done)} already done) with model {args.model}")

    lock = threading.Lock()
    session = requests.Session()
    fout = open(out_path, "a")
    t0 = time.time()

    def work(job):
        cid, n, ct = job
        resp = ask(session, args, ct)
        msg = resp.get("message", {})
        return dict(cipher_id=cid, prefix=n, shown=ct, raw=msg.get("content", ""),
                    thinking_chars=len(msg.get("thinking", "") or ""),
                    eval_count=resp.get("eval_count"), model=args.model)

    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:  # noqa
                print("job failed after retries:", e)
                continue
            with lock:
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
            n_done += 1
            if n_done % 25 == 0:
                print(f"{n_done}/{len(jobs)}  {time.time() - t0:.0f}s")
    fout.close()
    print("done")


if __name__ == "__main__":
    main()
