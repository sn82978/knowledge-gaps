"""Step 1: ask Gemma (via Ollama) every question in the CSV; save answers to a JSONL file.

Resumable: rerun the same command and it only asks the questions that have no answer yet.
Each row is identified by its row number in the CSV (qid), so do not reorder the CSV between runs.
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests


def host_url(h):
    return h if h.startswith("http") else "http://" + h


def ask(session, args, question):
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": question})
    payload = {
        "model": args.model,
        "messages": messages,
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": args.temperature, "seed": 0,
                    "num_predict": args.num_predict, "num_ctx": args.num_ctx},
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
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True, help="answers JSONL path")
    ap.add_argument("--question-col", default="question")
    ap.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "gemma4:31b"))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "127.0.0.1:11434"))
    ap.add_argument("--workers", type=int, default=4, help="match OLLAMA_NUM_PARALLEL")
    ap.add_argument("--system", default="", help="optional system prompt (same for every question)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--think", choices=["default", "on", "off"], default="default")
    ap.add_argument("--num-predict", type=int, default=2048, help="max answer tokens")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only the first N rows")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.question_col not in df.columns:
        raise SystemExit(f"column {args.question_col!r} not in CSV; columns: {list(df.columns)}")
    df["qid"] = range(len(df))
    if args.limit:
        df = df.head(args.limit)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                done.add(json.loads(line)["qid"])
    todo = df[~df["qid"].isin(done)]
    print(f"{len(todo)} questions to ask ({len(done)} already answered) with model {args.model}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fout = open(args.out, "a")
    lock = threading.Lock()
    session = requests.Session()
    t0 = time.time()

    def work(qid, question):
        resp = ask(session, args, str(question))
        msg = resp.get("message", {})
        return dict(qid=int(qid), question=str(question), answer=msg.get("content", ""),
                    thinking_chars=len(msg.get("thinking", "") or ""),
                    eval_count=resp.get("eval_count"), done_reason=resp.get("done_reason"),
                    model=args.model)

    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, r.qid, getattr(r, args.question_col)) for r in todo.itertuples()]
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:  # noqa
                print("question failed after retries:", e)
                continue
            with lock:
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
            n_done += 1
            if n_done % 25 == 0:
                print(f"{n_done}/{len(todo)}  {time.time() - t0:.0f}s")
    fout.close()
    print("done")


if __name__ == "__main__":
    main()