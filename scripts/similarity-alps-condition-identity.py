"""Frozen-state cosine similarity diagnostic; not an entailment/correctness metric."""
import argparse
import importlib.util
import json
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="../external_benchmarks/models/facebook-contriever-safetensors")
    p.add_argument("--trace-dir", default="../AlpsBench/runs/manual/pilotdeck_gpt41mini_common100_interval5_broad_task123_20260714/task1/traces")
    args = p.parse_args()
    start = time.monotonic()
    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location("judge", Path(__file__).with_name("judge-alps-condition-identity.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [json.loads(s) for s in Path(args.input).read_text().splitlines()]
    refs = {r["session_id"]: r for r in map(json.loads, Path(args.reference).read_text().splitlines())}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    cache = {}

    def embed(text):
        if text in cache:
            return cache[text]
        ids = tokenizer.encode(text, add_special_tokens=False)
        # Sliding windows avoid silently truncating long states or injected contexts.
        chunks = [ids[i:i+384] for i in range(0, len(ids), 320)] or [[]]
        encoded = tokenizer.pad([tokenizer.prepare_for_model(c, add_special_tokens=True) for c in chunks], padding=True, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            vectors = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors = torch.nn.functional.normalize(vectors, dim=-1).numpy()
        cache[text] = vectors
        return vectors

    result = []
    for i, row in enumerate(rows):
        gold = [m["value"] for m in refs[row["session"]]["gold"]["memory_items"]]
        for stage, targets, entries, _ in module.evaluation_stages(row, gold, "v3", args.trace_dir)[:3]:
            scores = []
            for target in targets:
                t = embed(target)
                per_entry = [float((t @ embed(entry).T).max(axis=1).mean()) for entry in entries]
                scores.append({"cosine": max(per_entry) if per_entry else None,
                               "entry_index": int(np.argmax(per_entry)) if per_entry else None})
            result.append({"session": row["session"], "variant": row["variant"], "stage": stage,
                           "scores": scores, "mean_max_cosine": sum(s["cosine"] if s["cosine"] is not None else 0 for s in scores)/len(scores)})
        print(f"[cosine] {i+1}/{len(rows)} {row['session']} {row['variant']}", flush=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for stage in ("task1_state", "task3_state", "task3_context"):
        summary[stage] = {}
        for variant in dict.fromkeys(r["variant"] for r in rows):
            rs = [r for r in result if r["variant"] == variant and r["stage"] == stage]
            summary[stage][variant] = {"sessions": len(rs), "mean_max_cosine": sum(r["mean_max_cosine"] for r in rs)/len(rs),
                "threshold_rates_uncalibrated": {str(t): sum(sum(s["cosine"] is not None and s["cosine"] >= t for s in r["scores"])/len(r["scores"]) for r in rs)/len(rs) for t in (.5,.6,.7,.8)}}
    summary["protocol"] = {"model": str(Path(args.model).resolve()), "device": "cpu", "pooling": "masked mean, L2 normalized", "window_tokens": 384, "stride": 320,
                           "score": "per target window best entry-window cosine, average over target windows, then best single entry; macro average per session",
                           "note": "Not semantic entailment or accuracy; thresholds uncalibrated. Empty states score 0 and never pass thresholds. No joint-state vector metric.",
                           "seconds": time.monotonic()-start, "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest()}
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    (out/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in result))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
