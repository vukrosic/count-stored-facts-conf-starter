# prints the latest result for each tag given (or the last N lines): name params seconds fwd rev_ood / two_ood
import sys, json, os
rs = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl"))]
tags = sys.argv[1:] or [r["name"] for r in rs[-4:]]
for t in tags:
    r = next((r for r in reversed(rs) if r["name"] == t), None)
    if not r: print(t, "missing"); continue
    keys = [k for k in ("fwd", "one", "rev_ood", "two_ood", "bridge_ood", "ctx_ood", "fwd_late", "rev_late", "ctx_late", "cnt_id", "cnt_ood", "cmp_id", "cmp_ood") if k in r]
    print(t, r.get("params"), r["seconds"], " ".join(f"{k}={r[k]:.3f}" for k in keys))
