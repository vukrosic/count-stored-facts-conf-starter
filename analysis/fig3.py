"""Figure 3 from runs/source_results.jsonl (earlier runs of the same code; 'a1m' reproduces the decay row of Table 1,
0.173): held-out count accuracy when a count-like signal is added to each token's input (testbed/kb.py --acc)."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = {}
for l in open("runs/source_results.jsonl"):
    r = json.loads(l)
    if "cnt_ood" in r: S[r["name"]] = r["cnt_ood"]
B = [("a1m", "decay only\n(Table 1)", "#999999"), ("a1l", "+ written\ntarget counter", "#2ca02c"),
     ("a1p", "counter,\n+ birth-city\nfacts", "#8fbf8f"), ("a1r", "counter,\nfacts repeated\n1-3 times", "#8fbf8f"),
     ("a1s", "facts repeated\n1-3 times,\nno counter", "#999999"), ("a1o", "+ written sum\nof hidden\nstates", "#4c72b0"),
     ("s7h4", "+ count from\nthe model's\nown answers", "#8172b3")]
fig, ax = plt.subplots(figsize=(10, 3.2))
ys = [S[t] for t, _, _ in B]
ax.bar(range(len(B)), ys, color=[c for *_, c in B])
for i, y in enumerate(ys): ax.text(i, y + 0.015, f"{y:.2f}", ha="center", fontsize=8)
ax.axhline(0.288, color="k", ls="--", lw=1); ax.text(-0.45, 0.30, "chance 0.288", fontsize=7)
ax.set_xticks(range(len(B))); ax.set_xticklabels([l for _, l, _ in B], fontsize=7.5); ax.set_ylim(0, 0.9)
ax.set_ylabel("count accuracy, 52 held-out cities"); ax.set_title("counting held-out cities when a count is written into the input")
plt.tight_layout(); plt.savefig("figs/fig3_counter.png", dpi=150)
print({t: S[t] for t, _, _ in B})
