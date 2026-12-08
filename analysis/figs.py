"""Figure 1: (a) held-out accuracy per question type (compare, add, pick, count) under plain training, weight decay,
and tied embedding + decay, with chance and the facts-in-context oracle; (b) count under every published fix."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {}
for l in open("runs/new.jsonl"):
    r = json.loads(l); R[r["name"]] = r
ood = lambda t: R[t].get("cmp_ood", R[t].get("cnt_ood"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
T = [("cmp", "compare ages", 0.5), ("add", "add to a number", 0.05), ("mc", "pick who lives in X", 0.25), ("count", "count residents", 0.288)]
A = [("plain", "plain", "#999999"), ("wd", "weight decay", "#4c72b0"), ("tiewd", "tied + decay", "#55a868")]
w = 0.26
for j, (k, lab, col) in enumerate(A):
    ax[0].bar([i + (j - 1) * w for i in range(len(T))], [ood(f"{t}_{k}") for t, _, _ in T], w, color=col, label=lab)
for i, (t, _, ch) in enumerate(T):
    ax[0].plot([i - 0.42, i + 0.42], [ch, ch], "k--", lw=1)
    ax[0].plot(i, R[f"{t}_tiewd"]["ctx_ood"], "r*", ms=9, label="facts in context" if i == 0 else None)
ax[0].plot([], [], "k--", lw=1, label="chance")
ax[0].set_xticks(range(len(T))); ax[0].set_xticklabels([l for _, l, _ in T], fontsize=8); ax[0].set_ylim(0, 1.08)
ax[0].set_ylabel("accuracy on entities never asked about"); ax[0].set_title("(a) questions over stored facts"); ax[0].legend(fontsize=7, frameon=False, loc="center left")
F = [("count_plain", "plain"), ("count_wd", "decay"), ("count_tiewd", "tied +\ndecay"), ("count_revaug_wd", "reverse\nfacts"), ("count_cd_wd", "context\ndistill"), ("count_long_wd", "1.5x\nsteps")]
ys = [ood(t) for t, _ in F]
ax[1].bar(range(len(F)), ys, color="#c44e52")
for i, y in enumerate(ys): ax[1].text(i, y + 0.012, f"{y:.2f}", ha="center", fontsize=8)
ax[1].axhline(0.288, color="k", ls="--", lw=1); ax[1].text(-0.4, 0.30, "chance", fontsize=7, ha="left")
ax[1].axhline(1.0, color="r", lw=1); ax[1].text(5.4, 0.95, "facts in context 1.00", fontsize=7, ha="right", color="r")
ax[1].set_xticks(range(len(F))); ax[1].set_xticklabels([l for _, l in F], fontsize=8); ax[1].set_ylim(0, 1.08)
ax[1].set_ylabel("count accuracy, held-out cities"); ax[1].set_title("(b) counting: every published fix")
plt.tight_layout(); plt.savefig("figs/fig1_main.png", dpi=150)
print({t: ood(t) for t in R})
