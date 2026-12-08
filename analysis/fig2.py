"""Figure 2 from runs/new.jsonl: (a) held-out accuracy over training for each question type (tied embedding + decay)
and for count under plain training and decay; (b) count under tied + decay: fact recall, trained cities, residents
in the prompt and held-out cities over training."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {json.loads(l)["name"]: json.loads(l) for l in open("runs/new.jsonl")}
g = lambda t, k: ([c["step"] for c in R[t]["curve"]], [c[k] for c in R[t]["curve"]])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for t, k, lab, col, ls in [("cmp_tiewd", "cmp_ood", "compare ages", "#4c72b0", "-"), ("add_tiewd", "cmp_ood", "add to a number", "#8172b3", "-"),
                           ("mc_tiewd", "cmp_ood", "pick who lives in X", "#55a868", "-"), ("count_tiewd", "cnt_ood", "count residents", "#c44e52", "-"),
                           ("count_wd", "cnt_ood", "count, decay, untied", "#c44e52", "--"), ("count_plain", "cnt_ood", "count, plain", "#c44e52", ":")]:
    x, y = g(t, k); ax[0].plot(x, y, "o" + ls, color=col, label=lab, lw=1.8, ms=4)
ax[0].axhline(0.288, color="k", ls="--", lw=0.8); ax[0].text(60, 0.30, "count chance 0.288", fontsize=7)
ax[0].set_xlabel("training step"); ax[0].set_ylabel("accuracy on entities never asked about"); ax[0].set_ylim(0, 1.05)
ax[0].set_title("(a) held-out accuracy over training"); ax[0].legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
for k, lab, col in [("fwd", "fact recall (person -> city)", "#999999"), ("cnt_id", "count, trained cities", "#dd8452"),
                    ("ctx_ood", "count, residents in prompt", "#2ca02c"), ("cnt_ood", "count, held-out cities", "#c44e52")]:
    x, y = g("count_tiewd", k); ax[1].plot(x, y, "o-", color=col, label=lab, lw=1.8, ms=4)
ax[1].axhline(0.288, color="k", ls="--", lw=0.8)
ax[1].set_xlabel("training step"); ax[1].set_ylabel("accuracy"); ax[1].set_ylim(0, 1.05)
ax[1].set_title("(b) count, tied + decay: what is learned when"); ax[1].legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
plt.tight_layout(); plt.savefig("figs/fig2_curves.png", dpi=150)
