"""Stored-knowledge capability bed: facts live in the weights, every test asks for something no training example shows.
One script, three tasks (copied into idea-mlp-parametric-two-hop, idea-mlp-reversal, idea-moe-rare-skill):

  --task twohop   N entities, two relations r1, r2 (random maps). Trained: every one-hop fact [e r1 b], [e r2 c];
                  two-hop [e r1 r2 -> r2(r1(e))] only for in-distribution entities (share --id); the bridge form
                  [e r1 b r2 -> r2(b)] for in-distribution entities too.
                  Test: two-hop on held-out entities (their one-hop facts ARE trained) = two_ood.
                  Oracle: the bridge form on held-out entities = bridge_ood (same second hop, bridge given in context).
  --task reverse  N pairs a -> b (a, b disjoint token sets). Trained: every forward fact [a r b]; reverse [b r' a] for
                  share --id of pairs; the in-context form [a r b b r' -> a] for those pairs.
                  Test: reverse on held-out pairs = rev_ood. Oracle: in-context form on held-out pairs = ctx_ood.
  --task skill    Memorization load: N facts [e r1 b] (common). Rare skill: modular addition [x + y -> (x+y) mod p] at
                  share --q of examples, trained on half the (x, y) pairs. Test: held-out pairs = skill_ood.
                  --E > 0 replaces each MLP with E top-1 experts (switch aux); --force 1 is the oracle that sends every
                  token of skill examples to expert 0 and keeps fact tokens out of it.

Model: pre-norm transformer, RMSNorm, RoPE, QK-norm, SwiGLU (or experts), untied head, Muon on block matrices, Adam on the rest.
Examples are 6 tokens, left-padded; loss and accuracy only on the answer token.
usage: python3 kb.py --task twohop --steps 3000 --tag name    (appends one json line to --out)
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--bsl", type=int, default=2); p.add_argument("--btl", type=int, default=1); p.add_argument("--bsb", type=int, default=0); p.add_argument("--bw", type=float, default=1)
p.add_argument("--cmax", type=int, default=6); p.add_argument("--acc", type=int, default=0); p.add_argument("--born", type=int, default=0); p.add_argument("--rep", type=int, default=0); p.add_argument("--ppe", type=int, default=20); p.add_argument("--tau", type=float, default=.5); p.add_argument("--koff", type=int, default=5); p.add_argument("--acc7", type=int, default=0); p.add_argument("--accw", type=float, default=1); p.add_argument("--ages", type=int, default=20)
p.add_argument("--task", default="twohop", choices=["twohop", "reverse", "skill", "count", "cmp", "add", "mc"])
p.add_argument("--N", type=int, default=256); p.add_argument("--id", type=float, default=0.8); p.add_argument("--p", type=int, default=23)
p.add_argument("--q", type=float, default=0.02); p.add_argument("--E", type=int, default=0); p.add_argument("--force", type=int, default=0)
p.add_argument("--aux", type=float, default=0.01)
p.add_argument("--width", type=int, default=64); p.add_argument("--hid", type=int, default=256); p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4); p.add_argument("--batch", type=int, default=256); p.add_argument("--steps", type=int, default=3000)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--olr", type=float, default=0.01); p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--warm", type=int, default=50); p.add_argument("--cool", type=float, default=0.2); p.add_argument("--seconds", type=float, default=0)
p.add_argument("--trd", type=float, default=0); p.add_argument("--tie", type=int, default=0); p.add_argument("--mlr", type=float, default=1); p.add_argument("--minit", default="eye"); p.add_argument("--ewd", type=float, default=0); p.add_argument("--mwd", type=float, default=0); p.add_argument("--wdall", type=int, default=0); p.add_argument("--comp", default=""); p.add_argument("--cw", type=float, default=0.2); p.add_argument("--ent", type=int, default=1); p.add_argument("--pieces", type=int, default=0); p.add_argument("--aug", default="ent"); p.add_argument("--embsum", type=int, default=0); p.add_argument("--share", type=int, default=0); p.add_argument("--nv", type=int, default=0); p.add_argument("--nvw", type=float, default=1.0); p.add_argument("--nvall", type=int, default=0); p.add_argument("--nvh", type=int, default=0); p.add_argument("--nvk", type=int, default=16); p.add_argument("--nvr", type=int, default=0); p.add_argument("--threads", type=int, default=1); p.add_argument("--tag", default=""); p.add_argument("--out", default="results.jsonl")
a = p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(0)
HERE = os.path.dirname(os.path.abspath(__file__)); K = a.ent; L = 2 * (2 * K + 1)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- data
PAD, R1, R2, RINV, PLUS, MASK, BWD = 0, 1, 2, 3, 4, 5, 6; BASE = 7; CAUSAL = [True]
def hix(i): return (i * 2654435761) % a.nvh if a.nvh else i  # --nvh M: hash pair ids into M rows
def pad(seq): return [PAD] * (L - len(seq)) + list(seq)

if a.task == "twohop":
    # e is one token; the middle name b and the answer c are --ent tokens each; with --pieces P they are built from P shared pieces
    N = a.N; ent = BASE + np.arange(N)
    if a.pieces:
        P = a.pieces; combo = lambda off: off + np.stack(np.unravel_index(rng.choice(P ** K, N, replace=False), (P,) * K), 1)
        Bn, Cn = combo(BASE + N), combo(BASE + N + P); V = BASE + N + 2 * P
    else:
        Bn, Cn = (BASE + N + np.arange(N * K)).reshape(N, K), (BASE + N + N * K + np.arange(N * K)).reshape(N, K); V = BASE + N + 2 * N * K
    m1, m2 = rng.integers(0, N, N), rng.integers(0, N, N)
    perm = rng.permutation(N); idn = perm[:int(a.id * N)]; ood = perm[int(a.id * N):]
    one = [pad([ent[e], R1, *Bn[m1[e]]]) for e in range(N)] + [pad([*Bn[j], R2, *Cn[m2[j]]]) for j in range(N)]
    two = lambda es: [pad([ent[e], R1, R2, *Cn[m2[m1[e]]]]) for e in es]
    bridge = lambda es: [pad([ent[e], R1, *Bn[m1[e]], R2, *Cn[m2[m1[e]]]]) for e in es]
    train = [(np.array(one), 0.4), (np.array(two(idn)), 0.4), (np.array(bridge(idn)), 0.2)]
    if "idb" in a.comp.split("+"):  # identity bridge (2509.24653): zero-hop examples [b PLUS b] for every middle name
        train = [(t, w * (1 - a.cw)) for t, w in train] + [(np.array([pad([*Bn[j], PLUS, *Bn[j]]) for j in range(N)]), a.cw)]
    TWO_ID, BR_ID = np.array(two(idn)), np.array(bridge(idn))
    tests = dict(one=np.array(one), two_id=np.array(two(idn)), two_ood=np.array(two(ood)), bridge_ood=np.array(bridge(ood)))
elif a.task == "reverse":
    # names of K tokens; with --pieces P, each token of a name comes from P shared pieces per side (subword-like names)
    N = a.N
    if a.pieces:
        P = a.pieces; combo = lambda off: off + np.stack(np.unravel_index(rng.choice(P ** K, N, replace=False), (P,) * K), 1)
        An, Bn = combo(BASE), combo(BASE + P); V = BASE + 2 * P
    else:
        An, Bn = (BASE + np.arange(N * K)).reshape(N, K), (BASE + N * K + np.arange(N * K)).reshape(N, K); V = BASE + 2 * N * K
    tgt = rng.permutation(N); perm = rng.permutation(N); idn = perm[:int(a.id * N)]; ood = perm[int(a.id * N):]
    fa = lambda i: [*An[i], R1, *Bn[tgt[i]]]; ra = lambda i: [*Bn[tgt[i]], RINV, *An[i]]
    fwd = [pad(fa(i)) for i in range(N)]
    rev = lambda ii: [pad(ra(i)) for i in ii]
    ctx = lambda ii: [fa(i) + ra(i) for i in ii]
    rnd = np.array([[*An[i], R1, *Bn[j], *Bn[j], RINV, *An[i]] for i, j in rng.integers(0, N, (20000, 2))])  # random pairs: forces copying
    train = [(np.array(fwd), 0.5), (np.array(rev(idn)), 0.3), (rnd, 0.2)]
    if a.comp == "revaug":  # reverse-order augmentation for every pair: --aug ent keeps names intact [b r a], --aug tok reverses every token
        aug = [pad([*Bn[tgt[i]], R1, *An[i]]) if a.aug == "ent" else pad(fa(i)[::-1]) for i in range(N)]
        train = [(t, w * (1 - a.cw)) for t, w in train] + [(np.array(aug), a.cw)]
    if a.comp == "bwd":  # backward objective, shared weights (Belief-State-style): the fact read right to left after a BWD marker
        train = [(t, w * (1 - a.cw)) for t, w in train] + [(np.array([pad([BWD] + fa(i)[::-1]) for i in range(N)]), a.cw)]
    FWD = np.array(fwd)
    tests = dict(fwd=np.array(fwd), rev_id=np.array(rev(idn)), rev_ood=np.array(rev(ood)), ctx_ood=np.array(ctx(ood)))
elif a.task == "count":
    # --N cities, each with 1..cmax residents (single-token persons); facts [p R1 c]; query [c R2 -> count]; trained for in-dist cities only
    C, M = a.N, a.cmax; cnt = rng.integers(1, M + 1, C); NP = int(cnt.sum()); per = BASE + np.arange(NP); city = BASE + NP + np.arange(C)
    num = BASE + NP + C + np.arange(M + 1); V = BASE + NP + C + M + 1; home = np.repeat(np.arange(C), cnt)[rng.permutation(NP)]
    L = M + 3
    perm = rng.permutation(C); idn = perm[:int(a.id * C)]; ood = perm[int(a.id * C):]
    fwd = [pad([per[i], R1, city[home[i]]]) for i in range(NP)]
    if a.rep: fwd = [f for i, f in enumerate(fwd) for _ in range(rng.integers(1, a.rep + 1))]  # unequal repetition: each person's fact appears 1..rep times
    if a.born: born = rng.integers(0, C, NP); fwd += [pad([per[i], RINV, city[born[i]]]) for i in range(NP)]  # distractor relation: birth city, independent of home
    q = lambda cc: np.array([pad([city[c], R2, num[cnt[c]]]) for c in cc])
    res = [np.flatnonzero(home == c) for c in range(C)]
    ctx = lambda cc: np.array([pad([*per[res[c]], city[c], R2, num[cnt[c]]]) for c in cc])
    rk = rng.integers(1, M + 1, 20000)
    rnd = np.array([pad([*per[rng.choice(NP, k, replace=False)], city[rng.integers(C)], R2, num[k]]) for k in rk])  # in-context counting
    train = [(np.array(fwd), 0.45), (q(idn), 0.35), (rnd, 0.2)]
    if a.comp == "revaug":  # reverse facts [c R1 p] for every person (one-to-many), Golovneva-style augmentation
        train = [(t, w * (1 - a.cw)) for t, w in train] + [(np.array([pad([city[home[i]], R1, per[i]]) for i in range(NP)]), a.cw)]
    FWD = np.array(fwd)
    tests = dict(fwd=FWD, cnt_id=q(idn), cnt_ood=q(ood), ctx_ood=ctx(ood))
    CD_T, CD_S = ctx(idn)[:, :-1], q(idn)[:, :-1]  # context distillation: teacher sees the residents, student only [c R2]
    print(f"count: {NP} persons, {C} cities, chance (most common count) {np.bincount(cnt[ood]).max() / len(ood):.3f}")
elif a.task == "cmp":
    # --N persons, ages 0..ages-1; facts [p R1 age]; query [p1 p2 R2 -> PLUS if p1 older else MASK]; trained on in-dist pairs only
    N, A = a.N, a.ages; per = BASE + np.arange(N); age_t = BASE + N + np.arange(A); V = BASE + N + A; age = rng.integers(0, A, N)
    L = 10
    perm = rng.permutation(N); idn = perm[:int(a.id * N)]; ood = perm[int(a.id * N):]
    fwd = [pad([per[i], R1, age_t[age[i]]]) for i in range(N)]
    def pairs(pool, n):
        x = rng.choice(pool, (n * 2, 2)); x = x[age[x[:, 0]] != age[x[:, 1]]]; return x[:n]
    ans = lambda i, j: PLUS if age[i] > age[j] else MASK
    q = lambda pp: np.array([pad([per[i], per[j], R2, ans(i, j)]) for i, j in pp])
    ctx = lambda pp: np.array([pad([per[i], R1, age_t[age[i]], per[j], R1, age_t[age[j]], per[i], per[j], R2, ans(i, j)]) for i, j in pp])
    TR = pairs(idn, 20000); rp = pairs(np.arange(N), 20000)
    train = [(np.array(fwd), 0.45), (q(TR), 0.35), (ctx(rp), 0.2)]
    FWD = np.array(fwd)
    tests = dict(fwd=FWD, cmp_id=q(pairs(idn, 2048)), cmp_ood=q(pairs(ood, 2048)), ctx_ood=ctx(pairs(ood, 2048)))
elif a.task == "mc":
    # --N persons, N/2 cities; facts [p R1 c]; query [a b c d X R2 -> the candidate living in X], 4 candidates from different cities; trained when the answer is an in-dist person
    N, C = a.N, a.N // 2; per = BASE + np.arange(N); city = BASE + N + np.arange(C); V = BASE + N + C; home = rng.integers(0, C, N)
    L = 19
    perm = rng.permutation(N); idn = perm[:int(a.id * N)]; ood = perm[int(a.id * N):]
    fwd = [pad([per[i], R1, city[home[i]]]) for i in range(N)]
    def mcs(pool, n):
        out = []
        while len(out) < n:
            t = rng.choice(pool); d = rng.choice(N, 3, replace=False)
            if len({home[t], *home[d]}) == 4: c = [t, *d]; rng.shuffle(c); out.append((c, t))
        return out
    q = lambda qq: np.array([pad([*per[c], city[home[t]], R2, per[t]]) for c, t in qq])
    ctx = lambda qq: np.array([pad([x for i in c for x in (per[i], R1, city[home[i]])] + [*per[c], city[home[t]], R2, per[t]]) for c, t in qq])
    train = [(np.array(fwd), 0.45), (q(mcs(idn, 5000)), 0.35), (ctx(mcs(np.arange(N), 5000)), 0.2)]
    if "revaug" in a.comp.split("+"): train.append((np.array([pad([city[home[i]], RINV, per[i]]) for i in range(N)]), a.cw))
    tests = dict(fwd=np.array(fwd), cmp_id=q(mcs(idn, 2048)), cmp_ood=q(mcs(ood, 2048)), ctx_ood=ctx(mcs(ood, 2048)))
    cdp = mcs(idn, 4096); CD_T, CD_S = ctx(cdp)[:, :-1], q(cdp)[:, :-1]
    print("chance .25 among candidates")
elif a.task == "add":
    # --N persons, numbers 0..ages-1; facts [p R1 n]; query [p k R2 -> (n + k) mod ages], k in 0..koff-1; trained for in-dist persons only
    N, A = a.N, a.ages; per = BASE + np.arange(N); nt = BASE + N + np.arange(A); V = BASE + N + A; val = rng.integers(0, A, N)
    L = 8
    perm = rng.permutation(N); idn = perm[:int(a.id * N)]; ood = perm[int(a.id * N):]
    fwd = [pad([per[i], R1, nt[val[i]]]) for i in range(N)]
    def qs(pool, n): return np.stack([rng.choice(pool, n), rng.integers(0, a.koff, n)], 1)
    q = lambda pk: np.array([pad([per[i], nt[k], R2, nt[(val[i] + k) % A]]) for i, k in pk])
    ctx = lambda pk: np.array([pad([per[i], R1, nt[val[i]], per[i], nt[k], R2, nt[(val[i] + k) % A]]) for i, k in pk])
    train = [(np.array(fwd), 0.45), (q(qs(idn, 20000)), 0.35), (ctx(qs(np.arange(N), 20000)), 0.2)]
    if "revaug" in a.comp.split("+"): train.append((np.array([pad([nt[val[i]], RINV, per[i]]) for i in range(N)]), a.cw))
    tests = dict(fwd=np.array(fwd), cmp_id=q(qs(idn, 2048)), cmp_ood=q(qs(ood, 2048)), ctx_ood=ctx(qs(ood, 2048)))
    cdp = qs(idn, 4096); CD_T, CD_S = ctx(cdp)[:, :-1], q(cdp)[:, :-1]
    print("chance", round(1 / A, 3))
else:
    N, P = a.N, a.p; ent = BASE + np.arange(N); num = BASE + N + np.arange(P); V = BASE + N + P
    m1 = rng.integers(0, N, N)
    facts = np.array([pad([ent[e], R1, ent[m1[e]]]) for e in range(N)])
    pairs = np.array([(x, y) for x in range(P) for y in range(P)]); pairs = pairs[rng.permutation(len(pairs))]
    h = len(pairs) // 2
    add = lambda pp: np.array([pad([num[x], PLUS, num[y], num[(x + y) % P]]) for x, y in pp])
    train = [(facts, 1 - a.q), (add(pairs[:h]), a.q)]
    tests = dict(facts=facts, skill_id=add(pairs[:h]), skill_ood=add(pairs[h:]))

def batch(n):
    k = rng.choice(len(train), n, p=[w for _, w in train])
    return torch.tensor(np.stack([train[j][0][rng.integers(len(train[j][0]))] for j in k]))

# ---------------------------------------------------------------- model
def rope(x):
    t, d = x.shape[-2], x.shape[-1]
    f = 1.0 / 10000 ** (torch.arange(0, d, 2).float() / d); ang = torch.outer(torch.arange(t).float(), f); c, sn = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]; return torch.stack([x1 * c - x2 * sn, x1 * sn + x2 * c], -1).flatten(-2)


class MLP(nn.Module):
    def __init__(s, d, h):
        super().__init__(); E = max(a.E, 1); s.E = a.E
        s.w1 = nn.Parameter(torch.randn(E, d, h) * d ** -0.5); s.w3 = nn.Parameter(torch.randn(E, d, h) * d ** -0.5)
        s.w2 = nn.Parameter(torch.randn(E, h, d) * h ** -0.5)
        if a.E: s.router = nn.Parameter(torch.randn(a.E, d) * 0.01)
        s.g = nn.Parameter(torch.tensor(float(a.trd)))  # gain of the transposed (value -> key) read

    def forward(s, x, force):
        b, t, d = x.shape; x = x.reshape(-1, d)
        if not s.E:
            y = (F.silu(x @ s.w1[0]) * (x @ s.w3[0])) @ s.w2[0]
            if a.trd: y = y + s.g * (F.silu(x @ s.w2[0].T) @ s.w1[0].T)
            return y.reshape(b, t, d), 0.0
        lg = x @ s.router.T
        if force is not None:  # oracle: skill-example tokens -> expert 0 only, other tokens never expert 0
            f = force.reshape(-1)[:, None]; lg = torch.where(f, torch.full_like(lg, -1e4).index_fill(1, torch.tensor([0]), 1e4), lg.index_fill(1, torch.tensor([0]), -1e4))
        pr = F.softmax(lg, 1); top = pr.argmax(1); g = torch.zeros_like(pr).scatter(1, top[:, None], pr.gather(1, top[:, None]))
        hid = F.silu(torch.einsum("td,edh->teh", x, s.w1)) * torch.einsum("td,edh->teh", x, s.w3)
        y = torch.einsum("teh,ehd,te->td", hid, s.w2, g)
        aux = s.E * (F.one_hot(top, s.E).float().mean(0) * pr.mean(0)).sum()
        return y.reshape(b, t, d), aux


class Block(nn.Module):
    def __init__(s, d, H):
        super().__init__(); s.H, s.dk = H, d // H
        s.n1, s.n2, s.qn, s.kn = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(d // H), nn.RMSNorm(d // H)
        s.q, s.k, s.v, s.o = (nn.Linear(d, d, bias=False) for _ in range(4)); s.mlp = MLP(d, a.hid)

    def forward(s, x, force):
        b, t, d = x.shape; h = s.n1(x); sp = lambda z: z.view(b, t, s.H, s.dk).transpose(1, 2)
        y = F.scaled_dot_product_attention(rope(s.qn(sp(s.q(h)))), rope(s.kn(sp(s.k(h)))), sp(s.v(h)), is_causal=CAUSAL[0])
        x = x + s.o(y.transpose(1, 2).reshape(b, t, d)); y, aux = s.mlp(s.n2(x), force)
        return x + y, aux


class Model(nn.Module):
    def __init__(s, d, nl, H):
        super().__init__(); s.emb = nn.Embedding(V, d); nn.init.normal_(s.emb.weight, std=d ** -0.5)
        s.blocks = nn.ModuleList(Block(d, H) for _ in range(a.share or nl)); s.nl = nl; s.norm = nn.RMSNorm(d); s.head = nn.Linear(d, V, bias=False)
        if a.acc:  # target-side accumulator: ACC[y] += detached final hidden at every position whose target is y (written by training, not learned)
            s.register_buffer("PP", torch.zeros(V)); s.register_buffer("ACC", torch.zeros(V, d)); s.register_buffer("CNT", torch.zeros(V)); s.register_buffer("C2", torch.zeros(V, V)); s.Wc2 = nn.Linear(V, d, bias=False); s.Wacc = nn.Linear(d, d, bias=False); s.uacc = nn.Parameter(torch.randn(d) * 0.1)
        s.M = nn.Parameter(torch.eye(d) if a.minit == "eye" else torch.randn(d, d) / d ** 0.5)  # --tie 2: head = emb M (learned map between input and output roles)
        if a.tie == 3: s.head.weight.data.copy_(s.emb.weight.data)  # --tie 3: tied at init only
        # --nv: name vectors, one row per two-token sequence (prev, cur). 1 = added at the input only; 2 = also the output of a
        # name head that predicts the whole upcoming name (tied); 3 = name head with its own separate output rows (untied)
        if a.nv in (9, 10):
            if a.nvr: s.P = nn.Parameter(torch.randn(V, d, a.nvr) * d ** -0.5); s.Q = nn.Parameter(torch.randn(V, d, a.nvr) * a.nvr ** -0.5)
            else: s.A = nn.Parameter(torch.randn(V, d, d) * d ** -0.5)
        if a.nv == 10: s.A2 = nn.Parameter(torch.randn(V, d, d) * d ** -0.5)  # control: input side uses its own matrices
        if a.nv == 6: s.U = nn.Parameter(torch.randn(V, d) * 0.5)
        if a.nv and a.nv not in (6, 9, 10): s.T = nn.Embedding(a.nvh or V * V, d); nn.init.normal_(s.T.weight, std=d ** -0.5)
        if a.nv in (3, 5): s.TH = nn.Parameter(torch.randn(V * V, d) * d ** -0.5)

    def Pm(s, i): return F.embedding(i, s.P.view(V, -1)).view(*i.shape, *s.P.shape[1:])
    def Qm(s, i): return F.embedding(i, s.Q.view(V, -1)).view(*i.shape, *s.Q.shape[1:])
    def Am(s, i): return torch.einsum("btir,btjr->btij", s.P[i], s.Q[i]) if a.nvr else F.embedding(i, s.A.view(V, -1)).view(*i.shape, s.A.shape[1], s.A.shape[2])

    def forward(s, ids):
        force = None
        if a.E and a.force: force = (ids == PLUS).any(1, keepdim=True).expand_as(ids)
        x = s.emb(ids) + (F.embedding(ids, s.head.weight) if a.embsum else 0); aux = 0.0
        prv = F.pad(ids, (1, 0))[:, :-1]
        if a.acc == 1: x = x + a.accw * s.Wacc(s.ACC[ids] / (s.ACC.norm(dim=-1).mean() + 1e-6))  # content: sum of hidden states that predicted this token
        if a.acc in (2, 6): x = x + a.accw * (s.CNT[ids] / (s.CNT.mean() + 1e-6))[..., None] * s.uacc  # control: target frequency only
        if a.acc == 4: c2 = s.C2[:, ids].permute(1, 2, 0); x = x + a.accw * s.Wc2(c2 / (s.C2.sum(0).mean() + 1e-6))  # predecessor-count column of each token
        if a.acc in (5, 7): x = x + a.accw * (s.PP[ids] / (s.PP.sum() / (s.PP > 0).sum().clamp(min=1) + 1e-6 if a.acc7 == 2 else 1))[..., None] * s.uacc  # self-probe: log perplexity of the model's own prediction after [t R1]
        if a.acc == 3: x = x + a.accw * s.Wacc(s.ACC[ids] / (s.CNT[ids, None] + 1e-6))  # control: mean instead of sum (no count in it)
        if a.nv == 6: x = x + a.nvw * s.U[prv] * s.head.weight[ids]
        elif a.nv == 9 and a.nvr: x = x + a.nvw * torch.einsum("btir,btr->bti", s.Pm(prv), torch.einsum("btjr,btj->btr", s.Qm(prv), s.head.weight[ids]))
        elif a.nv == 9: x = x + a.nvw * torch.einsum("btij,btj->bti", s.Am(prv), s.head.weight[ids])
        elif a.nv == 10: x = x + a.nvw * torch.einsum("btij,btj->bti", s.A2[prv], s.head.weight[ids])
        elif a.nv: x = x + s.T(hix(prv * V + ids))
        hs = [x]
        for i in range(s.nl): x, ax = s.blocks[i % len(s.blocks)](x, force); aux = aux + ax; hs.append(x)
        s.hs = hs
        hn = s.norm(x); s.hn = hn
        if a.nv == 5:  # control: same pair-conditioned output, but its pair rows are a separate table from the input pair table
            return s.head(hn) + a.nvw * torch.einsum("btd,btvd->btv", hn, F.embedding(ids[:, :, None] * V + torch.arange(V), s.TH)), aux
        if a.nv == 4:  # pair-conditioned output: logit(y) += h . T[(current token, y)], the same row the input reads when y follows
            return s.head(hn) + a.nvw * torch.einsum("btd,btvd->btv", hn, s.T(hix(ids[:, :, None] * V + torch.arange(V)))), aux
        if a.nv == 7:  # pair term only on the token head's top-k candidates (+ the target in training): cost k rows per position, not V
            base = s.head(hn); s.base = base; c = base.topk(a.nvk, -1).indices
            if s.training and getattr(s, "tgt", None) is not None: c = torch.cat([c, s.tgt[..., None]], -1)
            corr = torch.einsum("btd,btkd->btk", hn, s.T(hix(ids[..., None] * V + c)))
            if c.shape[-1] > a.nvk: corr[..., -1] = corr[..., -1] * ~(c[..., :-1] == c[..., -1:]).any(-1)  # no double add
            return base.scatter_add(-1, c, a.nvw * corr), aux
        if a.nv in (9, 10):  # per-token matrix: pair row (c, y) = A[c] @ Wout[y]; logit(y) += (A[c]^T h) . Wout[y]; input adds A[prev] @ Wout[cur]
            if a.nvr: return s.head(hn + a.nvw * torch.einsum("btjr,btr->btj", s.Qm(ids), torch.einsum("btir,bti->btr", s.Pm(ids), hn))), aux
            return s.head(hn + a.nvw * torch.einsum("btij,bti->btj", s.Am(ids), hn)), aux
        if a.nv == 6:  # factorized pair rows U[c] * Wout[y]: output logit(y) += (h * U[c]) . Wout[y], input adds U[prev] * Wout[cur]
            return s.head(hn * (1 + a.nvw * s.U[ids])), aux
        if a.tie == 1: return hn @ s.emb.weight.T, aux
        if a.tie == 2: return hn @ (s.emb.weight @ s.M).T, aux
        if a.tie == 4: return hn @ (s.emb.weight @ s.M).T + s.head(hn), aux  # map + free head
        if a.tie == 5: return hn @ F.normalize(s.emb.weight @ s.M, dim=-1).T * a.width ** 0.5, aux  # map, unit-norm rows
        if a.tie == 6: return hn @ (s.emb.weight @ s.M.T @ s.M).T, aux  # symmetric map M^T M
        return s.head(hn), aux


def ns(G, steps=5):
    A, B, C = 3.4445, -4.7750, 2.0315; X = G / (G.norm() + 1e-7); tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    for _ in range(steps): M = X @ X.T; X = A * X + (B * M + C * M @ M) @ X
    return X.T if tr else X


class Muon(torch.optim.Optimizer):
    def __init__(s, ps, lr): super().__init__(ps, dict(lr=lr))

    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for w in g["params"]:
                if w.grad is None: continue
                m = s.state[w].setdefault("m", torch.zeros_like(w)); m.mul_(0.95).add_(w.grad); u = w.grad + 0.95 * m
                for ws, us in (zip(w, u) if w.ndim == 3 else [(w, u)]):
                    if a.wd: ws.mul_(1 - g["lr"] * a.wd)
                    ws.add_(ns(us), alpha=-g["lr"] * max(1, ws.shape[0] / ws.shape[1]) ** 0.5)


def main():
    m = Model(a.width, a.layers, a.heads)
    mats = [w for nm, w in m.named_parameters() if nm.startswith("blocks") and w.ndim >= 2 and "router" not in nm]
    rest = [w for w in m.parameters() if all(w is not z for z in mats) and w is not m.M and w is not m.emb.weight]
    muon = Muon(mats, a.lr); adam = torch.optim.Adam([dict(params=rest, lr=a.olr, k=1), dict(params=[m.M], lr=a.olr * a.mlr, k=a.mlr), dict(params=[m.emb.weight], lr=a.olr, k=1)], lr=a.olr, betas=(0.9, 0.95))

    @torch.no_grad()
    def acc(X):
        X = torch.tensor(X[:2048]); m.eval(); lg, _ = m(X[:, :-1]); m.train()
        return round(float((lg[:, -K:].argmax(-1) == X[:, -K:]).all(1).float().mean()), 4)

    t0 = time.time(); curve = []; step = 0
    for step in range(a.steps):
        if a.seconds and time.time() - t0 > a.seconds: break
        sc = min((step + 1) / a.warm, 1.0, (a.steps - step) / (a.cool * a.steps))
        muon.param_groups[0]["lr"] = a.lr * sc
        for g in adam.param_groups: g["lr"] = a.olr * g["k"] * sc
        if a.ewd:
            with torch.no_grad(): m.emb.weight.mul_(1 - a.ewd * a.olr * sc); m.head.weight.mul_(1 - a.ewd * a.olr * sc)
        if a.wd and a.wdall:  # decay every Adam parameter too (embedding, head, M, norms), same as th.py --wdall
            with torch.no_grad():
                for g in adam.param_groups:
                    for w in g["params"]: w.mul_(1 - a.olr * sc * a.wd)
        if a.mwd:
            with torch.no_grad(): m.M.mul_(1 - a.mwd * a.olr * a.mlr * sc)
        x = batch(a.batch); m.tgt = x[:, 1:]; lg, aux = m(x[:, :-1])
        loss = F.cross_entropy(lg[:, -K:].reshape(-1, lg.shape[-1]), x[:, -K:].reshape(-1)) + a.aux * aux
        if a.acc:
            with torch.no_grad(): y = x[:, -K:].reshape(-1); m.ACC.index_add_(0, y, m.hn[:, -K:].reshape(-1, a.width).detach()); m.CNT.index_add_(0, y, torch.ones(len(y)) if a.acc != 6 else ((x[:, -K - 1:-1].reshape(-1) == R1) & (F.softmax(lg[:, -K:].reshape(-1, lg.shape[-1]).detach(), -1).gather(1, y[:, None])[:, 0] < a.tau)).float()); pv = x[:, -K - 1:-1].reshape(-1); m.C2.index_put_((pv, y), torch.ones(len(y)), accumulate=True)
        if a.acc in (5, 7) and step % a.ppe == 0:  # refresh the probe table: one batched no-grad pass over [t R1] for every token t
            with torch.no_grad():
                pr = torch.tensor([pad([t, R1, PAD])[:-1] for t in range(V)]); m.eval(); pl = F.log_softmax(m(pr)[0][:, -1], -1); m.train()
                m.PP.copy_(-(pl.exp() * pl).sum(-1) if a.acc == 5 else pl.exp().sum(0) if a.acc7 == 0 else F.one_hot(pl.argmax(-1), V).float()[pl.max(-1).values.exp() > .5].sum(0))  # acc 7: column sums = how many tokens the model itself sends to each answer
        if a.nv == 8:  # in-batch contrastive pair loss: position t scores the pair rows (x_t, x_t+1) of every position in the batch
            xi, xt = x[:, :-1].reshape(-1), x[:, 1:].reshape(-1); ok = (xi != PAD) & (xt != PAD)
            pid = hix(xi[ok] * V + xt[ok]); q = m.hn.reshape(-1, m.hn.shape[-1])[ok]; R = m.T(pid)
            sim = q @ R.T; same = pid[:, None] == pid[None, :]; sim = sim.masked_fill(same & ~torch.eye(len(pid), dtype=torch.bool), -1e9)
            loss = loss + a.nvw * F.cross_entropy(sim, torch.arange(len(pid)))
        if a.nv == 7: loss = loss + F.cross_entropy(m.base[:, -K:].reshape(-1, V), x[:, -K:].reshape(-1))  # token head must rank the answer alone
        if a.nv in (2, 3):  # name head: the position before the answer predicts the whole answer name as one class
            W = m.T.weight if a.nv == 2 else m.TH
            if a.nvall:  # no name boundaries: every position predicts its next two tokens as one class (pairs with PAD ignored)
                tg = torch.where((x[:, 1:-1] == PAD) | (x[:, 2:] == PAD), -100, x[:, 1:-1] * V + x[:, 2:])
                j = (torch.rand(tg.shape) * (tg >= 0)).argmax(1)  # one random valid position per sequence per step
                loss = loss + a.nvw * F.cross_entropy(m.hn[torch.arange(len(j)), j] @ W.T, tg[torch.arange(len(j)), j])
            else: loss = loss + a.nvw * F.cross_entropy(m.hn[:, -K] @ W.T, x[:, -2] * V + x[:, -1])
        if "cd" in a.comp.split("+"):  # context distillation (Padmanabhan et al. 2023 / CODI-style output matching), in-dist cities only
            ix = rng.integers(len(CD_T), size=a.batch // 2)
            with torch.no_grad(): pt = F.softmax(m(torch.tensor(CD_T[ix]))[0][:, -1], -1)
            loss = loss + a.bw * F.kl_div(F.log_softmax(m(torch.tensor(CD_S[ix]))[0][:, -1], -1), pt, reduction="batchmean")
        if "bsa" in a.comp.split("+"):  # bridge-state alignment: two-hop hidden state at R2 (layer bsl) matches the written-bridge state (layer btl), in-dist only
            ix = rng.integers(len(TWO_ID), size=a.bsb or a.batch // 2); xs, xt = torch.tensor(TWO_ID[ix]), torch.tensor(BR_ID[ix]); j = xs.shape[1] - K - 1
            Ls = [(a.bsl, a.btl)] if a.bsl >= 0 else [(l, l) for l in range(1, a.layers + 1)]  # bsl -1: every layer (CODI form)
            with torch.no_grad(): m(xt[:, :-1]); ht = [F.rms_norm(m.hs[t][:, j], (a.width,)) for _, t in Ls]
            m(xs[:, :-1]); loss = loss + a.bw * sum(F.mse_loss(F.rms_norm(m.hs[l][:, j], (a.width,)), h) for (l, _), h in zip(Ls, ht)) / len(Ls)
        if a.comp == "bico":  # BICO-style: bidirectional attention over the fact, blank-infill the first entity
            f = torch.tensor(FWD[rng.integers(len(FWD), size=a.batch)]); pos = slice(L - 2 * K - 1, L - K - 1); inp = f.clone(); inp[:, pos] = MASK
            CAUSAL[0] = False; lb, _ = m(inp); CAUSAL[0] = True
            loss = loss + a.cw / (1 - a.cw) * F.cross_entropy(lb[:, pos].reshape(-1, lb.shape[-1]), f[:, pos].reshape(-1))
        loss.backward()
        for o in (muon, adam): o.step()
        m.zero_grad(set_to_none=True)
        if (step + 1) % max(1, a.steps // 5) == 0: curve.append(dict(step=step + 1, **{k: acc(v) for k, v in tests.items()}))
    res = {k: acc(v) for k, v in tests.items()}; s = round(time.time() - t0, 2)
    rec = dict(name=a.tag, args=vars(a), steps_done=step + 1, seconds=s, **res, curve=curve)
    if a.acc in (5, 7) and a.task == "count": pc = m.PP[torch.tensor(city)].numpy(); print("diag", a.tag, "corr(PP, count)", round(float(np.corrcoef(pc, cnt)[0, 1]), 3), "mean PP by count", [round(float(pc[cnt == k].mean()), 2) for k in range(1, M + 1)])
    with open(os.path.join(HERE, a.out), "a") as fo: fo.write(json.dumps(rec) + "\n")
    print(f"{a.task} nvall={a.nvall} nv={a.nv} nvw={a.nvw} wdall={a.wdall} K={K} P={a.pieces} aug={a.aug} comp={a.comp} mwd={a.mwd} id={a.id} tie={a.tie} mlr={a.mlr} mi={a.minit} ewd={a.ewd} N={a.N} w={a.width} L={a.layers} es={a.embsum} share={a.share} wd={a.wd} b={a.batch} E={a.E} force={a.force} lr={a.lr} steps={step + 1}: " + " ".join(f"{k} {v:.3f}" for k, v in res.items()) + f" | {s} s", flush=True)


if __name__ == "__main__":
    main()
