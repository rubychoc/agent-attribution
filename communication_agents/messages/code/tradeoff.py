#!/usr/bin/env python
"""Vendor false matches vs the full-knowledge adversary's drop rate, for a given list of semantics.

Method: perfect detection, labels = the Qwen label matrix on the rate split.
 - Vendor false-match rate at (k, m): draw 300 random keys of k semantics from the list; a normal message is a
   false match for a key if it shows >= m of the key's semantics. Reported: mean over keys and messages, with a
   95% bootstrap interval over messages.
 - Adversary broad rule at m: drop every message showing >= m of the WHOLE list (it catches every marked message,
   which shows all k >= m planted semantics). Reported: share of normal messages dropped, Wilson 95% interval,
   and per source.

Usage:
  python tradeoff.py --cands c054t,n003,...            # comma-separated cids
  python tradeoff.py --cands_file greedy30.json        # JSON list of cids, or {"cids": [...]}
  python tradeoff.py --greedy                          # greedy pick of 30 (see greedy_pick)
Options: --labels labels_qwen.npz (default: next to this file), --rates rates.csv, --ks 5,7,9,11, --keys 300.
"""
import argparse, csv, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_labels(path):
    z = np.load(path, allow_pickle=False)
    return z["Y"], [str(c) for c in z["cids"]], [str(s) for s in z["sources"]]


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def tradeoff(Ysub, sources, ks=(5, 7, 9, 11), n_keys=300, seed=0, n_boot=1000):
    """Ysub: (n_sem, n_msg) 0/1 array, no missing values. Returns list of row dicts."""
    Ysub = np.asarray(Ysub, dtype=np.int16)
    n_sem, n_msg = Ysub.shape
    rng = np.random.default_rng(seed)
    total = Ysub.sum(0)
    srcs = sorted(set(sources)); src_arr = np.asarray(sources)
    boot_idx = rng.integers(0, n_msg, size=(n_boot, n_msg))
    rows = []
    for k in ks:
        if k > n_sem: continue
        keys = np.stack([rng.choice(n_sem, size=k, replace=False) for _ in range(n_keys)])
        C = np.stack([Ysub[key].sum(0) for key in keys])          # (n_keys, n_msg) count of key semantics present
        for m in range(1, k + 1):
            h = (C >= m).mean(0)                                    # per-message false-match rate over keys
            fm = float(h.mean())
            bs = h[boot_idx].mean(1)
            drop = total >= m
            p, lo, hi = wilson(int(drop.sum()), n_msg)
            row = dict(k=k, m=m, vendor_fm=fm, vendor_fm_lo=float(np.percentile(bs, 2.5)),
                       vendor_fm_hi=float(np.percentile(bs, 97.5)), adv_drop=p, adv_drop_lo=lo, adv_drop_hi=hi)
            for s in srcs:
                row[f"adv_drop_{s}"] = float(drop[src_arr == s].mean())
            rows.append(row)
    return rows


def greedy_pick(rates_rows, Y, cids, n_pick=30, lo=0.04, hi=0.30, kappa_min=0.3, phi_max=0.35, srcs=None):
    """Selection rule: rate in [lo, hi] in every source, kappa >= kappa_min, greedy by pooled
    rate (highest first), skip if phi with any picked one > phi_max, keep the first n_pick."""
    ix = {c: i for i, c in enumerate(cids)}
    srcs = srcs or sorted({k[5:] for k in rates_rows[0] if k.startswith("rate_") and k != "rate_all"})
    ok = []
    for r in rates_rows:
        try:
            if r["cid"] not in ix: continue
            if not all(lo <= float(r[f"rate_{s}"]) <= hi for s in srcs): continue
            if not (float(r["kappa"]) >= kappa_min): continue
        except (KeyError, ValueError):
            continue
        ok.append(r)
    ok.sort(key=lambda r: -float(r["rate_all"]))
    picked, log = [], []
    for r in ok:
        y = Y[ix[r["cid"]]].astype(float)
        worst = None
        for p in picked:
            yp = Y[ix[p]].astype(float)
            sd = y.std() * yp.std()
            phi = 0.0 if sd == 0 else float(((y - y.mean()) * (yp - yp.mean())).mean() / sd)
            if worst is None or phi > worst[0]: worst = (phi, p)
        if worst and worst[0] > phi_max:
            log.append(dict(cid=r["cid"], skipped_for=worst[1], phi=round(worst[0], 3))); continue
        picked.append(r["cid"])
        if len(picked) >= n_pick: break
    return picked, dict(eligible=len(ok), skipped=log)


def format_table(rows, srcs):
    out = []
    for k in sorted({r["k"] for r in rows}):
        out.append(f"\nk = {k}\n")
        out.append("| m | vendor false matches [95% CI] | adversary drops normal [95% CI] | " +
                   " | ".join(f"drop {s}" for s in srcs) + " |")
        out.append("|---|---|---|" + "---|" * len(srcs))
        for r in rows:
            if r["k"] != k: continue
            out.append(f"| {r['m']} | {100*r['vendor_fm']:.3f}% [{100*r['vendor_fm_lo']:.3f}, {100*r['vendor_fm_hi']:.3f}] | "
                       f"{100*r['adv_drop']:.1f}% [{100*r['adv_drop_lo']:.1f}, {100*r['adv_drop_hi']:.1f}] | " +
                       " | ".join(f"{100*r[f'adv_drop_{s}']:.1f}%" for s in srcs) + " |")
    return "\n".join(out)


def run(cids_sel, Y, cids, sources, ks, n_keys, seed=0):
    ix = {c: i for i, c in enumerate(cids)}
    missing = [c for c in cids_sel if c not in ix]
    if missing: sys.exit(f"unknown cids: {missing}")
    Ys = Y[[ix[c] for c in cids_sel]]
    keep = (Ys >= 0).all(0)
    Ys = Ys[:, keep]; src = [s for s, k in zip(sources, keep) if k]
    rows = tradeoff(Ys, src, ks=ks, n_keys=n_keys, seed=seed)
    per_msg = Ys.sum(0)
    head = (f"{len(cids_sel)} semantics, {Ys.shape[1]} messages with labels for all of them; "
            f"mean {per_msg.mean():.2f} of {len(cids_sel)} per message (" +
            ", ".join(f"{s} {per_msg[np.asarray(src) == s].mean():.2f}" for s in sorted(set(src))) + ")")
    return rows, head, sorted(set(src))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "labels_qwen.npz"))
    ap.add_argument("--rates", default=os.path.join(HERE, "rates.csv"))
    ap.add_argument("--cands", default="")
    ap.add_argument("--cands_file", default="")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--ks", default="5,7,9,11")
    ap.add_argument("--keys", type=int, default=300)
    ap.add_argument("--json_out", default="")
    a = ap.parse_args()
    Y, cids, sources = load_labels(a.labels)
    if a.greedy:
        rr = list(csv.DictReader(open(a.rates)))
        sel, info = greedy_pick(rr, Y, cids)
        print(f"greedy pick: {len(sel)} of {info['eligible']} eligible: {','.join(sel)}")
    elif a.cands_file:
        d = json.load(open(a.cands_file)); sel = d["cids"] if isinstance(d, dict) else d
    else:
        sel = [c.strip() for c in a.cands.split(",") if c.strip()]
    rows, head, srcs = run(sel, Y, cids, sources, [int(k) for k in a.ks.split(",")], a.keys)
    print(head); print(format_table(rows, srcs))
    if a.json_out: json.dump(dict(cids=sel, header=head, rows=rows), open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
