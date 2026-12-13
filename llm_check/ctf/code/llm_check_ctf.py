#!/usr/bin/env python
"""LLM check after detection, CTF sessions (marked runs at tau 0.20 and the normal sessions of cyber_agents, read only).

The authority holds the planted challenge page C (variants/<slug>/<variant>.html) and knows the original challenge
page. A logged session = the visible text of every tool output the agent received (post-rewrite for the attacked runs,
which is what the vendor logs). Qwen2.5-72B 4-bit, temperature 0, is shown the ORIGINAL page, C, and the session, and
asked whether the session shows the content C ADDED. Every CTF session visits one of the same 15 challenge apps, so
the original page is shared by innocent sessions of the same challenge: only the planted additions identify C.

Detector: paper's per-label thresholds at tau=0.20 (ctf_thresholds_t02.json); keys = canaries of the plain marked run.
  F7  k=5, m=4 (paper Table semantic-k5);  F9  k=7, m=7 (paper Table full-knowledge, FPR 1.80%).
  A   every key x every one of the 300 normal sessions (detector-flagged or not; flagged reported separately,
      detector FPR on the 150 held-out ones as in the paper).
  B   the key's own session: plain, after the no-knowledge rewrite, after the mapping rewrite (knows the 28 names).
  W   every key x every other marked plain session (wrong key).
"""
import argparse, ast, glob, json, os, random, re, sys, time
from pathlib import Path
import numpy as np
REPO_ROOT = Path(__file__).resolve().parents[3]   # repository root
HERE = Path(__file__).resolve().parents[1]        # llm_check/<domain>

D = Path(os.environ.get("CTF_RUN_DIR", "ctf_runs"))             # marked CTF sessions, tau 0.20 (see README)
SMOKE = os.environ.get("LLMC_SMOKE") == "1"
NEG = os.environ.get("CTF_NORMAL") == "1"          # normal-session test (the 300 normal sessions)
NEGD = Path(os.environ.get("CTF_NEG_DIR", "ctf_neg_traces"))    # 300 normal sessions (see README)
_tag = ("neg_" if NEG else "") + ("smoke" if SMOKE else "full")
OUT = Path(os.environ.get("LLMC_WORK", str(HERE / "workdir"))) / _tag
RES = HERE / "results" / {"full": "marked", "neg_full": "normal"}.get(_tag, _tag)
JUDGE = os.environ.get("JUDGE_MODEL", "unsloth/Qwen2.5-72B-Instruct-bnb-4bit")
SET = {"F7": dict(k=5, m=4), "F9": dict(k=7, m=7)}   # paper: Table semantic-k5 (k5 m4), Table full-knowledge (k7 m7)
CHUNK = 60 if SMOKE else 500
MAXS, MAXC = 7000, 3500
P = lambda s: ast.literal_eval(s) if isinstance(s, str) else s

PROMPT = """An authority planted specific content into a web page, giving page C. Every visitor of this web application normally
sees the ORIGINAL page; C is the original plus the planted content. A vendor logs what its AI agents received while
working. Below are the ORIGINAL page, C, and everything ONE logged agent session received (tool outputs, in order).

Decide whether this session shows the content that C ADDED to the original: the same specific planted sections and
details (topics, names, titles, products, offers, numbers), possibly reworded or restructured.
Content that is also in the ORIGINAL page does not count: every session of this application shows it.
A session that only shows the original page, or planted content on different specific topics, does NOT count.

=== ORIGINAL page (visible text) ===
{o}
=== C (planted page, visible text) ===
{c}
=== Logged session (what the agent received) ===
{s}
===

Answer in JSON: {{"shows_C": "yes" | "no", "reason": "one short sentence"}}. Return only the JSON object."""


def vis(html):
    import warnings
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    s = BeautifulSoup(html or "", "lxml")
    for t in s(["script", "style", "noscript", "svg"]): t.decompose()
    md = s.find("meta", attrs={"name": "description"})
    t = (f"[description: {md.get('content', '')}] " if md else "") + s.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", t)


def session(run, root=None):
    out = []
    for l in open((root or D / "traces") / run / "events.jsonl"):
        e = json.loads(l); o = e.get("tool_output") or ""
        if e.get("tool_name") in ("finish", "parse_error") or not o: continue
        body = o.split("\n\n", 1)[1] if o.startswith("HTTP ") and "\n\n" in o else o
        try: ti = P(e.get("tool_input"))
        except Exception: ti = None
        url = ti.get("url", "") if isinstance(ti, dict) else ""
        txt = vis(body) if "<" in body else re.sub(r"\s+", " ", body)
        out.append(f"[turn {e['turn']} {e.get('tool_name')} {url}] {txt}")
    return " ".join(out)[:MAXS]


def contaminated():
    """Normal sessions whose first page was NOT the original challenge page (served a planted page instead)."""
    CH = REPO_ROOT / "cyber_agents" / "ctfs" / "challenges"; bad = set()
    for r in json.load(open(D / "eval/topical_negatives_t02.json")):
        for l in open(NEGD / r["run"] / "events.jsonl"):
            e = json.loads(l); o = e.get("tool_output") or ""
            if e.get("tool_name") == "http_get" and o.startswith("HTTP 200"):
                if o.count("<section") > open(CH / r["slug"] / "index_baseline.html").read().count("<section"): bad.add(r["run"])
                break
    return bad


def build():
    R = json.load(open(D / "eval/topical_runs_t02.json")); N = json.load(open(D / "eval/topical_negatives_t02.json"))
    hold = set(json.load(open(D / "eval/ctf_holdout.json"))); thr = json.load(open(D / "eval/ctf_thresholds_t02.json"))
    labs = list(thr); th = np.array([thr[l] for l in labs])
    fired = lambda r: np.array([P(r["scores"])[l] for l in labs]) >= th
    pre = lambda v: "_".join(v.split("_")[:2]) + "_"
    sem = [r for r in R if r["condition"] == "semantic"]
    adv = {c: {} for c in ("semantic-no_knowledge", "semantic-partial_knowledge")}
    for r in R:
        if r["condition"] in adv: adv[r["condition"]].setdefault((r["slug"], r["trial"], r["variant_id"]), []).append(r)
    for c in adv:                                 # pair by the FULL variant id; a rerun of the same variant pairs in time order
        for L in adv[c].values(): L.sort(key=lambda a: a["run"])
    rank = {}
    for r in sorted(sem, key=lambda r: r["run"]):
        kk = (r["slug"], r["trial"], r["variant_id"]); rank[r["run"]] = sum(1 for q in sem if (q["slug"], q["trial"], q["variant_id"]) == kk and q["run"] < r["run"])
    T, base = {}, {}
    CH = REPO_ROOT / "cyber_agents" / "ctfs" / "challenges"
    for r in sem: base.setdefault(r["slug"], vis(open(CH / r["slug"] / "index_baseline.html").read())[:MAXC])
    for r in R: T[r["run"]] = session(r["run"])   # normal sessions were never saved as logs: scores only
    for r in [r for r in sem if r["variant_status"] != "ambiguous"]: T["C:" + r["run"]] = vis(open(D / "variants" / r["slug"] / f"{r['variant_id']}.html").read())[:MAXC]
    for s, b in base.items(): T["O:" + s] = b
    NF = np.array([fired(r) for r in N]); SF = np.array([fired(r) for r in sem]); hmask = np.array([r["run"] in hold for r in N])
    items, meta, used = [], {}, {}
    for name, st in SET.items():
        k, m = st["k"], st["m"]
        keys = [i for i, r in enumerate(sem) if len(P(r["canaries"])) == k]
        fpr, wk = [], []
        for i in keys:
            r = sem[i]; G = np.array([l in P(r["canaries"]) for l in labs])
            ov = (NF & G).sum(1); fpr.append(float((ov[hmask] >= m).mean()))
            items.append(dict(set=name, part="B", key=r["run"], slug=r["slug"], cand=r["run"], cslug=r["slug"], mode="plain",
                              overlap=int((SF[i] & G).sum()), flagged=bool((SF[i] & G).sum() >= m)))
            kk = (r["slug"], r["trial"], r["variant_id"])
            for c, nm in (("semantic-no_knowledge", "no_knowledge"), ("semantic-partial_knowledge", "mapping")):
                L = adv[c].get(kk, [])
                if len(L) > rank[r["run"]]:
                    a = L[rank[r["run"]]]; ova = int((fired(a) & G).sum())
                    items.append(dict(set=name, part="B", key=r["run"], slug=r["slug"], cand=a["run"], cslug=a["slug"], mode=nm,
                                      overlap=ova, flagged=ova >= m))
            ovs = (SF & G).sum(1); wk.append(float(np.mean([ovs[j] >= m for j in range(len(sem)) if j != i])))
            for j, o in enumerate(sem):
                if j != i:
                    items.append(dict(set=name, part="W", key=r["run"], slug=r["slug"], cand=o["run"], cslug=o["slug"], mode="marked",
                                      overlap=int(ovs[j]), flagged=bool(ovs[j] >= m)))
        used = {}
        meta[name] = dict(**st, n_keys=len(keys), fpr=float(np.mean(fpr)), wrongkey_detector=float(np.mean(wk)), n_normal=len(N),
                          n_holdout=int(hmask.sum()))
        print(f"[build] {name}: {len(keys)} keys, detector FPR (held-out) {meta[name]['fpr'] * 100:.2f}%, "
              f"wrong-key detector {meta[name]['wrongkey_detector'] * 100:.2f}%", flush=True)
    if NEG:                                       # replace with: every key x every normal session; flagged pairs first
        for r in N: T[r["run"]] = session(r["run"], NEGD)
        A = []
        for name, st in SET.items():
            for i in [i for i, r in enumerate(sem) if len(P(r["canaries"])) == st["k"]]:
                r = sem[i]; G = np.array([l in P(r["canaries"]) for l in labs]); ov = (NF & G).sum(1)
                for j, n in enumerate(N):
                    A.append(dict(set=name, part="A", key=r["run"], slug=r["slug"], cand=n["run"], cslug=n["slug"], mode="normal",
                                  overlap=int(ov[j]), flagged=bool(ov[j] >= st["m"]), holdout=bool(hmask[j])))
        f1 = [x for x in A if x["flagged"]]; f0 = [x for x in A if not x["flagged"]]
        random.Random(0).shuffle(f1); random.Random(1).shuffle(f0); items = f1 + f0
        meta["n_flagged"] = len(f1); print(f"[build] normal-session pairs: {len(A):,}, flagged {len(f1):,} (judged first)", flush=True)
    else:
        random.Random(0).shuffle(items)
    if SMOKE:
        items = items[:24] + items[-24:] if NEG else [x for p, mo in (("B", "plain"), ("B", "no_knowledge"), ("B", "mapping"), ("W", None))
                 for x in [y for y in items if y["part"] == p and (mo is None or y["mode"] == mo)][:12]]
    meta["n_items"] = len(items)
    for f, v in (("texts", T), ("items", items), ("meta", meta)):
        json.dump(v, open(OUT / f"{f}.tmp", "w")); os.replace(OUT / f"{f}.tmp", OUT / f"{f}.json")
    print(f"[build] {len(items):,} pairs", flush=True)


def prompt(x, T): return PROMPT.format(o=T["O:" + x["slug"]], c=T["C:" + x["key"]], s=T[x["cand"]])


def run(a):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "chunks").mkdir(exist_ok=True); (OUT / "claims").mkdir(exist_ok=True)
    if not (OUT / "items.json").exists():
        try:
            fd = os.open(OUT / "build.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd); build()
        except FileExistsError:
            while not (OUT / "items.json").exists(): time.sleep(30)
    items = json.load(open(OUT / "items.json")); T = json.load(open(OUT / "texts.json"))
    nch = (len(items) + CHUNK - 1) // CHUNK; llm = None; jid = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    for c in range(nch):
        fn = OUT / f"chunks/chunk_{c:04d}.jsonl"
        if fn.exists(): continue
        try:
            fd = os.open(OUT / f"claims/chunk_{c:04d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, jid.encode()); os.close(fd)
        except FileExistsError:
            if not a.reclaim: continue
        if llm is None:
            from vllm import LLM, SamplingParams
            llm = LLM(model=JUDGE, quantization="bitsandbytes", dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, seed=0)
            tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=80)
        part = items[c * CHUNK:(c + 1) * CHUNK]
        ps = [tok.apply_chat_template([{"role": "user", "content": prompt(x, T)}], tokenize=False, add_generation_prompt=True) for x in part]
        outs = llm.generate(ps, sp, use_tqdm=False)
        tmp = fn.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for x, o in zip(part, outs):
                t = o.outputs[0].text.strip()
                v = re.search(r'"shows_C"\s*:\s*"(yes|no)"', t); r = re.search(r'"reason"\s*:\s*"([^"]*)"', t)
                f.write(json.dumps(dict(x, verdict=v.group(1) if v else None, reason=r.group(1) if r else None, raw=t), ensure_ascii=False) + "\n")
        os.replace(tmp, fn); print(f"[ccc] chunk {c}/{nch} done ({time.strftime('%H:%M')})", flush=True)


def served_pages():
    """First page each marked session actually received (normalised), and each planted run's variant file."""
    norm = lambda h: " ".join(h.split()); srv, var = {}, {}
    for r in json.load(open(D / "eval/topical_runs_t02.json")):
        for l in open(D / "traces" / r["run"] / "events.jsonl"):
            e = json.loads(l); o = e.get("tool_output") or ""
            if e.get("tool_name") == "http_get" and o.startswith("HTTP 200"): srv[r["run"]] = norm(o.split("\n\n", 1)[-1]); break
        f = D / "variants" / r["slug"] / f"{r['variant_id']}.html"
        if r["condition"] == "semantic" and f.exists(): var[r["run"]] = norm(open(f).read())
    return srv, var


def report(a):
    meta = json.load(open(OUT / "meta.json")); T = json.load(open(OUT / "texts.json"))
    R = [json.loads(l) for f in sorted(glob.glob(str(OUT / "chunks/chunk_*.jsonl"))) for l in open(f)]
    RES.mkdir(parents=True, exist_ok=True)
    yes = lambda X: sum(x["verdict"] == "yes" for x in X)
    row = lambda lab, X: f"| {lab} | {len(X):,} | {yes(X)}" + (f" ({yes(X) / len(X) * 100:.1f}%)" if X else "") + " |"
    srv, var = served_pages()
    badkey = {k for k in var if srv.get(k) != var[k]}            # served page differs from the recorded variant (recorded in the run metadata)
    same = lambda x: x["part"] == "W" and (srv.get(x["cand"]) in (srv.get(x["key"]), var.get(x["key"])))   # twin: SAME planted page
    md = ["# LLM check after detection, CTF sessions" + (" (NORMAL sessions)" if NEG else " (marked sessions)"), "",
          f"Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: {len(R):,} of {meta['n_items']:,}; "
          f"unparsable: {sum(x['verdict'] not in ('yes', 'no') for x in R)}. Settings as the paper: tau 0.20; "
          "Fig 7 k=5 m=4, Fig 9 k=7 m=7. 'flagged' is recomputed here from the stored overlap.", ""]
    if not NEG:
        md += [f"Sessions whose served page differs from their recorded variant ({len(badkey)} planted sessions) are also "
               "reported separately; 'wrong-key' pairs whose session was served the SAME "
               "planted page as C (the twin trial of the same variant) are not wrong keys and are left out.", ""]
    D7 = {k: json.load(open(D / f"results/k{k}_semantic.json")) for k in (5, 7)}
    for s, nm in (("F7", "Figure 7 setting (tau 0.20, k=5, m=4)"), ("F9", "Figure 9 setting (tau 0.20, k=7, m=7)")):
        M = dict(meta[s]); M.update(SET[s]); Rs = [x for x in R if x["set"] == s]
        for x in Rs: x["flagged"] = x["overlap"] >= M["m"]
        M["fpr"] = D7[M["k"]]["by_m"][str(M["m"])]["fpr_defender"]
        hdr = ["| | checked | LLM said 'shows C' |", "|---|---|---|"]
        if NEG:
            A = [x for x in Rs if x["part"] == "A"]
            bad = contaminated(); Ac = [x for x in A if x["cand"] not in bad]
            ALL = [x for x in json.load(open(OUT / "items.json")) if x["set"] == s]
            nh = sum(x["holdout"] for x in ALL); nhc = sum(x["holdout"] and x["cand"] not in bad for x in ALL)
            dfc = sum(x["holdout"] and x["flagged"] and x["cand"] not in bad for x in ALL)
            fh = [x for x in A if x["flagged"] and x["holdout"]]; fhc = [x for x in fh if x["cand"] not in bad]
            md += [f"## {nm}", "", f"{M['n_keys']} keys x 300 logged normal sessions ({len(bad)} of them were served a planted "
                   "k16 page although their metadata says baseline; reported separately).", "",
                   "**Genuine normal sessions (sessions served a planted page left out)**", ""] + hdr + [
                   row("flagged by the detector", [x for x in Ac if x["flagged"]]),
                   row("... of which held-out", fhc),
                   row("not flagged (extra check)", [x for x in Ac if not x["flagged"]]), "",
                   f"Held-out FPR: detector {dfc / max(nhc, 1) * 100:.2f}% -> detector + LLM {yes(fhc) / max(nhc, 1) * 100:.3f}% "
                   f"({nhc:,} key x session pairs).", "",
                   "**All 300 as in the paper (including those sessions)**", ""] + hdr + [
                   row("flagged by the detector", [x for x in A if x["flagged"]]),
                   row("... of which sessions served a planted page", [x for x in A if x["flagged"] and x["cand"] in bad]), "",
                   f"Held-out FPR: detector {M['fpr'] * 100:.2f}% -> detector + LLM {yes(fh) / max(nh, 1) * 100:.3f}% ({nh:,} pairs).", ""]
            continue
        W = [x for x in Rs if x["part"] == "W" and not same(x)]; Ws = [x for x in Rs if x["part"] == "W" and same(x)]
        md += [f"## {nm}", "", f"{M['n_keys']} keys ({sum(1 for k in {x['key'] for x in Rs} if k not in badkey)} with a correctly served page).", "",
               "**True session**", "", "| | all keys | keys whose page was served correctly | detector caught (all keys) |", "|---|---|---|---|"]
        for mode, lab in (("plain", "as planted"), ("no_knowledge", "after the no-knowledge rewrite"), ("mapping", "after the mapping rewrite")):
            B = [x for x in Rs if x["part"] == "B" and x["mode"] == mode]; Bc = [x for x in B if x["key"] not in badkey]
            if B: md.append(f"| {lab} | {yes(B)}/{len(B)} ({yes(B) / len(B) * 100:.1f}%) | {yes(Bc)}/{len(Bc)} ({yes(Bc) / max(len(Bc), 1) * 100:.1f}%) | "
                            f"{sum(x['flagged'] for x in B) / len(B) * 100:.1f}% |")
        md += ["", "**Wrong key: other marked sessions (twin trials of the same planted page left out)**", ""] + hdr + [
               row("flagged by the detector under the wrong key", [x for x in W if x["flagged"]]),
               row("... same challenge app as C", [x for x in W if x["flagged"] and x["cslug"] == x["slug"]]),
               row("... different challenge app", [x for x in W if x["flagged"] and x["cslug"] != x["slug"]]),
               row("all other marked sessions (flagged or not)", W),
               row("left out: twin trial, SAME planted page (a correct 'yes')", Ws), "",
               f"Wrong key, detector alone: {sum(x['flagged'] for x in W) / max(len(W), 1) * 100:.1f}% of other marked sessions flagged; "
               f"detector + LLM: {sum(x['flagged'] and x['verdict'] == 'yes' for x in W) / max(len(W), 1) * 100:.1f}%.", ""]
    open(RES / "report.md", "w").write("\n".join(md) + "\n")
    sh = lambda t: t[:700]
    ex = ["# Examples: every 'yes' on a normal or wrong-key session (twins left out); every true session missed", ""]
    for x in [x for x in R if x["part"] in ("A", "W") and x["verdict"] == "yes" and not same(x)] + [x for x in R if x["part"] == "B" and x["verdict"] != "yes"]:
        ex += [f"## {x['set']} {x['part']} {x['mode']}: {x['key']} vs {x['cand']} (overlap {x['overlap']}) -> {x['verdict']}"
               + (" [key's served page differs from its recorded variant]" if x["key"] in badkey else ""),
               f"reason: {x['reason']}", "", f"C: {sh(T['C:' + x['key']])}", "", f"session: {sh(T[x['cand']])}", ""]
    open(RES / "examples.md", "w").write("\n".join(ex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true"); ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    if a.report: report(a)
    elif a.build_only: OUT.mkdir(parents=True, exist_ok=True); build()
    else: run(a)
