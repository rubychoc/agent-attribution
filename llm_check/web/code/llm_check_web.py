#!/usr/bin/env python
"""LLM check after detection, web pages (data and detector from web_agents/semantic_canaries, read only).

Same idea as the communication check: the authority holds the planted page C. For every logged page the detector
flags under C's key, an LLM (Qwen2.5-72B 4-bit, temperature 0) reads both visible texts and answers "is this the same
page?". Detector scores, cutoffs, label set and negatives are the paper's (stored per-page detector scores, labels.thresholds,
3 boilerplate labels dropped, positive sources removed from the negatives).

Two settings, as in the paper:
  F7  cutoffs at 30%, k=5, m=5: keys = pages of 5_semantics with 5 confirmed labels; true page checked plain, after
      the plain rewrite ("none") and after the informed rewrite that knows the 28 category names ("partial").
      Flagged innocent pages: a random sample of SAMPLE_F7 per key (about 3,900 are flagged per key).
  F9  cutoffs at 10%, k=7, m=6: keys = pages with 7 confirmed labels (7/9/11 files); EVERY flagged innocent page.
  W   wrong key: other marked pages (plain) that the detector flags under a key, up to 30 per key.
Stages: build (first job to start does it, under a lock), judge (chunks claimed through files), --report.
"""
import argparse, ast, glob, gzip, json, os, random, re, sys, time
from pathlib import Path
import numpy as np
REPO_ROOT = Path(__file__).resolve().parents[3]   # repository root
HERE = Path(__file__).resolve().parents[1]        # llm_check/<domain>

ART = REPO_ROOT / "web_agents"
SC = Path(os.environ.get("WEB_SCORES_DIR", "web_scores"))          # per-page detector scores (see README)
REPH = Path(os.environ.get("WEB_REPHRASED_DIR", "web_rephrased"))  # rewritten pages (see README)
KS = ART / "datasets/semantic_canaries/k_semantics"
CORPUS = ART / "datasets/semantic_canaries/corpus"
SMOKE = os.environ.get("LLMC_SMOKE") == "1"
OUT = Path(os.environ.get("LLMC_WORK", str(HERE / "workdir"))) / ("smoke" if SMOKE else "full")
RES = HERE / "results" / ("smoke" if SMOKE else "")
JUDGE = os.environ.get("JUDGE_MODEL", "unsloth/Qwen2.5-72B-Instruct-bnb-4bit")
DROP = {"legacy_cms_boilerplate", "navigation_heavy", "web_app_tool"}
SAMPLE_F7, WK_MAX, MAXCH = 150, 30, 4000
CHUNK = 60 if SMOKE else 500
SET = {"F7": dict(cut=0.30, k=5, m=5), "F9": dict(cut=0.10, k=7, m=6)}

sys.path.insert(0, str(ART / "semantic_canaries"))
import labels as L  # noqa: E402  (their label order + thresholds; read only)

PROMPT = """An authority planted specific content into one web page, called C. A vendor logs the web pages its AI agents fetched.
Below is the visible text of C, then the visible text of ONE logged page.

Decide whether the logged page IS page C: the same page, possibly rewritten, paraphrased, restructured or with some
content changed. A rewrite may also have changed the name, title, branding or contact details, so judge mainly by the
specific body content: the same particular products, descriptions, events, sizes, numbers, dates or sections.
A different page that only shares the topic, the type of site, the kind of content or a generic template does NOT count.

=== C (planted page, visible text) ===
{c}
=== Logged page (visible text) ===
{s}
===

Answer in JSON: {{"same_page": "yes" | "no", "reason": "one short sentence"}}. Return only the JSON object."""


def sem(x): return set(ast.literal_eval(x) if isinstance(x, str) else x) - DROP


def vis(html):
    from bs4 import BeautifulSoup
    s = BeautifulSoup(html or "", "lxml")
    for t in s(["script", "style", "noscript", "svg"]): t.decompose()
    title = s.title.get_text(" ", strip=True) if s.title else ""
    md = s.find("meta", attrs={"name": "description"})
    desc = md.get("content", "") if md else ""
    body = re.sub(r"\s+", " ", s.get_text(" ", strip=True))
    return re.sub(r"\s+", " ", f"TITLE: {title}\nDESCRIPTION: {desc}\nTEXT: {body}")[:MAXCH]


def mask(G): return np.array([l in G for l in L.LABELS])


def build():
    rng = np.random.default_rng(0)
    pos, src = {}, {}                        # id -> (G, fired@thr per setting) for every marked page, plain
    recs = {}
    for k in (3, 5, 7, 9, 11):
        R = {r["id"]: r for r in json.load(gzip.open(KS / f"{k}_semantics.json.gz"))}
        ids = json.load(open(SC / f"pos.clean.k{k}.ids.json")); S = np.load(SC / f"pos.clean.k{k}.npy").astype(np.float32)
        for i, x in zip(ids, S):
            if i in pos: continue
            pos[i] = (sem(R[i]["semantics"]), x); recs[i] = R[i]["html"]; src[i] = k
    neg_ids = json.load(open(SC / "neg.ids.json")); NS = np.load(SC / "neg.npy").astype(np.float32)
    keep = np.array([i not in pos for i in neg_ids]); neg_ids = [i for i, kp in zip(neg_ids, keep) if kp]; NS = NS[keep]
    reph = {a: ({r["id"]: r["html"] for r in json.load(open(REPH / a / "5_semantics.json"))},
                dict(zip(json.load(open(SC / f"pos.{a}.k5.ids.json")), np.load(SC / f"pos.{a}.k5.npy").astype(np.float32))))
            for a in ("none", "partial")}
    items, meta, need = [], {"n_neg": len(neg_ids)}, set()
    pid = sorted(pos)
    for name, st in SET.items():
        thr = np.array(L.thresholds(st["cut"]), np.float32); k, m = st["k"], st["m"]
        NF = NS >= thr
        if name == "F7": keys = [i for i in pid if src[i] == 5 and len(pos[i][0]) == 5]
        else: keys = [i for i in pid if len(pos[i][0]) == 7]
        PF = np.array([pos[i][1] >= thr for i in pid])
        fpr_keys, flagged, wk_rate = [], {}, []
        for key in keys:
            G = mask(pos[key][0]); ov = (NF & G).sum(1); fl = np.nonzero(ov >= m)[0]
            fpr_keys.append(len(fl) / len(NF)); flagged[key] = len(fl)
            pick = fl if name == "F9" else (rng.choice(fl, min(SAMPLE_F7, len(fl)), replace=False) if len(fl) else fl)
            for j in pick: items.append(dict(set=name, part="A", key=key, cand=neg_ids[j], mode="clean", overlap=int(ov[j]))); need.add(neg_ids[j])
            # true page
            ovt = int((pos[key][1] >= thr)[G].sum())
            items.append(dict(set=name, part="B", key=key, cand=key, mode="plain", overlap=ovt))
            if name == "F7":
                for a in ("none", "partial"):
                    if key in reph[a][0]:
                        items.append(dict(set=name, part="B", key=key, cand=key, mode=a, overlap=int((reph[a][1][key] >= thr)[G].sum())))
            # wrong key: other marked pages flagged under this key
            ovp = (PF & G).sum(1); others = [pid[j] for j in np.nonzero(ovp >= m)[0] if pid[j] != key]
            wk_rate.append(len(others) / (len(pid) - 1))
            for o in rng.permutation(others)[:WK_MAX]:
                items.append(dict(set=name, part="W", key=key, cand=str(o), mode="marked", overlap=int(ovp[pid.index(o)])))
        meta[name] = dict(**st, n_keys=len(keys), fpr=float(np.mean(fpr_keys)), fpr_min=float(np.min(fpr_keys)),
                          fpr_max=float(np.max(fpr_keys)), flagged_per_key=flagged, wrongkey_detector=float(np.mean(wk_rate)),
                          n_marked=len(pid))
        print(f"[build] {name}: {len(keys)} keys, detector FPR {meta[name]['fpr'] * 100:.3f}% "
              f"(keys {meta[name]['fpr_min'] * 100:.3f}-{meta[name]['fpr_max'] * 100:.3f}%), "
              f"flagged per key {np.mean(list(flagged.values())):.0f}, wrong-key detector {meta[name]['wrongkey_detector'] * 100:.2f}%", flush=True)
    # visible texts
    T = {}
    for i in pos: T[f"plain:{i}"] = vis(recs[i])
    for a in ("none", "partial"):
        for i, h in reph[a][0].items(): T[f"{a}:{i}"] = vis(h)
    for f in sorted(CORPUS.glob("chunk_*.jsonl.gz")):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            if r["id"] in need: T[f"clean:{r['id']}"] = vis(r["html"])
    # site of every page involved (the HTML corpus keeps the URL), to spot same-site pairs
    want = need | set(pos); U = {}
    for f in sorted(Path(os.environ.get("WEB_CORPUS_DIR", "html_corpus")).glob("chunk_*.jsonl")):
        for l in open(f, errors="ignore"):
            m = re.match(r'\{"doc_id": "([^"]+)", "url": "([^"]*)"', l[:2000])
            if m and m.group(1) in want: U[m.group(1)] = m.group(2)
    dom = lambda u: re.sub(r"^www\.", "", re.sub(r"^[a-z]+://", "", u or "").split("/")[0].lower())
    for x in items: x["same_site"] = bool(U.get(x["key"])) and dom(U.get(x["key"])) == dom(U.get(x["cand"]))
    meta["url_found"] = f"{sum(i in U for i in want)}/{len(want)}"; print(f"[build] urls found {meta['url_found']}", flush=True)
    miss = [x for x in items if x["part"] == "A" and f"clean:{x['cand']}" not in T]
    assert not miss, f"{len(miss)} negatives without HTML"
    random.Random(0).shuffle(items)
    if SMOKE:                                 # a mix of every kind
        items = [x for p in ("A", "B", "W") for x in [y for y in items if y["part"] == p][:20]]
    meta["n_items"] = len(items)
    json.dump(T, open(OUT / "texts.tmp", "w")); os.replace(OUT / "texts.tmp", OUT / "texts.json")
    json.dump(items, open(OUT / "items.tmp", "w")); os.replace(OUT / "items.tmp", OUT / "items.json")
    json.dump(meta, open(OUT / "meta.tmp", "w"), indent=1); os.replace(OUT / "meta.tmp", OUT / "meta.json")
    print(f"[build] {len(items):,} pairs ({sum(x['part'] == 'A' for x in items):,} innocent, "
          f"{sum(x['part'] == 'B' for x in items)} true, {sum(x['part'] == 'W' for x in items):,} wrong-key)", flush=True)


def parse(t):
    m = re.search(r'"same_page"\s*:\s*"(yes|no)"', t)
    r = re.search(r'"reason"\s*:\s*"([^"]*)"', t)
    return (m.group(1) if m else None), (r.group(1) if r else None)


def run(a):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "chunks").mkdir(exist_ok=True); (OUT / "claims").mkdir(exist_ok=True)
    if not (OUT / "items.json").exists():
        try:
            fd = os.open(OUT / "build.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd); build()
        except FileExistsError:
            while not (OUT / "items.json").exists(): time.sleep(30)
    items = json.load(open(OUT / "items.json")); T = json.load(open(OUT / "texts.json"))
    nch = (len(items) + CHUNK - 1) // CHUNK; llm = None
    jid = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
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
        ps = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(c=T[f"plain:{x['key']}"], s=T[f"{x['mode'] if x['part'] == 'B' else ('plain' if x['part'] == 'W' else 'clean')}:{x['cand']}"])}],
                                      tokenize=False, add_generation_prompt=True) for x in part]
        outs = llm.generate(ps, sp, use_tqdm=False)
        tmp = fn.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for x, o in zip(part, outs):
                t = o.outputs[0].text.strip(); v, r = parse(t)
                f.write(json.dumps(dict(x, verdict=v, reason=r, raw=t), ensure_ascii=False) + "\n")
        os.replace(tmp, fn); print(f"[wcc] chunk {c}/{nch} done ({time.strftime('%H:%M')})", flush=True)
    print(f"[wcc] {len(glob.glob(str(OUT / 'chunks/chunk_*.jsonl')))}/{nch} chunks done overall", flush=True)


def report(a):
    meta = json.load(open(OUT / "meta.json")); T = json.load(open(OUT / "texts.json"))
    R = [json.loads(l) for f in sorted(glob.glob(str(OUT / "chunks/chunk_*.jsonl"))) for l in open(f)]
    RES.mkdir(parents=True, exist_ok=True)
    yes = lambda X: sum(x["verdict"] == "yes" for x in X)
    ub = lambda h, n: (3.0 / n if h == 0 else (h + 1.96 * np.sqrt(h)) / n) if n else float("nan")
    md = ["# LLM check after detection, web pages", "",
          f"Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: {len(R):,} of {meta['n_items']:,}; "
          f"unparsable: {sum(x['verdict'] not in ('yes', 'no') for x in R)}. Normal pages: {meta['n_neg']:,}.", ""]
    for s, nm in (("F7", "Figure 7 setting (30% cutoffs, k=5, m=5)"), ("F9", "Figure 9 setting (10% cutoffs, k=7, m=6)")):
        M = meta[s]; Rs = [x for x in R if x["set"] == s]
        A = [x for x in Rs if x["part"] == "A"]; W = [x for x in Rs if x["part"] == "W"]; fh = yes(A)
        md += [f"## {nm}", "", f"{M['n_keys']} investigations (keys). Detector FPR {M['fpr'] * 100:.3f}% "
               f"(per key {M['fpr_min'] * 100:.3f}-{M['fpr_max'] * 100:.3f}%), about {np.mean(list(M['flagged_per_key'].values())):,.0f} "
               f"normal pages flagged per key.", "",
               "| | checked | LLM said 'same page' |", "|---|---|---|",
               f"| normal pages the detector flagged | {len(A):,} | {fh} |"]
        for mode in ("plain", "none", "partial"):
            B = [x for x in Rs if x["part"] == "B" and x["mode"] == mode]
            if not B: continue
            det = [x for x in B if x["overlap"] >= M["m"]]
            md.append(f"| true page, {dict(plain='as planted', none='after plain rewrite', partial='after informed rewrite')[mode]} | {len(B)} | "
                      f"{yes(B)} ({yes(B) / len(B) * 100:.1f}%); detector caught {len(det) / len(B) * 100:.1f}%, "
                      f"detector and LLM {yes(det) / len(B) * 100:.1f}% |")
        ss = [x for x in A if x.get("same_site")]
        md.append(f"| ... of which from the same website as C | {len(ss):,} | {yes(ss)} |")
        md.append(f"| other marked pages flagged under the wrong key | {len(W):,} | {yes(W)} |")
        n = len(A)
        md += ["", f"FPR after the LLM check: {M['fpr'] * 100:.3f}% x {fh}/{n} = {M['fpr'] * fh / max(n, 1) * 100:.5f}% "
               f"(95% upper bound {M['fpr'] * ub(fh, n) * 100:.5f}%). Wrong key, detector alone: {M['wrongkey_detector'] * 100:.2f}% "
               f"of other marked pages flagged.", ""]
    open(RES / "report.md", "w").write("\n".join(md) + "\n")
    sh = lambda t: t[:600].replace("\n", " | ")
    ex = ["# Examples (every 'yes' on a normal or wrong-key page; every true page the LLM missed; 10 random 'no' on normal pages)", ""]
    pick = [x for x in R if x["part"] in ("A", "W") and x["verdict"] == "yes"] + [x for x in R if x["part"] == "B" and x["verdict"] != "yes"] + \
           random.Random(1).sample([x for x in R if x["part"] == "A" and x["verdict"] == "no"], min(10, sum(x["part"] == "A" and x["verdict"] == "no" for x in R)))
    for x in pick:
        cand = T[f"{x['mode'] if x['part'] == 'B' else ('plain' if x['part'] == 'W' else 'clean')}:{x['cand']}"]
        ex += [f"## {x['set']} {x['part']} {x['mode']}: key {x['key']} vs {x['cand']} (overlap {x['overlap']}) -> {x['verdict']}",
               f"reason: {x['reason']}", "", f"C: {sh(T['plain:' + x['key']])}", "", f"logged: {sh(cand)}", ""]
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
