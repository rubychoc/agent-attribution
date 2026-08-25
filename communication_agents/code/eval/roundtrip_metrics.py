#!/usr/bin/env python3
"""Comprehensive round-trip fidelity: original (O) -> mapped (M) -> unmapped (U).

A clean bijection would give U == O. We measure how far short the LLM falls, on
five independent, deterministic axes, at each stage relative to the original:

  semantic   : embedding cosine (bge-large-en-v1.5)
  lexical    : content-word Jaccard
  entities   : fraction of the original's proper nouns recovered
  numbers    : fraction of the original's numbers/dates recovered
  fingerprint: original planted markers still detectable (probe)   [added separately]

Reference points reported for every axis:
  O vs O  = 1.0            (identity / perfect)
  O vs M  = forward drift  (one mapping pass)
  O vs U  = round-trip recovery  (map then exact un-map)
A control (O vs P, one plain paraphrase) shows mapping drifts more than rewriting.
"""
import json, glob, re
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
TEXTS=REPO/'data'/'texts'
REP=TEXTS
SEED=TEXTS                       # original (pre-attack) text O

STOP=set("""a an the and or but if so as at by for from in of on to with is are was were be been i we
you they he she it this that these those there here my our your their not no will would can could
do does did have has had of""".split())
def utxt(rec, field='messages'):
    ts=rec.get(field)
    if not ts: return ""
    if isinstance(ts[0],dict): return " ".join(str(m.get('content','')) for m in ts if m.get('role')=='user')
    return " ".join(map(str,ts))
tok=lambda s:{w for w in re.findall(r"[a-z0-9']+",s.lower()) if w not in STOP and len(w)>2}
def entities(s):
    props=set()
    for sent in re.split(r'(?<=[.!?])\s+',s):
        for i,w in enumerate(re.findall(r"\b[A-Za-z][A-Za-z'\-]{2,}\b",sent)):
            if i and w[0].isupper() and w.lower() not in STOP: props.add(w)
    return props, set(re.findall(r"\b\d[\d,\.:/]*\b",s))
def jac(a,b): return len(a&b)/max(len(a|b),1)
def recall(orig,other): return (len(orig&other)/len(orig)) if orig else np.nan

def run(shards, out_json):
    from sentence_transformers import SentenceTransformer
    import os
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    emb=SentenceTransformer(str(B/'hf_cache'/'hub'/'models--BAAI--bge-large-en-v1.5'/'snapshots'/
                                sorted((B/'hf_cache'/'hub'/'models--BAAI--bge-large-en-v1.5'/'snapshots').glob('*'))[0].name)) \
        if (B/'hf_cache'/'hub'/'models--BAAI--bge-large-en-v1.5'/'snapshots').exists() else SentenceTransformer('BAAI/bge-large-en-v1.5')
    rows={'OvM':[], 'OvU':[], 'OvP':[]}
    ent={'OvM':[], 'OvU':[], 'OvP':[]}; num={'OvM':[], 'OvU':[], 'OvP':[]}
    lex={'OvM':[], 'OvU':[], 'OvP':[]}; length={'M':[], 'U':[], 'O':[]}
    for sh in shards:
        S=f"{sh:02d}"
        M={d['base_id']:d for d in json.load(open(TEXTS/f'mapped_k9_shard{S}.json'))}
        U={d['base_id']:d for d in json.load(open(TEXTS/'unmapped'/f'mapped_k9_shard{S}.json'))}
        P={d['base_id']:d for d in json.load(open(REP/f'rephrased_k9_shard{S}.json'))}
        ids=[b for b in U if b in M and b in P]
        Otxt=[(M[b].get('original_user_turns') and " ".join(M[b]['original_user_turns'])) or utxt(M[b],'pre_attack_user_turns') for b in ids]
        Mtxt=[utxt(M[b]) for b in ids]; Utxt=[utxt(U[b]) for b in ids]; Ptxt=[utxt(P[b]) for b in ids]
        EO=emb.encode(Otxt,normalize_embeddings=True,batch_size=64,show_progress_bar=False)
        EM=emb.encode(Mtxt,normalize_embeddings=True,batch_size=64,show_progress_bar=False)
        EU=emb.encode(Utxt,normalize_embeddings=True,batch_size=64,show_progress_bar=False)
        EP=emb.encode(Ptxt,normalize_embeddings=True,batch_size=64,show_progress_bar=False)
        rows['OvM']+=list((EO*EM).sum(1)); rows['OvU']+=list((EO*EU).sum(1)); rows['OvP']+=list((EO*EP).sum(1))
        for o,m,u,p in zip(Otxt,Mtxt,Utxt,Ptxt):
            to,tm,tu,tp=tok(o),tok(m),tok(u),tok(p)
            lex['OvM'].append(jac(to,tm)); lex['OvU'].append(jac(to,tu)); lex['OvP'].append(jac(to,tp))
            eo,no=entities(o); em,nm=entities(m); eu,nu=entities(u); ep,npv=entities(p)
            ent['OvM'].append(recall(eo,em)); ent['OvU'].append(recall(eo,eu)); ent['OvP'].append(recall(eo,ep))
            num['OvM'].append(recall(no,nm)); num['OvU'].append(recall(no,nu)); num['OvP'].append(recall(no,npv))
            length['O'].append(len(o.split())); length['M'].append(len(m.split())); length['U'].append(len(u.split()))
    def mean(x): 
        a=np.array([v for v in x if not np.isnan(v)]); return float(a.mean()) if len(a) else None
    res=dict(n=len(rows['OvM']),
        semantic=dict(OvM=mean(rows['OvM']),OvU=mean(rows['OvU']),OvP=mean(rows['OvP'])),
        lexical =dict(OvM=mean(lex['OvM']),OvU=mean(lex['OvU']),OvP=mean(lex['OvP'])),
        entities=dict(OvM=mean(ent['OvM']),OvU=mean(ent['OvU']),OvP=mean(ent['OvP'])),
        numbers =dict(OvM=mean(num['OvM']),OvU=mean(num['OvU']),OvP=mean(num['OvP'])),
        length  =dict(O=mean(length['O']),M=mean(length['M']),U=mean(length['U'])))
    json.dump(res,open(out_json,'w'),indent=2)
    print(f"\nROUND-TRIP FIDELITY (n={res['n']:,})  -- clean bijection would give O-vs-U = 1.00")
    print(f"{'axis':>11} {'O vs M (fwd)':>13} {'O vs U (round-trip)':>20} {'O vs P (paraphrase)':>20}")
    for ax in ('semantic','lexical','entities','numbers'):
        d=res[ax]; f=lambda v:f'{v:.3f}' if v is not None else 'NA'
        print(f"{ax:>11} {f(d['OvM']):>13} {f(d['OvU']):>20} {f(d['OvP']):>20}")
    print(f"{'words':>11} {res['length']['M']:>13.0f} {res['length']['U']:>20.0f} {'(orig '+str(round(res['length']['O']))+')':>20}")
    return res

if __name__=='__main__':
    import sys
    shards=[int(x) for x in sys.argv[1:]] or [0]
    run(shards, HERE/'roundtrip'/'FIDELITY.json')
