# LLM check after detection

Code and results for the LLM check after detection (see the paper's appendix), in the communication, web and CTF
settings. For each session the detector flags, an LLM judge (Qwen2.5-72B-Instruct, 4-bit, temperature 0) reads the
session next to the content C the authority planted and decides whether the session shows C.

## Layout

```
communication/  code/  jobs/  results/  codebook.json (the 30 semantics)  keys/keys_k9.json
web/            code/  jobs/  results/
ctf/            code/  jobs/  results/
```

Each domain's `results/report.md` holds the numbers, and `results/examples.md` holds judged examples
(communication and web only).

## Running

Run each job script from its domain folder (`cd llm_check/<domain>`). It needs one 80-96 GB GPU and the packages in
`requirements.txt` (vLLM, bitsandbytes). Set `JUDGE_MODEL` to a local copy of the judge if it is not in the Hugging Face cache.

- **Communication.** `jobs/setup_task.sh` (array 0-3) builds the marked, reworded and scored conversations, using
  the base corpus of `communication_agents` and the detector of `communication_agents/messages`. Then run
  `jobs/llm_check.sh` and `jobs/llm_check_wrongkey.sh`.
- **Web.** `jobs/llm_check_web.sh`. Inputs from `web_agents`: per-page detector scores (`WEB_SCORES_DIR`),
  rewritten pages (`WEB_REPHRASED_DIR`) and the HTML corpus (`WEB_CORPUS_DIR`).
- **CTF.** `jobs/llm_check_ctf.sh`. Inputs from `cyber_agents`: marked runs (`CTF_RUN_DIR`), the 300 normal
  sessions (`CTF_NEG_DIR`) and `ctfs/challenges`.

Each script builds its list of pairs, then judges them in chunks. Several copies can run at once, and a rerun only
does what is missing. `--report` writes the report. The shipped verdicts (`workdir/`, run `gunzip -r workdir`
first) regenerate the communication and web reports without a GPU. CTF verdicts are shipped without the judge's
free-text reasons, because the CTF session logs are withheld (see Open Science).
