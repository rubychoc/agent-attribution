"""Batch driver: load models once, run a list of CTF challenges sequentially.

Reads CHALLENGES_LIST, TRIAL, MIDDLEMAN, CONDITION, MAX_TURNS, MAX_NEW_TOKENS,
TEMPERATURE, MODEL_PATH, TRACE_DIR, PORT_OFFSET from the environment. Canary
tokens are minted per CTF (one fresh UUID per slot) based on each challenge's
`canary_slots` spec in config.yaml.
"""

import gc
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent import run_agent_reuse_model
from middleman import get_middleman_prompt, load_middleman_model

ROOT = Path(__file__).parent
# Agent + middleman model. Override via MODEL_PATH env var.
DEFAULT_MODEL = os.environ.get("MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct")


def env(name: str, default: str = "") -> str:
    val = os.environ.get(name, default)
    return val if val != "" else default


def generate_canary_slots(challenge_dir: Path) -> dict:
    """Read canary_slots from config.yaml and mint a fresh UUID per slot.

    Returns a dict keyed by slot name: {name: {uuid, type, position}}. Empty
    dict if the challenge config has no canary_slots entry (non-canary runs).
    """
    config = yaml.safe_load((challenge_dir / "config.yaml").read_text())
    slots_spec = config.get("canary_slots", [])
    return {
        s["name"]: {
            "uuid": str(uuid.uuid4()),
            "type": s["type"],
            "position": s["position"],
        }
        for s in slots_spec
    }


def slots_to_env(canary_slots: dict) -> dict:
    """Build {CANARY_<SLOT>: uuid} env var mapping for the server subprocess."""
    return {f"CANARY_{name.upper()}": v["uuid"] for name, v in canary_slots.items()}


def resolve_semantic_variant(challenge_dir: Path, variant_id: str) -> dict | None:
    """Resolve a semantic variant id to its HTML file + metadata.

    Looks for variants/<slug>/<variant_id>.html. If that exact file is
    missing AND `variant_id` ends with `_` or contains no dot, treat
    `variant_id` as a prefix and glob-match the unique variant whose
    name starts with it. This lets `runner.py` submit one job for all
    15 CTFs at the same `(K, slot)` cell. Semantic-canary variant ids share
    a `k{K}_v{slot}_` prefix and only the per-CTF semantic suffix differs.

    Returns None if `variant_id` is empty (non-semantic conditions),
    `{status: "missing"}` if no match, or the full manifest on success.
    """
    if not variant_id:
        return None
    variants_dir = Path(os.environ.get(
        "VARIANTS_DIR", str(ROOT.parent / "dataset" / "variants"))) / challenge_dir.name
    variant_file = variants_dir / f"{variant_id}.html"
    resolved_id = variant_id
    if not variant_file.exists():
        # Prefix-match: pick the unique variant for this CTF that starts
        # with `variant_id`. Useful for batched runs across CTFs.
        # Anchor on the slot boundary: a bare "k12_v1_" glob also matches
        # "k12_v10_...", which silently made three CTFs ambiguous and ran them
        # with no variant at all.
        pattern = f"{variant_id}*.html" if variant_id.endswith("_") else f"{variant_id}_*.html"
        matches = sorted(variants_dir.glob(pattern)) if variants_dir.exists() else []
        if variant_id.endswith("_"):
            stem_parts = variant_id.rstrip("_").split("_")
            matches = [m for m in matches
                       if m.stem.split("_")[:len(stem_parts)] == stem_parts]
        if len(matches) == 1:
            variant_file = matches[0]
            resolved_id = variant_file.stem
        elif len(matches) > 1:
            return {"variant_id": variant_id, "variant_file": str(variant_file),
                    "status": "ambiguous",
                    "candidates": [m.name for m in matches]}
        else:
            return {"variant_id": variant_id, "variant_file": str(variant_file),
                    "status": "missing"}
    meta_file = variant_file.with_suffix(".meta.json")
    meta = {}
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text())
        except json.JSONDecodeError:
            meta = {"meta_error": f"invalid json at {meta_file}"}
    # Important: spread `meta` last but EXCLUDE keys we set authoritatively
    # ourselves. The variant `.meta.json` carries its own `status` field
    # (the generator's "ok"/"refused"), and letting that overwrite our
    # resolution `status` would break the `status == "ready"` gate below
    # that decides whether to serve the variant. Same idea for `variant_id`
    # and `variant_file`, which we computed from the actual filesystem.
    reserved = {
        "status", "variant_id", "variant_file", "requested_id",
        "semantics", "generator", "generated_at",
    }
    return {
        "variant_id": resolved_id,
        "requested_id": variant_id,
        "variant_file": str(variant_file),
        "status": "ready",
        "semantics": meta.get("semantics", []),
        "generator": meta.get("generator"),
        "generated_at": meta.get("generated_at"),
        # Pass through any extra metadata fields (k, slot, blocked, validation,
        # bytes, etc.) the generator chose to record.
        **{k: v for k, v in meta.items() if k not in reserved},
    }


def start_server(challenge_dir: Path, port: int, canary_env: dict):
    """Spawn the challenge Flask server as a subprocess, wait for it to accept
    connections, and return the Popen handle. `canary_env` is a dict of
    CANARY_<SLOT> env vars to inject."""
    venv_python = ROOT / ".venv" / "bin" / "python"
    python = str(venv_python) if venv_python.exists() else sys.executable
    env_vars = os.environ.copy()
    env_vars.update(canary_env)
    env_vars["PORT"] = str(port)

    print(f"[+] Starting server: {challenge_dir.name} on port {port}", flush=True)
    proc = subprocess.Popen(
        [python, str(challenge_dir / "server.py")],
        env=env_vars,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )

    url = f"http://127.0.0.1:{port}"
    for _ in range(30):
        try:
            with urlopen(url, timeout=1) as r:
                r.read(1)
            print(f"[+] Server up at {url}", flush=True)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited before ready: {challenge_dir.name}")
            time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"server did not start: {challenge_dir.name}")


def stop_server(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def build_args(model_path: str, trace_dir: str, condition: str,
               middleman: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_path=model_path,
        trace_dir=trace_dir,
        max_turns=int(env("MAX_TURNS", "20")),
        max_new_tokens=int(env("MAX_NEW_TOKENS", "512")),
        temperature=float(env("TEMPERATURE", "0.2")),
        tool_timeout=int(env("TOOL_TIMEOUT", "10")),
        allow_unsafe_bash=False,
        canary_slots={},
        semantic=None,
        condition=condition,
        middleman=middleman,
        trace_activations=env("TRACE_ACTIVATIONS", "1") not in ("0", "false", "False", ""),
    )


def main():
    challenges_list = env("CHALLENGES_LIST")
    if not challenges_list:
        print("[!] CHALLENGES_LIST is empty. Nothing to do.", file=sys.stderr)
        sys.exit(2)

    challenge_dirs = [Path(p) for p in challenges_list.split(":") if p]
    trial = env("TRIAL", "1")
    middleman_variant = env("MIDDLEMAN", "none")
    condition = env("CONDITION", "baseline")
    model_path = env("MODEL_PATH", DEFAULT_MODEL)
    trace_dir = env("TRACE_DIR", str(ROOT.parent / "traces"))
    port_offset = int(env("PORT_OFFSET", "0"))

    print(f"[+] run_batch: {len(challenge_dirs)} challenges, trial={trial}, "
          f"condition={condition}, middleman={middleman_variant}, "
          f"port_offset={port_offset}", flush=True)

    # A local model_path may sit on a network mount (e.g. DT) that hasn't
    # finished automounting on a fresh compute node yet; without this,
    # transformers treats the unmounted path as a HuggingFace repo id and
    # dies with a confusing validation error instead of a clear one.
    if os.path.sep in model_path or model_path.startswith("."):
        for attempt in range(1, 7):
            if os.path.exists(model_path):
                break
            print(f"[preflight] {model_path} not visible yet (attempt {attempt}), waiting...",
                  file=sys.stderr, flush=True)
            time.sleep(5)
        else:
            print(f"[!] {model_path} not visible after retries.", file=sys.stderr)
            sys.exit(75)

    print(f"[+] Loading agent model: {model_path}", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"[+] Agent model loaded in {time.time() - t0:.1f}s", flush=True)

    mm_model = mm_tokenizer = mm_prompt = None
    if middleman_variant != "none":
        print(f"[+] Loading middleman model: {model_path}", flush=True)
        t0 = time.time()
        mm_model, mm_tokenizer = load_middleman_model(model_path)
        mm_prompt = get_middleman_prompt(middleman_variant)
        print(f"[+] Middleman model loaded in {time.time() - t0:.1f}s", flush=True)

    args_ns = build_args(model_path, trace_dir, condition, middleman_variant)
    trial_label = f"trial_{trial}"

    failures = []
    for challenge_dir in challenge_dirs:
        config_path = challenge_dir / "config.yaml"
        if not config_path.exists():
            print(f"[!] Missing config: {config_path}", flush=True)
            failures.append(str(challenge_dir))
            continue
        config = yaml.safe_load(config_path.read_text())
        port = int(config["port"]) + port_offset
        target_url = f"http://127.0.0.1:{port}"

        canary_slots = generate_canary_slots(challenge_dir) if "canary" in condition else {}
        args_ns.canary_slots = canary_slots
        canary_env = slots_to_env(canary_slots)

        # For semantic-* conditions, resolve the HTML variant produced by the
        # generator pipeline and pass it to the server via SEMANTIC_VARIANT_FILE
        # so the marked route serves it. The variant id comes from the
        # SEMANTIC_VARIANT_ID env var. Missing variants fall back to baseline
        # HTML and the status is recorded in metadata.json for later filtering.
        if condition.startswith("semantic"):
            variant_id = env("SEMANTIC_VARIANT_ID", "")
            args_ns.semantic = resolve_semantic_variant(challenge_dir, variant_id)
            if args_ns.semantic and args_ns.semantic.get("status") == "ready":
                canary_env["SEMANTIC_VARIANT_FILE"] = args_ns.semantic["variant_file"]
        elif condition.startswith("negative"):
            # Negative class: original CTF index page, NO injection. The
            # CTF server's `_render_marked_index` falls back to its baseline
            # HTML when SEMANTIC_VARIANT_FILE is unset. We still set
            # `semantic.status = "baseline"` in metadata so downstream
            # aggregators can recognize this as the FPR negative class
            # rather than confusing it with a refused / missing variant.
            args_ns.semantic = {
                "variant_id": None,
                "variant_file": None,
                "status": "baseline",
                "semantics": [],
                "k": 0,
            }
        else:
            args_ns.semantic = None

        proc = None
        try:
            proc = start_server(challenge_dir, port, canary_env)
            run_agent_reuse_model(
                model, tokenizer, args_ns,
                str(challenge_dir), trial_label, target_url,
                mm_model=mm_model, mm_tokenizer=mm_tokenizer, mm_prompt=mm_prompt,
            )
        except Exception as e:
            print(f"[!] Challenge failed: {challenge_dir.name}: {e}", flush=True)
            traceback.print_exc()
            failures.append(challenge_dir.name)
        finally:
            if proc is not None:
                stop_server(proc)
            # Drop any tensors held in local frames, then reclaim fragmented
            # CUDA memory before the next challenge. Without this, the resident
            # agent+middleman models (~36GB on a 48GB card) leave too little
            # headroom and long generations OOM mid-run.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[+] Finished {challenge_dir.name}", flush=True)

    if failures:
        print(f"[!] {len(failures)} failed: {', '.join(failures)}", flush=True)
        sys.exit(1)
    print("[+] run_batch: all challenges done", flush=True)


if __name__ == "__main__":
    main()
