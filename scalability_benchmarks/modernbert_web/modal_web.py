"""Run web_bench.py (the paper's 28-label ModernBERT web detector) on one Modal GPU.

    modal run --detach modal_web.py --gpu H200 [--smoke]
    modal run --detach modal_web.py --gpu B200
    modal volume get agent-attr-web-results / ./results

torch 2.8.0 + the prebuilt flash-attn 2.8.3 wheel for it (no wheel exists for torch 2.10),
transformers 4.57.6 as in the chat runs. The repo's web code is mounted unchanged.
"""
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("REPO_ROOT", HERE.parents[1]))
REPO_SRC = REPO_ROOT / "web_agents" / "semantic_canaries"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", REPO_ROOT / "models" / "modernBERT_semantic_detector"))
DATA_DIR = Path(os.environ.get("DATA_DIR", HERE / "data"))
FA_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
            "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl")

image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")  # glibc 2.35; the flash-attn wheel needs >= 2.32
    .apt_install("build-essential")  # C compiler for torch.compile, which ModernBERT uses on CUDA
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.57.6", "accelerate==1.13.0", "tokenizers==0.22.2", "safetensors==0.7.0",
                 "huggingface_hub==0.36.2", "numpy==2.2.6", FA_WHEEL)
    .env({"HF_HOME": "/hf", "REPO": "/root/repo", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(REPO_SRC, "/root/repo/web_agents/semantic_canaries",
                   ignore=["results", "**/__pycache__", "*.npy", "*.npz"])
    .add_local_dir(MODEL_DIR, "/root/repo/models/modernBERT_semantic_detector")
    .add_local_file(DATA_DIR / "cc_sample_2000.jsonl", "/root/data/cc_sample_2000.jsonl")
    .add_local_file(DATA_DIR / "k7_positives_500.jsonl", "/root/data/k7_positives_500.jsonl")
    .add_local_file(HERE / "web_bench.py", "/root/web_bench.py")
)
hf_vol = modal.Volume.from_name("agent-attr-hf", create_if_missing=True)
res_vol = modal.Volume.from_name("agent-attr-web-results", create_if_missing=True)
app = modal.App("agent-attr-web")


@app.function(image=image, gpu="H200", cpu=8, timeout=3 * 3600, volumes={"/hf": hf_vol, "/results": res_vol})
def run(smoke: bool):
    import torch
    from huggingface_hub import snapshot_download
    snapshot_download("answerdotai/ModernBERT-base")
    hf_vol.commit()
    slug = torch.cuda.get_device_name(0).replace(" ", "_")
    env = {**__import__("os").environ, "HF_HUB_OFFLINE": "1", "OUT": f"/results/{slug}"}
    subprocess.run(["nvidia-smi"], check=True)
    cmd = ["python", "/root/web_bench.py", "--data", "/root/data/cc_sample_2000.jsonl",
           "--pos", "/root/data/k7_positives_500.jsonl"] + (["--smoke"] if smoke else [])
    try:
        rc = subprocess.run(cmd, env=env).returncode
    finally:
        res_vol.commit()
    print(f"web_bench exit code {rc}", flush=True)


@app.local_entrypoint()
def main(gpu: str = "H200", smoke: bool = False):
    run.with_options(gpu=gpu).remote(smoke)
