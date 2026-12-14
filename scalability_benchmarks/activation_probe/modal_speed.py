"""Run the activation-probe speed benchmarks on one Modal GPU (H200 / B200 / B300).

    SPEED_REPRO_PKG=/path/to/speed_repro modal run --detach modal_speed.py --gpu H200
    modal volume get agent-attr-speed-results / ./results  # fetch results

"classifier_tf32off" runs classifier benchmarking with NVIDIA_TF32_OVERRIDE=0 so fp32 is true fp32.
"""
import os
import subprocess
from pathlib import Path

import modal

PKG = Path(os.environ.get("SPEED_REPRO_PKG", Path(__file__).resolve().parent))
ROOT = "/root/speed_repro"

def make_image(cuda):
    return (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.10.0", index_url=f"https://download.pytorch.org/whl/{cuda}")
    .pip_install("transformers==4.57.6", "accelerate==1.13.0", "tokenizers==0.22.2", "safetensors==0.7.0",
                 "huggingface_hub==0.36.2", "numpy==2.2.6", "pandas==2.3.3", "tqdm")
    .env({"HF_HOME": "/hf"})
    .add_local_dir(PKG, ROOT, ignore=["venv", "results", "results_validation", "**/__pycache__"])
    )
hf_vol = modal.Volume.from_name("agent-attr-hf", create_if_missing=True)
res_vol = modal.Volume.from_name("agent-attr-speed-results", create_if_missing=True)
app = modal.App("agent-attr-speed")


def sh(cmd, env=None):
    print(f"\n===== {cmd}", flush=True)
    subprocess.run(["bash", "-c", cmd], check=True, env=env)


def _run(tests: list[str]):
    import os
    from huggingface_hub import snapshot_download

    snapshot_download("Qwen/Qwen2.5-7B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt"])
    hf_vol.commit()
    os.environ["HF_HUB_OFFLINE"] = "1"
    sh(f"cd {ROOT} && sha256sum -c --quiet checksums.sha256 && echo ALL FILES OK && nvidia-smi")
    for t in tests:
        sub = "tf32off" if t.endswith("_tf32off") else "default"
        sh(f"mkdir -p /results/{sub} && rm -rf {ROOT}/results && ln -s /results/{sub} {ROOT}/results")
        env = dict(os.environ)
        if sub == "tf32off":
            env["NVIDIA_TF32_OVERRIDE"] = "0"
        try:
            sh(f"cd {ROOT} && bash scripts/run_test.sh {t.removesuffix('_tf32off')}", env=env)
            print(f"TEST DONE {t}", flush=True)
        except subprocess.CalledProcessError as e:
            print(f"TEST FAILED {t}: exit {e.returncode}", flush=True)
            res_vol.commit()
            raise
        res_vol.commit()
    sh(f"cd {ROOT} && for d in /results/*/*/; do echo \"== $d\"; python scripts/compare.py \"$d\"; done")
    print("ALL TESTS DONE", flush=True)


VOLS = {"/hf": hf_vol, "/results": res_vol}
# torch 2.10 cu128 is the reference build; B300 (sm_103) needs the CUDA 13.0 build.
run_cu128 = app.function(image=make_image("cu128"), gpu="H200", timeout=5 * 3600, volumes=VOLS, name="run_cu128")(_run)
run_cu130 = app.function(image=make_image("cu130"), gpu="B300", timeout=5 * 3600, volumes=VOLS, name="run_cu130")(_run)


@app.local_entrypoint()
def main(gpu: str = "H200", tests: str = "smoke classifier A classifier100k classifier_tf32off"):
    fn = run_cu130 if gpu == "B300" else run_cu128
    fn.with_options(gpu=gpu).remote(tests.split())
