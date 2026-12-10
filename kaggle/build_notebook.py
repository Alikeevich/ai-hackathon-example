import json
from pathlib import Path

REPO = "https://github.com/Alikeevich/ai-hackathon-example"
LLAMA_TAG = "b13075"

cells = [
    ("markdown", """# Qwen3.5-0.8B tutor: LoRA -> GGUF

GPU T4 x2, Internet On, Run All."""),
    ("code", f"""!nvidia-smi
!rm -rf repo && git clone --depth 1 {REPO} repo
%cd repo
!git log -1 --format='commit %H %s'"""),
    ("code", """!pip install -q -U "transformers>=4.57" "peft>=0.17" "accelerate" "huggingface_hub" "safetensors"
import torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))

import os, subprocess

def sh(cmd, **env):
    p = subprocess.Popen(cmd, shell=True, env={**os.environ, **env}, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        if "Reconstructing" in line or "Downloading bytes" in line:
            continue
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"failed: {cmd}")"""),
    ("code", """sh("python -m train.train_lora --out /kaggle/working/merged --epochs 2 --bs 2 --accum 8 --grad-ckpt",
   CUDA_VISIBLE_DEVICES="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")"""),
    ("code", f"""!rm -rf llama.cpp && git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp
!pip install -q ./llama.cpp/gguf-py sentencepiece
sh("python llama.cpp/convert_hf_to_gguf.py /kaggle/working/merged --outtype q8_0 --outfile /kaggle/working/model.gguf")
!ls -la /kaggle/working/model.gguf && sha256sum /kaggle/working/model.gguf
!cp /kaggle/working/model.gguf models/model.gguf"""),
    ("code", f"""import subprocess, time, os, requests
!mkdir -p /kaggle/working/llama-bin && curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz | tar xz -C /kaggle/working/llama-bin
server = subprocess.check_output("find /kaggle/working/llama-bin -type f -name llama-server | head -n1", shell=True, text=True).strip()
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(server))
proc = subprocess.Popen([server, "-m", "/kaggle/working/model.gguf", "--host", "127.0.0.1", "--port", "8081",
                         "-t", "4", "-c", "4096", "--log-disable"], env=env)
for _ in range(120):
    try:
        if requests.get("http://127.0.0.1:8081/health", timeout=1).ok: break
    except Exception: pass
    time.sleep(1)
else:
    raise RuntimeError("llama-server did not start")
print("llama-server ready")"""),
    ("code", """!pip install -q fastapi uvicorn
!TUTOR_BACKEND=llamacpp MODEL_PATH=/kaggle/working/model.gguf python -m bench.run_bench --csv data/check.csv --examples 5
!cp BENCH_REPORT.md /kaggle/working/BENCH_REPORT.md
proc.terminate()"""),
    ("code", """!rm -rf /kaggle/working/merged /kaggle/working/llama-bin
!ls -la /kaggle/working"""),
]


def to_nb(cells):
    nb_cells = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb_cells.append(c)
    return {"cells": nb_cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}


out = Path(__file__).with_name("tutor-finetune.ipynb")
out.write_text(json.dumps(to_nb(cells), ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
