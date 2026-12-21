# ============================================================
# 2) AMBIENTE: Drive, pacotes, GPU e pastas
# ============================================================
import os, sys, gc, json, math, time, shutil, threading, contextlib, subprocess, importlib.util
from pathlib import Path
import numpy as np

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB and DRIVE_ROOT.startswith("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")

_missing = [p for p in ("tiktoken", "huggingface_hub", "pyarrow", "matplotlib") if importlib.util.find_spec(p) is None]
if _missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_missing], check=True)

import torch

HAS_GPU = torch.cuda.is_available()
DEVICE = "cuda" if HAS_GPU else "cpu"
CAN_TRAIN = HAS_GPU or ALLOW_CPU
AMP_DTYPE = None
if HAS_GPU:
    _props = torch.cuda.get_device_properties(0)
    GPU_NAME, VRAM_GB = _props.name, _props.total_memory / 2**30
    # bf16 nativo só existe de Ampere em diante (A100, L4). A T4 usa fp16 com GradScaler.
    AMP_DTYPE = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
else:
    GPU_NAME, VRAM_GB = "nenhuma", 0.0


def autocast():
    if HAS_GPU:
        return torch.autocast("cuda", dtype=AMP_DTYPE)
    return contextlib.nullcontext()


# --- Preset e pastas ---
CFG = dict(PRESETS[PRESET])
RUN = RUN_NAME or PRESET
TOTAL = float(TOTAL_TOKENS or CFG["total_tokens"])
MODEL_CFG = dict(vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE, n_layer=CFG["n_layer"], n_head=CFG["n_head"],
                 n_embd=CFG["n_embd"], loop_start=CFG["loop_start"], loop_end=CFG["loop_end"], n_loops=CFG["n_loops"])
if CHAT_FINETUNE is None:
    CHAT_FINETUNE = PRESET in ("base", "medium")

DRIVE = Path(DRIVE_ROOT)
DATA_DIR = DRIVE / "data" / HF_SUBSET.replace("/", "_")   # shards tokenizados do pré-treino
CHAT_DIR = DRIVE / "data" / "chat"                        # shards tokenizados das conversas
RUNS_DIR = DRIVE / "runs"                                 # checkpoints e histórico de cada execução
LOCAL = Path("/content/llm_local") if IN_COLAB else DRIVE.parent / (DRIVE.name + "_local")
LOCAL_DATA, LOCAL_CHAT = LOCAL / "data", LOCAL / "chat"   # cópias no disco local (rápido)
LOCAL_RAW, LOCAL_CKPT = LOCAL / "raw", LOCAL / "ckpt"
for _d in (DATA_DIR, CHAT_DIR, RUNS_DIR, LOCAL_DATA, LOCAL_CHAT, LOCAL_RAW, LOCAL_CKPT):
    _d.mkdir(parents=True, exist_ok=True)


# --- Relógio da sessão (para parar antes do limite do Colab) ---
def _uptime_seconds():
    if IN_COLAB:
        try:
            with open("/proc/uptime") as f:
                return float(f.read().split()[0])
        except Exception:
            pass
    return 0.0


SESSION_START = time.time() - _uptime_seconds()


def session_hours():
    return (time.time() - SESSION_START) / 3600


def session_limit_reached():
    if MAX_SESSION_HOURS and session_hours() >= MAX_SESSION_HOURS:
        return f"limite de {MAX_SESSION_HOURS} h de sessão"
    if CU_PER_HOUR and MAX_CU_THIS_SESSION and session_hours() * CU_PER_HOUR >= MAX_CU_THIS_SESSION:
        return f"limite de {MAX_CU_THIS_SESSION} CU nesta sessão"
    return None


print(f"GPU: {GPU_NAME} ({VRAM_GB:.0f} GB) | precisão: {str(AMP_DTYPE).replace('torch.', '') if AMP_DTYPE else 'float32'}"
      f" | torch {torch.__version__}")
print(f"Preset: {PRESET} | execução: {RUN} | orçamento: {TOTAL / 1e9:.2f} B tokens | sessão: {session_hours():.2f} h")
print(f"Drive: {DRIVE}")
if not CAN_TRAIN:
    print("Sem GPU neste runtime: vou só preparar os dados (barato) e pular o treino.")
