"""Utilitários de teste: executam as células do notebook em um namespace, como o Colab faria."""
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebook" / "cells"

# Modelo minúsculo com blocos repetidos, para rodar em CPU em poucos segundos.
DEBUG_PRESET = dict(n_layer=4, n_head=2, n_embd=64, loop_start=1, loop_end=3, n_loops=2,
                    tokens_per_step=512, total_tokens=512 * 60)


def cell_path(name):
    matches = sorted(CELLS.glob(f"*_{name}.py"))
    assert len(matches) == 1, f"esperava uma célula '*_{name}.py', achei {matches}"
    return matches[0]


def exec_cell(ns, name):
    path = cell_path(name)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)


def make_ns(drive_root, preset=None, **overrides):
    """Roda as células de configuração, ambiente e dados com um preset de depuração em CPU."""
    ns = {"__name__": "connor_notebook"}
    exec_cell(ns, "config")
    ns["PRESETS"]["debug"] = dict(DEBUG_PRESET, **(preset or {}))
    ns.update(PRESET="debug", BLOCK_SIZE=64, DRIVE_ROOT=str(drive_root), ALLOW_CPU=True, USE_COMPILE=False,
              AUTO_SHUTDOWN=False, CHAT_FINETUNE=False, LOG_EVERY=5, EVAL_EVERY=20, CKPT_EVERY_MIN=1e9,
              WARMUP_STEPS=5, MAX_SESSION_HOURS=None)
    ns.update(overrides)
    exec_cell(ns, "setup")
    exec_cell(ns, "data_utils")
    ns["SHARD_TOKENS"], ns["VAL_TOKENS"] = 20000, 3000
    return ns


def load_code(ns):
    exec_cell(ns, "model")
    exec_cell(ns, "train")


def pretrain(ns):
    exec_cell(ns, "run_pretrain")
    return ns["PRETRAIN_STATUS"], ns["model"]


def pause_after(ns, n_steps):
    """Faz o treino pausar de forma determinística depois de n_steps passos nesta sessão."""
    calls = {"n": 0}

    def limit():
        calls["n"] += 1
        return "pausa de teste" if calls["n"] >= n_steps else None

    ns["session_limit_reached"] = limit


def interrupt_at_batch(ns, n_batches):
    """Simula 'Interromper execução' no meio de um passo: KeyboardInterrupt ao pedir o lote número n_batches."""
    base = ns["TokenLoader"]

    class InterruptingLoader(base):
        calls = 0

        def next_batch(self, rows):
            InterruptingLoader.calls += 1
            if InterruptingLoader.calls == n_batches:
                raise KeyboardInterrupt
            return super().next_batch(rows)

    ns["TokenLoader"] = InterruptingLoader


def make_corpus(n_docs, seed=0):
    """Textos simples e previsíveis, gerados por uma gramática pequena."""
    rng = random.Random(seed)
    nouns = ["cat", "dog", "bird", "fish", "horse", "child", "teacher", "farmer", "doctor", "river", "tree", "house"]
    adjectives = ["small", "big", "old", "young", "happy", "quiet", "fast", "slow", "red", "green"]
    verbs = ["sees", "likes", "follows", "finds", "helps", "watches", "calls", "feeds"]
    docs = []
    for _ in range(n_docs):
        sentences = []
        for _ in range(rng.randint(5, 20)):
            sentences.append(f"The {rng.choice(adjectives)} {rng.choice(nouns)} {rng.choice(verbs)} "
                             f"the {rng.choice(adjectives)} {rng.choice(nouns)}.")
        docs.append(" ".join(sentences))
    return docs


def write_data(ns, n_docs=600, seed=0):
    """Tokeniza um parquet sintético com o código do notebook e grava shards e manifest no 'Drive'."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(ns["LOCAL_RAW"]) / "synthetic.parquet"
    pq.write_table(pa.table({"text": make_corpus(n_docs, seed)}), path)
    names, total, val = ns["process_parquet"](path, "train_000", ns["DATA_DIR"], ns["LOCAL_DATA"],
                                              lambda batch: batch.column(0).to_pylist(), ["text"],
                                              val_needed=True, val_tokens=ns["VAL_TOKENS"])
    ns["save_manifest"](ns["DATA_DIR"], {"files": {"synthetic.parquet": {"shards": names, "tokens": total}}, "val": val})
    return names, total, val
