"""Camada de dados: shards, manifest, leitura em lote e retomada.

Só precisa de numpy. torch, tiktoken, pyarrow e huggingface_hub são trocados por substitutos mínimos
enquanto a célula é carregada, então roda em qualquer máquina:

    python tests/test_data_layer.py
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest import mock

import numpy as np

from nbtools import cell_path


class FakeTensor:
    def __init__(self, a):
        self.a = a

    def __getitem__(self, k):
        return FakeTensor(self.a[k])

    def view(self, *shape):
        return FakeTensor(self.a.reshape(shape))

    def to(self, *args, **kwargs):
        return self


class FakeEnc:
    eot_token = 50256

    def encode_ordinary_batch(self, texts, num_threads=1):
        return [[(ord(ch) * 7) % 50000 for ch in t] for t in texts]


class FakeBatch:
    def __init__(self, texts):
        self.texts = texts

    def column(self, i):
        return types.SimpleNamespace(to_pylist=lambda: self.texts)


class FakeParquetFile:
    def __init__(self, path):
        self.docs = json.loads(Path(path).read_text())

    def iter_batches(self, batch_size, columns):
        for i in range(0, len(self.docs), 7):
            yield FakeBatch(self.docs[i:i + 7])


def load_data_cell(root):
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: FakeTensor(a)
    tiktoken = types.ModuleType("tiktoken")
    tiktoken.get_encoding = lambda name: FakeEnc()
    pq = types.ModuleType("pyarrow.parquet")
    pq.ParquetFile = FakeParquetFile
    pyarrow = types.ModuleType("pyarrow")
    pyarrow.parquet = pq
    hub = types.ModuleType("huggingface_hub")
    hub.HfApi, hub.hf_hub_download = object, None
    stubs = {"torch": torch, "tiktoken": tiktoken, "pyarrow": pyarrow, "pyarrow.parquet": pq, "huggingface_hub": hub}
    ns = {"os": os, "sys": sys, "json": json, "time": time, "shutil": shutil, "threading": threading, "Path": Path,
          "np": np, "torch": torch, "DEVICE": "cpu", "LOCAL_RAW": root / "raw"}
    path = cell_path("data_utils")
    with mock.patch.dict(sys.modules, stubs):
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    ns["SHARD_TOKENS"] = 5000
    return ns


def make_shards(ns, root):
    drive, local = root / "drive", root / "local"
    drive.mkdir(parents=True)
    local.mkdir(parents=True)
    rng = np.random.default_rng(0)
    docs = ["".join(chr(97 + int(c)) for c in rng.integers(0, 26, size=int(rng.integers(50, 400)))) for _ in range(120)]
    src = root / "fake.parquet"
    src.write_text(json.dumps(docs))
    names, total, val = ns["process_parquet"](src, "train_000", drive, local, lambda b: b.column(0).to_pylist(),
                                              ["text"], val_needed=True, val_tokens=3000)
    return docs, drive, local, names, total, val


def test_process_parquet_and_manifest(tmp_path):
    ns = load_data_cell(tmp_path)
    docs, drive, local, names, total, val = make_shards(ns, tmp_path)
    assert val["tokens"] == 3000
    assert total + val["tokens"] == sum(len(d) + 1 for d in docs)
    assert len(names) == -(-total // 5000)

    manifest = {"files": {"a.parquet": {"shards": names, "tokens": total}}, "val": val}
    ns["save_manifest"](drive, manifest)
    assert ns["load_manifest"](drive) == manifest
    assert ns["train_shards"](manifest) == names
    assert ns["manifest_tokens"](manifest) == total
    assert ns["load_manifest"](tmp_path / "vazio") == {"files": {}, "val": None}

    # validação + shards, concatenados, reproduzem os tokens na ordem original, com EOT antes de cada documento
    expected = np.concatenate([np.array([50256] + t, dtype=np.uint16) for t in FakeEnc().encode_ordinary_batch(docs)])
    got = np.concatenate([ns["read_shard"](drive / val["name"])] + [ns["read_shard"](drive / n) for n in names])
    assert np.array_equal(expected, got)


def test_loader_order_targets_epochs_and_resume(tmp_path):
    ns = load_data_cell(tmp_path)
    _, drive, local, names, _, _ = make_shards(ns, tmp_path)
    T = 16
    stream = np.concatenate([ns["read_shard"](drive / n) for n in names])
    loader = ns["TokenLoader"](drive, local, names, T, 123)
    seen = []
    for _ in range(400):
        x, y = loader.next_batch(4)
        assert x.a.shape == (4, T) and y.a.shape == (4, T)
        assert np.array_equal(x.a.reshape(-1)[1:], y.a.reshape(-1)[:-1])   # y é x deslocado de um token
        seen.append((x.a.copy(), loader.state()))
    assert loader.epoch >= 1
    assert np.array_equal(seen[0][0].reshape(-1), stream[:4 * T].astype(np.int64))

    # recriar o loader com o estado do passo k reproduz os lotes seguintes, mesmo com o disco local vazio
    local2 = tmp_path / "local2"
    local2.mkdir()
    for k in (0, 57, 199, 333):
        resumed = ns["TokenLoader"](drive, local2, names, T, 123, state=seen[k][1])
        for j in range(k + 1, min(k + 40, 400)):
            assert np.array_equal(resumed.next_batch(4)[0].a, seen[j][0]), (k, j)


def test_micro_batch_size_does_not_change_the_data(tmp_path):
    ns = load_data_cell(tmp_path)
    _, drive, local, names, _, _ = make_shards(ns, tmp_path)
    a_loader = ns["TokenLoader"](drive, local, names, 16, 123)
    b_loader = ns["TokenLoader"](drive, local, names, 16, 123)
    a = np.concatenate([a_loader.next_batch(2)[0].a for _ in range(8)])
    b = np.concatenate([b_loader.next_batch(8)[0].a for _ in range(2)])
    assert np.array_equal(a, b)
    assert a_loader.state() == b_loader.state()


def test_truncated_shard_is_rejected(tmp_path):
    ns = load_data_cell(tmp_path)
    _, drive, local, names, _, _ = make_shards(ns, tmp_path)
    raw = (drive / names[0]).read_bytes()
    bad = local / "bad.bin"
    bad.write_bytes(raw[:len(raw) // 2])
    try:
        ns["read_shard"](bad)
    except AssertionError:
        return
    raise AssertionError("shard truncado não foi detectado")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            tmp = Path(tempfile.mkdtemp(prefix="connor_test_"))
            try:
                fn(tmp)
                print(f"ok  {name}")
            finally:
                time.sleep(0.2)   # deixa as cópias em segundo plano terminarem
                shutil.rmtree(tmp, ignore_errors=True)
