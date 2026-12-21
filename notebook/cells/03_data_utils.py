# ============================================================
# 3) DADOS: tokenização em shards no Drive (retomável) e leitura em lote
# ============================================================
import tiktoken
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ENC = tiktoken.get_encoding("gpt2")
EOT = ENC.eot_token                 # 50256, separa documentos
SHARD_MAGIC, SHARD_VERSION = 20240520, 1
SHARD_TOKENS = 100_000_000          # tokens por shard (200 MB em uint16)
VAL_TOKENS = 10_000_000             # tokens reservados para validação
N_TOK_THREADS = max(1, os.cpu_count() or 1)
_COPY_LOCK = threading.Lock()


def copy_atomic(src, dst):
    # Copia para um nome temporário e renomeia: um arquivo pela metade nunca fica com o nome final.
    tmp = Path(str(dst) + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def write_shard(path, tokens):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = SHARD_MAGIC, SHARD_VERSION, len(tokens)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header.tobytes())
        f.write(np.ascontiguousarray(tokens, dtype=np.uint16).tobytes())
    os.replace(tmp, path)


def read_shard(path):
    with open(path, "rb") as f:
        header = np.frombuffer(f.read(1024), dtype=np.int32)
        assert header[0] == SHARD_MAGIC and header[1] == SHARD_VERSION, f"shard inválido: {path}"
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == int(header[2]), f"shard truncado: {path}"
    return tokens


def fetch_local(drive_dir, local_dir, name):
    # Garante uma cópia do shard no disco local (ler direto do Drive é lento).
    dst = Path(local_dir) / name
    with _COPY_LOCK:
        if not dst.exists():
            copy_atomic(Path(drive_dir) / name, dst)
    return dst


def load_manifest(data_dir):
    p = Path(data_dir) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {"files": {}, "val": None}


def save_manifest(data_dir, manifest):
    p = Path(data_dir) / "manifest.json"
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, p)


def manifest_tokens(manifest):
    return sum(f["tokens"] for f in manifest["files"].values())


def train_shards(manifest):
    return [s for f in sorted(manifest["files"]) for s in manifest["files"][f]["shards"]]


def encode_docs(texts):
    # Tokeniza uma lista de documentos e devolve um único vetor uint16, com EOT antes de cada documento.
    toks = ENC.encode_ordinary_batch(texts, num_threads=N_TOK_THREADS)
    out = np.empty(sum(len(t) for t in toks) + len(toks), dtype=np.uint16)
    i = 0
    for t in toks:
        out[i] = EOT
        out[i + 1:i + 1 + len(t)] = t
        i += len(t) + 1
    return out


class ShardWriter:
    # Acumula tokens e grava shards no disco local e no Drive.
    def __init__(self, data_dir, local_dir, prefix):
        self.data_dir, self.local_dir, self.prefix = Path(data_dir), Path(local_dir), prefix
        self.buf = np.empty(SHARD_TOKENS, dtype=np.uint16)
        self.n, self.k, self.total, self.names = 0, 0, 0, []

    def add(self, arr):
        while len(arr):
            take = min(len(arr), len(self.buf) - self.n)
            self.buf[self.n:self.n + take] = arr[:take]
            self.n += take
            arr = arr[take:]
            if self.n == len(self.buf):
                self.flush()

    def flush(self):
        if self.n == 0:
            return
        name = f"{self.prefix}_{self.k:02d}.bin"
        write_shard(self.local_dir / name, self.buf[:self.n])
        copy_atomic(self.local_dir / name, self.data_dir / name)
        self.names.append(name)
        self.total += self.n
        self.k += 1
        self.n = 0


def process_parquet(path, prefix, data_dir, local_dir, to_texts, columns, val_needed, val_tokens):
    # Tokeniza um arquivo parquet inteiro. Devolve (shards, tokens de treino, info do shard de validação).
    writer = ShardWriter(data_dir, local_dir, prefix)
    val_parts, val_n = [], 0
    t0 = t_print = time.time()
    done = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=columns):
        arr = encode_docs(to_texts(batch))
        done += len(arr)
        if val_needed and val_n < val_tokens:      # os primeiros val_tokens do arquivo ficam para validação
            take = min(len(arr), val_tokens - val_n)
            val_parts.append(arr[:take])
            val_n += take
            arr = arr[take:]
        writer.add(arr)
        if time.time() - t_print > 60:
            t_print = time.time()
            print(f"    {done / 1e6:,.0f} M tokens ({done / (time.time() - t0) / 1e6:.2f} M tok/s)")
    writer.flush()
    val_info = None
    if val_needed and val_n > 0:
        name = "val_000.bin"
        write_shard(Path(local_dir) / name, np.concatenate(val_parts))
        copy_atomic(Path(local_dir) / name, Path(data_dir) / name)
        val_info = {"name": name, "tokens": int(val_n)}
    return writer.names, int(writer.total), val_info


def prepare_dataset(repo, subset, data_dir, local_dir, target_tokens, to_texts, columns, val_tokens, name_filter=""):
    # Baixa e tokeniza arquivos do Hugging Face até haver target_tokens no Drive.
    # Retomável: cada arquivo concluído entra no manifest; se a sessão cair, continua do próximo.
    manifest = load_manifest(data_dir)
    if manifest["val"] and manifest_tokens(manifest) >= target_tokens:
        print(f"Dados prontos em {data_dir}: {manifest_tokens(manifest) / 1e9:.2f} B tokens.")
        return manifest
    files = sorted(e.path for e in HfApi().list_repo_tree(repo, path_in_repo=subset, repo_type="dataset")
                   if e.path.endswith(".parquet") and name_filter in e.path.rsplit("/", 1)[-1])
    assert files, f"nenhum parquet em {repo}/{subset}"
    print(f"Preparando dados: {manifest_tokens(manifest) / 1e9:.2f} B prontos, alvo {target_tokens / 1e9:.2f} B, "
          f"{len(files)} arquivos disponíveis.")
    for fi, f in enumerate(files):
        if manifest["val"] and manifest_tokens(manifest) >= target_tokens:
            break
        if f in manifest["files"]:
            continue
        t0 = time.time()
        print(f"  [{fi + 1}/{len(files)}] {f}")
        path = hf_hub_download(repo, f, repo_type="dataset", local_dir=str(LOCAL_RAW))
        names, total, val_info = process_parquet(path, f"train_{fi:03d}", data_dir, local_dir, to_texts, columns,
                                                 val_needed=manifest["val"] is None, val_tokens=val_tokens)
        if val_info:
            manifest["val"] = val_info
        manifest["files"][f] = {"shards": names, "tokens": total}
        save_manifest(data_dir, manifest)
        os.remove(path)
        print(f"    ok: {total / 1e6:,.0f} M tokens em {(time.time() - t0) / 60:.1f} min "
              f"(total {manifest_tokens(manifest) / 1e9:.2f} B)")
    if manifest_tokens(manifest) < target_tokens:
        print(f"Aviso: o conjunto tem {manifest_tokens(manifest) / 1e9:.2f} B tokens, menos que o orçamento. "
              f"O treino vai dar mais de uma passada nos dados.")
    return manifest


class TokenLoader:
    # Lê os shards em sequência e devolve lotes (x, y). O estado (época, shard, posição) vai no
    # checkpoint, então a retomada continua exatamente do mesmo ponto dos dados.
    def __init__(self, data_dir, local_dir, names, block_size, seed, state=None):
        self.data_dir, self.local_dir, self.names = data_dir, local_dir, list(names)
        self.T, self.seed = block_size, seed
        self.epoch, self.i, self.pos = state if state else (0, 0, 0)
        self.i = min(self.i, len(self.names) - 1)
        self.tokens, self.loaded, self.current = None, None, None

    def state(self):
        return [int(self.epoch), int(self.i), int(self.pos)]

    def _order(self, epoch):
        if epoch == 0:
            return list(range(len(self.names)))
        return np.random.default_rng(self.seed + epoch).permutation(len(self.names)).tolist()

    def _load(self):
        order = self._order(self.epoch)
        name = self.names[order[self.i]]
        nxt = self.names[order[self.i + 1]] if self.i + 1 < len(self.names) else None
        self.tokens = read_shard(fetch_local(self.data_dir, self.local_dir, name))
        self.loaded = (self.epoch, self.i)
        # Apaga a cópia local do shard que já passou (o Drive continua com ele), para o disco não encher.
        if self.current not in (None, name, nxt) and Path(self.local_dir) != Path(self.data_dir):
            with _COPY_LOCK:
                try:
                    (Path(self.local_dir) / self.current).unlink(missing_ok=True)
                except OSError:
                    pass
        self.current = name
        if nxt is not None:                # já vai copiando o próximo shard do Drive em segundo plano
            threading.Thread(target=fetch_local, args=(self.data_dir, self.local_dir, nxt), daemon=True).start()

    def next_batch(self, rows):
        need = rows * self.T + 1
        skipped = 0
        while True:
            if self.loaded != (self.epoch, self.i):
                self._load()
            if self.pos + need <= len(self.tokens):
                break
            self.i, self.pos = self.i + 1, 0
            if self.i >= len(self.names):
                self.i, self.epoch = 0, self.epoch + 1
            skipped += 1
            assert skipped <= len(self.names) + 1, "os shards são pequenos demais para um lote"
        buf = torch.from_numpy(self.tokens[self.pos:self.pos + need].astype(np.int64))
        self.pos += rows * self.T
        x = buf[:-1].view(rows, self.T).to(DEVICE, non_blocking=True)
        y = buf[1:].view(rows, self.T).to(DEVICE, non_blocking=True)
        return x, y
