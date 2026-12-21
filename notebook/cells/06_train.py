# ============================================================
# 6) TREINO: otimizador Muon, checkpoints no Drive e laço de treino retomável
# ============================================================
VAL_ROWS = 256              # sequências usadas em cada avaliação
_UPLOAD_THREADS = []        # cópias de checkpoint para o Drive ainda em andamento


def zeropower_newtonschulz5(G, steps=5):
    # Aproxima a matriz ortogonal mais próxima de G (iteração de Newton-Schulz quíntica).
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return (X.mT if transposed else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    # Momento de Nesterov seguido de ortogonalização da atualização. Só para matrizes 2D.
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - group["momentum"])
                update = zeropower_newtonschulz5(p.grad.lerp(buf, group["momentum"]), group["ns_steps"])
                p.add_(update, alpha=-group["lr"] * max(1.0, p.size(-2) / p.size(-1)) ** 0.5)


def lr_multiplier(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = step / max(1, total_steps)
    if progress < DECAY_START:
        return 1.0
    return 1.0 - (1.0 - FINAL_LR_FRAC) * (progress - DECAY_START) / (1.0 - DECAY_START)


def pick_micro_bs(model, rows_per_step, block_size):
    # Maior micro-lote (potência de 2) que cabe na VRAM com folga. O lote efetivo por passo é sempre
    # rows_per_step: o que muda entre GPUs é só em quantos pedaços ele é dividido.
    if not HAS_GPU:
        return min(rows_per_step, 4)
    total = torch.cuda.get_device_properties(0).total_memory
    for bs in (64, 32, 16, 8, 4, 2, 1):
        if bs > rows_per_step or rows_per_step % bs:
            continue
        ok, x, loss = False, None, None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randint(0, model.cfg.vocab_size, (bs, block_size), device=DEVICE)
            with autocast():
                loss = model(x, x)
            loss.backward()
            ok = torch.cuda.max_memory_allocated() < 0.75 * total
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
        model.zero_grad(set_to_none=True)
        del x, loss
        gc.collect()
        torch.cuda.empty_cache()
        if ok:
            return bs
    raise RuntimeError("o modelo não cabe nesta GPU nem com micro-lote 1")


def load_checkpoint(run_dir):
    # Tenta o checkpoint mais recente; se estiver corrompido (sessão caiu no meio da cópia), usa o anterior.
    for name in ("ckpt_last.pt", "ckpt_prev.pt"):
        path = Path(run_dir) / name
        if path.exists():
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                print(f"Retomando de {path.name}: passo {ckpt['step']:,}")
                return ckpt
            except Exception as e:
                print(f"Aviso: não consegui ler {path.name} ({type(e).__name__}: {e}).")
    return None


def save_checkpoint(run_dir, state, wait=False):
    # Grava no disco local (rápido) e copia para o Drive em segundo plano, mantendo o anterior como reserva.
    for t in list(_UPLOAD_THREADS):
        t.join()
        _UPLOAD_THREADS.remove(t)
    run_dir = Path(run_dir)
    local = LOCAL_CKPT / f"{run_dir.name}_ckpt.pt"
    torch.save(state, local)
    history_json = json.dumps(state["history"])

    def upload():
        try:
            tmp, last, prev = run_dir / "ckpt_uploading.pt", run_dir / "ckpt_last.pt", run_dir / "ckpt_prev.pt"
            shutil.copyfile(local, tmp)
            if last.exists():
                os.replace(last, prev)
            os.replace(tmp, last)
            (run_dir / "history.json").write_text(history_json)
        except Exception as e:
            print(f"Aviso: falha ao copiar o checkpoint para o Drive ({type(e).__name__}: {e}).")

    t = threading.Thread(target=upload)
    t.start()
    _UPLOAD_THREADS.append(t)
    if wait:
        t.join()
        _UPLOAD_THREADS.remove(t)


def export_final(run_dir, model, model_cfg, step, val_loss):
    run_dir = Path(run_dir)
    local = LOCAL_CKPT / f"{run_dir.name}_final.pt"
    torch.save({"model": model.state_dict(), "model_cfg": model_cfg, "step": step, "val_loss": val_loss}, local)
    copy_atomic(local, run_dir / "model_final.pt")


@torch.no_grad()
def evaluate(model, val_tokens, micro_bs, block_size):
    rows = min(VAL_ROWS, (len(val_tokens) - 1) // block_size)
    losses, weights = [], []
    for r0 in range(0, rows, micro_bs):
        n = min(micro_bs, rows - r0)
        seg = torch.from_numpy(val_tokens[r0 * block_size:(r0 + n) * block_size + 1].astype(np.int64)).to(DEVICE)
        with autocast():
            loss = model(seg[:-1].view(n, block_size), seg[1:].view(n, block_size))
        losses.append(loss.float().item())
        weights.append(n)
    return float(np.average(losses, weights=weights))


def train_run(run_name, model_cfg, data_dir, local_dir, total_tokens, tokens_per_step,
              lr_scale=1.0, warmup_steps=None, init_weights=None):
    # Treina (ou retoma) a execução run_name. Devolve (status, modelo); status é "done" ou "paused".
    warmup_steps = WARMUP_STEPS if warmup_steps is None else warmup_steps
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    T = model_cfg["block_size"]
    assert tokens_per_step % T == 0
    rows_per_step = tokens_per_step // T
    total_steps = int(total_tokens // tokens_per_step)

    manifest = load_manifest(data_dir)
    names = train_shards(manifest)
    assert names and manifest["val"], f"sem dados tokenizados em {data_dir}"

    torch.manual_seed(SEED)
    model = GPT(GPTConfig(**model_cfg)).to(DEVICE)
    ckpt = load_checkpoint(run_dir)
    if ckpt is not None:
        if ckpt["model_cfg"] != model_cfg or ckpt["tokens_per_step"] != tokens_per_step:
            raise RuntimeError(f"O checkpoint em {run_dir} é de outra configuração. "
                               f"Use outro RUN_NAME ou apague a pasta para recomeçar.")
        model.load_state_dict(ckpt["model"])
    elif init_weights is not None:
        weights = torch.load(init_weights, map_location="cpu", weights_only=False)
        model.load_state_dict(weights["model"])
        del weights
        print(f"Pesos iniciais carregados de {init_weights}")

    step = ckpt["step"] if ckpt else 0
    history = ckpt["history"] if ckpt else {"train": [], "val": []}
    train_seconds = ckpt["train_seconds"] if ckpt else 0.0
    val_tokens = read_shard(fetch_local(data_dir, local_dir, manifest["val"]["name"]))

    if step >= total_steps:
        print(f"'{run_name}' já está concluído ({step:,} passos).")
        if not (run_dir / "model_final.pt").exists():
            export_final(run_dir, model, model_cfg, step, history["val"][-1][2] if history["val"] else None)
        return "done", model

    micro_bs = MICRO_BS or pick_micro_bs(model, rows_per_step, T)
    assert rows_per_step % micro_bs == 0, f"MICRO_BS precisa dividir {rows_per_step}"
    accum = rows_per_step // micro_bs

    # Muon nas matrizes dos blocos, AdamW no embedding (amarrado à cabeça de saída).
    muon_params = [p for n, p in model.named_parameters() if n.startswith("blocks.")]
    adam_params = [p for n, p in model.named_parameters() if not n.startswith("blocks.")]
    assert all(p.ndim == 2 for p in muon_params)
    adam_lr = EMB_LR * (model_cfg["n_embd"] / 768) ** -0.5 * lr_scale
    muon_lr = MUON_LR * lr_scale
    opt_adam = torch.optim.AdamW(adam_params, lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.0)
    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95)
    scaler = torch.amp.GradScaler("cuda") if (HAS_GPU and AMP_DTYPE == torch.float16) else None
    if ckpt is not None:
        opt_adam.load_state_dict(ckpt["opt_adam"])
        opt_muon.load_state_dict(ckpt["opt_muon"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
    opts = [(opt_adam, adam_lr), (opt_muon, muon_lr)]
    loader = TokenLoader(data_dir, local_dir, names, T, SEED, state=ckpt["loader"] if ckpt else None)
    del ckpt
    gc.collect()

    cmodel = torch.compile(model) if (USE_COMPILE and HAS_GPU) else model

    def make_state():
        return dict(model=model.state_dict(), opt_adam=opt_adam.state_dict(), opt_muon=opt_muon.state_dict(),
                    scaler=scaler.state_dict() if scaler is not None else None, step=step, loader=loader.state(),
                    history=history, train_seconds=train_seconds, model_cfg=model_cfg,
                    tokens_per_step=tokens_per_step, total_tokens=total_tokens)

    def run_eval():
        val_loss = evaluate(model, val_tokens, micro_bs, T)
        history["val"].append([step, step * tokens_per_step, val_loss, train_seconds / 3600])
        sample = sample_text(model, SAMPLE_PROMPT, 48).replace("\n", " ")
        print(f">>> passo {step:,} | val loss {val_loss:.4f} | amostra: {sample}")
        return val_loss

    print(f"Execução '{run_name}': passo {step:,} de {total_steps:,} | {tokens_per_step:,} tokens por passo "
          f"= {accum} x {micro_bs} sequências de {T} | GPU {GPU_NAME}")
    status = "done"
    ema = None
    last_ckpt = t_prev = t_log = time.time()
    steps_log, warm, bad_steps = 0, False, 0
    try:
        while step < total_steps:
            mult = lr_multiplier(step, total_steps, warmup_steps)
            for opt, base_lr in opts:
                for group in opt.param_groups:
                    group["lr"] = base_lr * mult

            loss_sum = 0.0
            for _ in range(accum):
                x, y = loader.next_batch(micro_bs)
                with autocast():
                    loss = cmodel(x, y) / accum
                (scaler.scale(loss) if scaler is not None else loss).backward()
                loss_sum = loss_sum + loss.detach().float()
            loss_value = loss_sum.item()
            if not math.isfinite(loss_value):
                # Um lote ruim (raro em fp16) é ignorado. Se repetir, o treino divergiu: para sem salvar.
                bad_steps += 1
                for opt, _ in opts:
                    opt.zero_grad(set_to_none=True)
                if bad_steps > 5:
                    raise RuntimeError(f"loss não finita no passo {step}. O último checkpoint no Drive continua válido.")
                print(f"Aviso: loss não finita no passo {step}, lote ignorado ({bad_steps}/5).")
                continue
            bad_steps = 0
            for opt, _ in opts:
                if scaler is not None:
                    scaler.step(opt)
                else:
                    opt.step()
            if scaler is not None:
                scaler.update()
            for opt, _ in opts:
                opt.zero_grad(set_to_none=True)

            step += 1
            now = time.time()
            train_seconds += now - t_prev
            t_prev = now
            ema = loss_value if ema is None else 0.9 * ema + 0.1 * loss_value
            if warm:
                steps_log += 1
            else:
                warm, t_log = True, now            # o 1º passo da sessão inclui a compilação: fora da medida de velocidade

            if step % LOG_EVERY == 0 and steps_log > 0:
                tok_s = steps_log * tokens_per_step / (now - t_log)
                left_h = (total_steps - step) * tokens_per_step / tok_s / 3600
                cu = f" (~{left_h * CU_PER_HOUR:.0f} CU)" if CU_PER_HOUR else ""
                print(f"passo {step:,}/{total_steps:,} | loss {ema:.4f} | lr x{mult:.2f} | {tok_s / 1e3:.0f}k tok/s | "
                      f"restam {left_h:.1f} h{cu} | sessão {session_hours():.1f} h")
                history["train"].append([step, step * tokens_per_step, ema, mult, tok_s])
                t_log, steps_log = now, 0

            if step % EVAL_EVERY == 0 and step < total_steps:
                run_eval()
            if time.time() - last_ckpt >= CKPT_EVERY_MIN * 60 and step < total_steps:
                save_checkpoint(run_dir, make_state())
                last_ckpt = time.time()
            pause = time.time() - now              # avaliação e checkpoint não contam como tempo de treino
            t_prev += pause
            t_log += pause

            reason = session_limit_reached()
            if reason and step < total_steps:
                print(f"Pausando: {reason}.")
                status = "paused"
                break
    except KeyboardInterrupt:
        print("Interrompido. Salvando checkpoint antes de sair...")
        save_checkpoint(run_dir, make_state(), wait=True)
        print(f"Checkpoint salvo no passo {step:,}.")
        raise

    if status == "done":
        final_val = run_eval()
        save_checkpoint(run_dir, make_state(), wait=True)
        export_final(run_dir, model, model_cfg, step, final_val)
        print(f"Concluído: '{run_name}' | {step * tokens_per_step / 1e9:.2f} B tokens | val loss {final_val:.4f} | "
              f"{train_seconds / 3600:.1f} h de treino no total.")
    else:
        save_checkpoint(run_dir, make_state(), wait=True)
        print(f"Checkpoint salvo no passo {step:,}. Rode o notebook de novo para continuar.")
    return status, model
