"""Modelo, otimizador e laço de treino, executados em CPU com um modelo minúsculo.

Roda as mesmas células que o Colab roda (notebook/cells), com dados sintéticos e o 'Drive' em uma pasta temporária.
"""
import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tiktoken")
pytest.importorskip("pyarrow")

from nbtools import exec_cell, interrupt_at_batch, load_code, make_ns, pause_after, pretrain, write_data  # noqa: E402

torch.set_num_threads(1)   # resultados idênticos entre execuções


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Um pré-treino completo e sem interrupções: 60 passos."""
    drive = tmp_path_factory.mktemp("trained") / "drive"
    ns = make_ns(drive)
    write_data(ns)
    load_code(ns)
    status, model = pretrain(ns)
    return ns, status, model


def final_weights(ns, run="debug"):
    return torch.load(ns["RUNS_DIR"] / run / "model_final.pt", map_location="cpu", weights_only=False)["model"]


def test_end_to_end_training_learns(trained):
    ns, status, _ = trained
    assert status == "done"
    run_dir = ns["RUNS_DIR"] / "debug"
    for name in ("ckpt_last.pt", "model_final.pt", "history.json"):
        assert (run_dir / name).exists(), name
    history = json.loads((run_dir / "history.json").read_text())
    assert [v[0] for v in history["val"]] == [20, 40, 60]
    first_train, final_val = history["train"][0][2], history["val"][-1][2]
    assert 9.0 < first_train < 11.5, first_train            # começa perto de ln(50257) = 10.8
    assert final_val < 7.5 and final_val < first_train - 2  # e aprende
    ckpt = torch.load(run_dir / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 60 and ckpt["loader"][0] == 0


def test_finished_run_is_not_retrained(trained):
    ns, _, _ = trained
    before = (ns["RUNS_DIR"] / "debug" / "ckpt_last.pt").stat().st_mtime_ns
    again = make_ns(ns["DRIVE"])
    load_code(again)
    status, model = pretrain(again)
    assert status == "done" and model is not None
    assert (ns["RUNS_DIR"] / "debug" / "ckpt_last.pt").stat().st_mtime_ns == before


def test_pause_and_resume_match_uninterrupted_run(trained, tmp_path):
    reference = final_weights(trained[0])

    first = make_ns(tmp_path / "drive")
    write_data(first)
    load_code(first)
    pause_after(first, 25)
    status, _ = pretrain(first)
    assert status == "paused"
    ckpt = torch.load(first["RUNS_DIR"] / "debug" / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 25
    assert not (first["RUNS_DIR"] / "debug" / "model_final.pt").exists()

    second = make_ns(tmp_path / "drive")          # "nova sessão": namespace novo, mesmo Drive
    load_code(second)
    status, _ = pretrain(second)
    assert status == "done"
    resumed = final_weights(second)
    assert resumed.keys() == reference.keys()
    worst = max((resumed[k] - reference[k]).abs().max().item() for k in reference)
    assert worst < 1e-5, f"pesos divergem depois de pausar e retomar: {worst}"
    history = json.loads((second["RUNS_DIR"] / "debug" / "history.json").read_text())
    assert [v[0] for v in history["val"]] == [20, 40, 60]
    expected = json.loads((trained[0]["RUNS_DIR"] / "debug" / "history.json").read_text())
    assert [e[0] for e in history["train"]] == [e[0] for e in expected["train"]]
    assert [e[2] for e in history["train"]] == pytest.approx([e[2] for e in expected["train"]], abs=1e-4)


def test_interrupt_in_the_middle_of_a_step_resumes_exactly(trained, tmp_path):
    reference = final_weights(trained[0])
    first = make_ns(tmp_path / "drive")
    write_data(first)
    load_code(first)
    interrupt_at_batch(first, 26)      # 2 lotes por passo: 12 passos completos e o 13º pela metade
    with pytest.raises(KeyboardInterrupt):
        pretrain(first)
    ckpt = torch.load(first["RUNS_DIR"] / "debug" / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 12 and ckpt["loader"] == [0, 0, 12 * 512]

    second = make_ns(tmp_path / "drive")
    load_code(second)
    assert pretrain(second)[0] == "done"
    resumed = final_weights(second)
    worst = max((resumed[k] - reference[k]).abs().max().item() for k in reference)
    assert worst < 1e-5, f"pesos divergem depois de interromper no meio de um passo: {worst}"


def test_corrupt_last_checkpoint_falls_back_to_previous(tmp_path, capsys):
    first = make_ns(tmp_path / "drive", CKPT_EVERY_MIN=0)   # checkpoint a cada passo
    write_data(first)
    load_code(first)
    pause_after(first, 10)
    assert pretrain(first)[0] == "paused"
    run_dir = first["RUNS_DIR"] / "debug"
    last, prev = run_dir / "ckpt_last.pt", run_dir / "ckpt_prev.pt"
    assert last.exists() and prev.exists()
    raw = last.read_bytes()
    last.write_bytes(raw[:len(raw) // 2])                   # sessão caiu no meio da cópia

    second = make_ns(tmp_path / "drive")
    load_code(second)
    capsys.readouterr()
    assert pretrain(second)[0] == "done"
    out = capsys.readouterr().out
    assert "não consegui ler ckpt_last.pt" in out and "Checkpoint ckpt_prev.pt: passo 10" in out
    # o arquivo ruim saiu do caminho: ao fim existem de novo dois checkpoints legíveis
    for name in ("ckpt_last.pt", "ckpt_prev.pt"):
        assert torch.load(run_dir / name, map_location="cpu", weights_only=False)["step"] in (10, 60)


def test_unreadable_checkpoints_stop_instead_of_restarting(tmp_path):
    first = make_ns(tmp_path / "drive", CKPT_EVERY_MIN=0)
    write_data(first)
    load_code(first)
    pause_after(first, 5)
    assert pretrain(first)[0] == "paused"
    run_dir = first["RUNS_DIR"] / "debug"
    sizes = {}
    for name in ("ckpt_last.pt", "ckpt_prev.pt"):
        (run_dir / name).write_bytes((run_dir / name).read_bytes()[:1000])
        sizes[name] = (run_dir / name).stat().st_size

    second = make_ns(tmp_path / "drive")
    load_code(second)
    with pytest.raises(RuntimeError, match="nenhum pôde ser lido"):
        pretrain(second)
    assert {name: (run_dir / name).stat().st_size for name in sizes} == sizes   # nada foi sobrescrito


def test_training_loops_over_small_dataset(tmp_path):
    ns = make_ns(tmp_path / "drive", preset=dict(total_tokens=512 * 40))
    _, total, _ = write_data(ns, n_docs=150)
    assert total < 512 * 40                                 # menos dados que o orçamento: mais de uma época
    load_code(ns)
    assert pretrain(ns)[0] == "done"
    ckpt = torch.load(ns["RUNS_DIR"] / "debug" / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ckpt["loader"][0] >= 1


def test_finetune_starts_from_pretrained_weights(trained):
    base, _, _ = trained
    ns = make_ns(base["DRIVE"])
    load_code(ns)
    status, _ = ns["train_run"]("debug-ft", ns["MODEL_CFG"], ns["DATA_DIR"], ns["LOCAL_DATA"],
                                total_tokens=512 * 10, tokens_per_step=512, lr_scale=0.5, warmup_steps=2,
                                init_weights=ns["RUNS_DIR"] / "debug" / "model_final.pt")
    assert status == "done"
    pretrain_history = json.loads((ns["RUNS_DIR"] / "debug" / "history.json").read_text())
    finetune_history = json.loads((ns["RUNS_DIR"] / "debug-ft" / "history.json").read_text())
    assert finetune_history["train"][0][2] < pretrain_history["train"][0][2] - 2   # não começou do zero


def test_checkpoint_of_another_config_is_refused(trained):
    base, _, _ = trained
    ns = make_ns(base["DRIVE"], preset=dict(n_embd=32))
    load_code(ns)
    with pytest.raises(RuntimeError, match="outra configuração"):
        pretrain(ns)


@pytest.mark.parametrize("loops", [dict(loop_start=1, loop_end=3, n_loops=2), dict(loop_start=0, loop_end=0, n_loops=1)])
def test_model_contract(tmp_path, loops):
    ns = make_ns(tmp_path / "drive", preset=loops)
    exec_cell(ns, "model")
    GPT, GPTConfig = ns["GPT"], ns["GPTConfig"]
    torch.manual_seed(0)
    model = GPT(GPTConfig(**ns["MODEL_CFG"]))
    vocab, T = ns["VOCAB_SIZE"], 64
    idx = torch.randint(0, vocab, (2, T))

    targets = torch.randint(0, vocab, (2, T))

    assert model(idx).shape == (2, T, vocab)
    assert model(idx, last_only=True).shape == (2, 1, vocab)
    assert model(idx, targets).item() == pytest.approx(math.log(vocab), abs=1e-3)
    assert model.effective_depth == (6 if loops["n_loops"] == 2 else 4)
    assert sum(p.numel() for p in model.parameters()) == 2 * vocab * 64 + 4 * 12 * 64 * 64

    # No início os blocos são identidade e a cabeça de saída é zero; dá pesos a eles para o teste ter efeito.
    for block in model.blocks:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.2)
        torch.nn.init.normal_(block.mlp.c_proj.weight, std=0.2)
    torch.nn.init.normal_(model.lm_head.weight, std=0.05)

    # Causalidade: mudar o token t não altera as saídas antes de t, e altera as de t em diante.
    t = 40
    changed = idx.clone()
    changed[:, t] = (changed[:, t] + 1) % vocab
    with torch.no_grad():
        a, b = model(idx), model(changed)
    assert (a[:, :t] - b[:, :t]).abs().max().item() < 1e-4
    assert (a[:, t:] - b[:, t:]).abs().max().item() > 1e-3

    # Posição importa (RoPE): trocar dois tokens anteriores de lugar muda a previsão do último.
    swapped = idx.clone()
    swapped[:, 3], swapped[:, 30] = idx[:, 30], idx[:, 3]
    with torch.no_grad():
        assert (model(swapped)[:, -1] - a[:, -1]).abs().max().item() > 1e-4

    # Todos os parâmetros recebem gradiente, inclusive os dos blocos repetidos.
    model(idx, targets).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0, name

    # Salvar e carregar os pesos reproduz as mesmas saídas.
    other = GPT(GPTConfig(**ns["MODEL_CFG"]))
    other.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.equal(other(idx), model(idx))


@pytest.mark.parametrize("n_embd,n_head", [(384, 6), (768, 12), (1024, 16)])
def test_initial_loss_is_uniform_at_real_widths(tmp_path, n_embd, n_head):
    # Regressão: com embeddings amarrados o modelo nascia prevendo "repete o token atual" (loss ~15 em n_embd=768).
    ns = make_ns(tmp_path / "drive", preset=dict(n_layer=1, n_head=n_head, n_embd=n_embd,
                                                 loop_start=0, loop_end=0, n_loops=1))
    exec_cell(ns, "model")
    torch.manual_seed(0)
    model = ns["GPT"](ns["GPTConfig"](**ns["MODEL_CFG"]))
    idx = torch.randint(0, ns["VOCAB_SIZE"], (2, 16))
    with torch.no_grad():
        assert model(idx, idx).item() == pytest.approx(math.log(ns["VOCAB_SIZE"]), abs=1e-3)
        assert model(idx, torch.roll(idx, 1, dims=1)).item() == pytest.approx(math.log(ns["VOCAB_SIZE"]), abs=1e-3)


def test_muon_orthogonalizes_and_restores_state(tmp_path):
    ns = make_ns(tmp_path / "drive")
    load_code(ns)
    orth = ns["zeropower_newtonschulz5"]
    torch.manual_seed(0)
    for shape in ((256, 64), (64, 256)):
        out = orth(torch.randn(*shape))
        assert out.shape == shape
        s = torch.linalg.svdvals(out)
        assert 0.5 < s.min().item() and s.max().item() < 1.3, (shape, s.min().item(), s.max().item())
    assert torch.linalg.svdvals(orth(torch.randn(64, 64))).max().item() < 1.3

    w = torch.nn.Parameter(torch.randn(256, 64))
    opt = ns["Muon"]([w], lr=0.02, momentum=0.95)
    before = w.detach().clone()
    (w ** 2).sum().backward()
    opt.step()
    delta = w.detach() - before
    assert 0.1 < torch.linalg.matrix_norm(delta, ord=2).item() / (0.02 * 2) < 1.3   # passo ~ lr * sqrt(256/64)

    w2 = torch.nn.Parameter(w.detach().clone())
    opt2 = ns["Muon"]([w2], lr=0.02, momentum=0.95)
    opt2.load_state_dict(opt.state_dict())
    assert torch.equal(opt2.state[w2]["momentum_buffer"], opt.state[w]["momentum_buffer"])


def test_lr_schedule(tmp_path):
    ns = make_ns(tmp_path / "drive")
    load_code(ns)
    mult = ns["lr_multiplier"]
    values = [mult(s, 1000, 200) for s in range(1000)]
    assert values[0] == pytest.approx(1 / 200) and values[199] == pytest.approx(1.0)
    assert all(v == 1.0 for v in values[200:500])
    assert all(a >= b for a, b in zip(values[500:], values[501:]))
    assert values[-1] == pytest.approx(ns["FINAL_LR_FRAC"], abs=0.01)
    assert mult(0, 100, 0) == 1.0


def test_generation_and_chat_helpers(trained):
    ns, _, model = trained
    exec_cell(ns, "chat_finetune")       # CHAT_FINETUNE desligado: só define as funções
    text = ns["sample_text"](model, "The", 20)
    assert isinstance(text, str) and text.startswith("The")
    messages = [{"role": "user", "content": " Hi "}, {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Bye"}]
    assert ns["format_chat"](messages) == "User: Hi\n\nAssistant: Hello\n\nUser: Bye"
    reply = ns["chat_reply"](model, messages, max_new_tokens=20)
    assert isinstance(reply, str) and "\n\nUser:" not in reply
