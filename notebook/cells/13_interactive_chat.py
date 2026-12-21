# ============================================================
# 13) CHAT INTERATIVO (rode à mão, com AUTO_SHUTDOWN = False e INTERACTIVE_CHAT = True)
# ============================================================
if INTERACTIVE_CHAT:
    if chat_model is None:
        _final = RUNS_DIR / f"{RUN}-chat" / "model_final.pt"
        assert _final.exists(), "ainda não existe um modelo de chat treinado para esta execução"
        _w = torch.load(_final, map_location="cpu", weights_only=False)
        chat_model = GPT(GPTConfig(**_w["model_cfg"])).to(DEVICE)
        chat_model.load_state_dict(_w["model"])
        del _w
    _messages = []
    print("Digite 'sair' para encerrar ou 'novo' para começar outra conversa.")
    while True:
        _user = input("Você: ").strip()
        if _user.lower() == "sair":
            break
        if _user.lower() == "novo":
            _messages = []
            continue
        _messages.append({"role": "user", "content": _user})
        _answer = chat_reply(chat_model, _messages[-6:])
        _messages.append({"role": "assistant", "content": _answer})
        print(f"Modelo: {_answer}\n")
