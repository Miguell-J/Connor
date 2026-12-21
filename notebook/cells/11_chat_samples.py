# ============================================================
# 11) TESTE RÁPIDO DO MODELO DE CHAT
# ============================================================
if chat_model is not None:
    for _q in ("Hi! Who are you?", "Explain what photosynthesis is in two sentences.", "Give me three tips to sleep better."):
        print(f"User: {_q}\nAssistant: {chat_reply(chat_model, [{'role': 'user', 'content': _q}])}")
        print("-" * 100)
else:
    print("Sem modelo de chat nesta sessão.")
