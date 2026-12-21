# ============================================================
# 9) AMOSTRAS DE TEXTO DO MODELO PRÉ-TREINADO
# ============================================================
if model is not None:
    for _prompt in (SAMPLE_PROMPT, "Once upon a time,", "The capital of France is"):
        print(sample_text(model, _prompt, 120, temperature=0.8, top_k=50))
        print("-" * 100)
else:
    print("Sem modelo carregado nesta sessão.")
