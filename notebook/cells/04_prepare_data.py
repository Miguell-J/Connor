# ============================================================
# 4) PREPARA OS DADOS DE PRÉ-TREINO (FineWeb-Edu)
# ============================================================
# Pula sozinho se o Drive já tem tokens suficientes para o orçamento desta execução.
PRETRAIN_MANIFEST = prepare_dataset(
    HF_REPO, HF_SUBSET, DATA_DIR, LOCAL_DATA, target_tokens=TOTAL,
    to_texts=lambda batch: batch.column(0).to_pylist(), columns=["text"], val_tokens=VAL_TOKENS)
print(f"Shards de treino: {len(train_shards(PRETRAIN_MANIFEST))} | "
      f"tokens: {manifest_tokens(PRETRAIN_MANIFEST) / 1e9:.2f} B | validação: {PRETRAIN_MANIFEST['val']['tokens'] / 1e6:.1f} M")
