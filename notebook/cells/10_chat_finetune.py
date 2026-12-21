# ============================================================
# 10) FASE DE CHAT: fine-tuning em conversas (só roda depois do pré-treino concluído)
# ============================================================
CHAT_REPO, CHAT_SUBSET = "HuggingFaceTB/smoltalk", "data/all"
CHAT_VAL_TOKENS = 2_000_000
CHAT_STOP = ("\n\nUser:", "\n\nSystem:")
_ROLES = {"system": "System", "user": "User", "assistant": "Assistant"}


def format_chat(messages):
    # Conversa em texto puro: "User: ...\n\nAssistant: ...". Não precisa de tokens especiais novos.
    return "\n\n".join(f"{_ROLES.get(m['role'], 'User')}: {(m['content'] or '').strip()}" for m in messages)


def chat_reply(chat_model, messages, max_new_tokens=256, temperature=0.7, top_k=50):
    prompt = format_chat(messages) + "\n\nAssistant:"
    tokens = [EOT] + ENC.encode_ordinary(prompt)
    return generate(chat_model, tokens, max_new_tokens, temperature, top_k, stop_strings=CHAT_STOP).strip()


CHAT_STATUS, chat_model = None, None
if CHAT_FINETUNE and CAN_TRAIN and PRETRAIN_STATUS == "done":
    prepare_dataset(CHAT_REPO, CHAT_SUBSET, CHAT_DIR, LOCAL_CHAT, target_tokens=CHAT_TOKENS,
                    to_texts=lambda batch: [format_chat(m) for m in batch.column(0).to_pylist()],
                    columns=["messages"], val_tokens=CHAT_VAL_TOKENS, name_filter="train-")
    model = None                                   # libera a VRAM do modelo de pré-treino
    gc.collect()
    if HAS_GPU:
        torch.cuda.empty_cache()
    CHAT_STATUS, chat_model = train_run(f"{RUN}-chat", MODEL_CFG, CHAT_DIR, LOCAL_CHAT,
                                        total_tokens=CHAT_TOKENS, tokens_per_step=CFG["tokens_per_step"],
                                        lr_scale=0.5, warmup_steps=50,
                                        init_weights=RUNS_DIR / RUN / "model_final.pt")
elif CHAT_FINETUNE:
    print("Fase de chat pulada: o pré-treino ainda não terminou.")
else:
    print("Fase de chat desligada para este preset (CHAT_FINETUNE).")
