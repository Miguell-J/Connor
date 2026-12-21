# ============================================================
# 7) PRÉ-TREINO (retoma sozinho do último checkpoint no Drive)
# ============================================================
PRETRAIN_STATUS, model = None, None
if CAN_TRAIN:
    PRETRAIN_STATUS, model = train_run(RUN, MODEL_CFG, DATA_DIR, LOCAL_DATA,
                                       total_tokens=TOTAL, tokens_per_step=CFG["tokens_per_step"])
else:
    print("Treino pulado: este runtime não tem GPU. Os dados já estão no Drive; troque para T4, L4 ou A100 "
          "e rode tudo de novo.")
