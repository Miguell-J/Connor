# ============================================================
# 1) CONFIGURAÇÃO  (a única célula que você precisa editar)
# ============================================================
PRESET = "tiny"            # "tiny" | "tiny-loop" | "base" | "medium"
RUN_NAME = None            # None = usa o nome do preset. Mude para ter execuções separadas do mesmo preset.
DRIVE_ROOT = "/content/drive/MyDrive/connor"   # tudo que precisa sobreviver à sessão fica aqui

# --- Orçamento ---
TOTAL_TOKENS = None        # None = padrão do preset (veja PRESETS). Ex.: 8e9
CU_PER_HOUR = None         # taxa da GPU atual em "Ver recursos" (ex.: 5.4). Serve só para estimar o custo.
MAX_CU_THIS_SESSION = None # para e salva depois de gastar isso nesta sessão (precisa de CU_PER_HOUR)
MAX_SESSION_HOURS = 23.0   # para e salva antes do limite de sessão do Colab
AUTO_SHUTDOWN = True       # desliga o runtime ao terminar ou pausar, para não gastar CU parado

# --- Checkpoint, log e avaliação ---
CKPT_EVERY_MIN = 20        # intervalo entre checkpoints no Drive
LOG_EVERY = 25             # passos entre linhas de log
EVAL_EVERY = 250           # passos entre avaliações (val loss + amostra de texto)
SAMPLE_PROMPT = "The most important thing about science is"

# --- Fase de chat (fine-tuning em conversas) ---
CHAT_FINETUNE = None       # None = só para "base" e "medium". True/False para forçar.
CHAT_TOKENS = 2e8          # tokens de conversa usados no fine-tuning (1 passada)
INTERACTIVE_CHAT = False   # True = a última célula abre um chat por input()

# --- Dados de pré-treino ---
HF_REPO = "HuggingFaceFW/fineweb-edu"
HF_SUBSET = "sample/10BT"  # ~10B tokens. Para o "medium" completo use "sample/100BT".

# --- Avançado ---
MICRO_BS = None            # None = escolhe sozinho conforme a VRAM
USE_COMPILE = True         # torch.compile (1 a 2 min de compilação no início, depois mais rápido)
ALLOW_CPU = False          # só para depuração
SEED = 1337
BLOCK_SIZE = 1024          # contexto em tokens
VOCAB_SIZE = 50257         # BPE do GPT-2 (tiktoken)

# Taxas de aprendizado (valores usados em treinos com Muon do tipo nanoGPT speedrun / nanochat)
MUON_LR = 0.02             # matrizes dos blocos
EMB_LR = 0.2               # tabela de embeddings de entrada (AdamW), escalada por (n_embd/768)^-0.5
HEAD_LR = 0.004            # cabeça de saída (AdamW), escalada por (n_embd/768)^-0.5
WARMUP_STEPS = 200
DECAY_START = 0.5          # fração do treino em que a taxa começa a cair
FINAL_LR_FRAC = 0.05       # taxa final como fração da inicial

# n_layer = blocos com pesos próprios. Os blocos [loop_start, loop_end) são repetidos n_loops vezes
# (profundidade recorrente). n_loops=1 é um transformer comum.
# Parâmetros = blocos + duas tabelas de vocabulário (entrada e saída), que não custam computação extra.
PRESETS = {
    # 14M nos blocos (53M no total), 8 camadas efetivas
    "tiny":      dict(n_layer=8,  n_head=6,  n_embd=384,  loop_start=0, loop_end=0, n_loops=1,
                      tokens_per_step=131072, total_tokens=5e8),
    # 7M nos blocos (46M no total), mesma computação do "tiny": 1 + (2 blocos x 3 voltas) + 1 = 8 camadas efetivas
    "tiny-loop": dict(n_layer=4,  n_head=6,  n_embd=384,  loop_start=1, loop_end=3, n_loops=3,
                      tokens_per_step=131072, total_tokens=5e8),
    # 85M nos blocos (162M no total), mesma computação por token do GPT-2 small
    "base":      dict(n_layer=12, n_head=12, n_embd=768,  loop_start=0, loop_end=0, n_loops=1,
                      tokens_per_step=262144, total_tokens=8e9),
    # 302M nos blocos (405M no total), mesma computação por token do GPT-2 medium
    "medium":    dict(n_layer=24, n_head=16, n_embd=1024, loop_start=0, loop_end=0, n_loops=1,
                      tokens_per_step=524288, total_tokens=2e10),
}
