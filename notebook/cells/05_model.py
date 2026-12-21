# ============================================================
# 5) MODELO: transformer decoder com RoPE, RMSNorm, QK-norm e profundidade recorrente opcional
# ============================================================
from dataclasses import dataclass
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 12      # blocos com pesos próprios
    n_head: int = 12
    n_embd: int = 768
    loop_start: int = 0    # blocos [loop_start, loop_end) são repetidos n_loops vezes
    loop_end: int = 0
    n_loops: int = 1


def rms_norm(x, eps=1e-6):
    # RMSNorm sem parâmetros, calculado em float32 para não estourar em fp16.
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def apply_rotary(x, cos, sin):
    # x: (B, n_head, T, head_dim). Gira pares de dimensões conforme a posição (RoPE).
    d = x.shape[-1] // 2
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x2 * cos - x1 * sin], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0 and (cfg.n_embd // cfg.n_head) % 2 == 0
        self.n_head, self.head_dim = cfg.n_head, cfg.n_embd // cfg.n_head
        # q, k e v separados: o Muon ortogonaliza cada matriz por conta própria
        self.c_q = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_k = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_v = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = rms_norm(q), rms_norm(k)                           # QK-norm
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # flash attention
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())          # ReLU ao quadrado


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn, self.mlp = CausalSelfAttention(cfg), MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(rms_norm(x), cos, sin)
        return x + self.mlp(rms_norm(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert 0 <= cfg.loop_start <= cfg.loop_end <= cfg.n_layer and cfg.n_loops >= 1
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        # Entrada e saída com tabelas separadas. Amarradas, e com os blocos começando como identidade,
        # o modelo nasceria prevendo "repete o token atual" (loss inicial ~15 em vez de ~10.8 com n_embd=768).
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        head_dim = cfg.n_embd // cfg.n_head
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(cfg.block_size).float(), inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None], persistent=False)

        nn.init.normal_(self.wte.weight, mean=0.0, std=1.0)
        nn.init.zeros_(self.lm_head.weight)                         # loss inicial = ln(vocab), sem viés nenhum
        bound = 3 ** 0.5 * cfg.n_embd ** -0.5
        for block in self.blocks:
            for lin in (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.mlp.c_fc):
                nn.init.uniform_(lin.weight, -bound, bound)
            nn.init.zeros_(block.attn.c_proj.weight)                # cada bloco começa como identidade
            nn.init.zeros_(block.mlp.c_proj.weight)

    @property
    def effective_depth(self):
        c = self.cfg
        return c.n_layer + (c.n_loops - 1) * (c.loop_end - c.loop_start)

    def forward(self, idx, targets=None, last_only=False):
        c = self.cfg
        T = idx.shape[1]
        cos, sin = self.cos[:, :, :T], self.sin[:, :, :T]
        x = rms_norm(self.wte(idx))
        for block in self.blocks[:c.loop_start]:
            x = block(x, cos, sin)
        for _ in range(c.n_loops if c.loop_end > c.loop_start else 0):
            for block in self.blocks[c.loop_start:c.loop_end]:      # mesmos pesos a cada volta
                x = block(x, cos, sin)
        for block in self.blocks[c.loop_end:]:
            x = block(x, cos, sin)
        x = rms_norm(x)
        if targets is None:
            return self.lm_head(x[:, -1:] if last_only else x)
        logits = self.lm_head(x)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)


@torch.no_grad()
def generate(model, tokens, max_new_tokens=200, temperature=0.8, top_k=50, stop_strings=()):
    # Gera texto a partir de uma lista de tokens. Para em EOT ou quando aparece um dos stop_strings.
    x = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
    out = []
    for _ in range(max_new_tokens):
        with autocast():
            logits = model(x[:, -model.cfg.block_size:], last_only=True)
        logits = logits[0, -1].float() / max(temperature, 1e-6)
        if top_k:
            kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
            logits[logits < kth] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        if nxt.item() == EOT:
            break
        out.append(nxt.item())
        x = torch.cat([x, nxt.view(1, 1)], dim=1)
        if stop_strings:
            text = ENC.decode(out)
            cut = min((text.find(s) for s in stop_strings if s in text), default=-1)
            if cut >= 0:
                return text[:cut]
    return ENC.decode(out)


def sample_text(model, prompt, max_new_tokens=200, **kw):
    return prompt + generate(model, [EOT] + ENC.encode_ordinary(prompt), max_new_tokens, **kw)


_m = GPT(GPTConfig(**MODEL_CFG))
print(f"Modelo '{PRESET}': {sum(p.numel() for p in _m.parameters()) / 1e6:.1f} M de parâmetros "
      f"({sum(p.numel() for p in _m.blocks.parameters()) / 1e6:.1f} M nos blocos) | "
      f"{MODEL_CFG['n_layer']} blocos próprios, {_m.effective_depth} camadas efetivas | contexto {BLOCK_SIZE}")
del _m
