## Modelo

Transformer decoder com as escolhas que mais rendem por computação nessa escala: RoPE, RMSNorm sem parâmetros, QK-norm, MLP com ReLU², sem bias e embeddings amarrados.

**Profundidade recorrente:** os blocos entre `loop_start` e `loop_end` podem ser repetidos `n_loops` vezes com os mesmos pesos. É a ideia do HRM aplicada a um modelo de linguagem: mais passadas de computação com menos parâmetros.
