# Connor: LLM do zero no Colab

Treina um modelo de linguagem do zero (transformer decoder, tokenizer BPE do GPT-2, dados FineWeb-Edu) e depois faz um fine-tuning curto para conversa. Tudo que importa fica no Google Drive, então o treino continua de onde parou em qualquer sessão e em qualquer GPU.

## Como usar

1. **Teste barato na T4.** Deixe `PRESET = "tiny"` e use *Ambiente de execução > Executar tudo*. Ele tokeniza um pedaço dos dados, treina um modelo de ~33M e mostra as curvas.
2. **Experimento de profundidade recorrente.** Troque para `PRESET = "tiny-loop"` e execute tudo de novo. O gráfico da seção 8 compara as duas execuções com a mesma computação.
3. **Modelo principal.** Troque para `PRESET = "base"` (~124M).
   - Primeiro rode em um runtime **só com CPU**: sem GPU o notebook apenas tokeniza os dados no Drive (custa uma fração da GPU) e desliga.
   - Depois troque para **A100 ou L4** e execute tudo. Anote a taxa de CU por hora em *Ver recursos* e preencha `CU_PER_HOUR` para ver o custo estimado no log.
4. **Sessão caiu ou acabou?** Abra o notebook e execute tudo de novo. Ele retoma do último checkpoint (no máximo `CKPT_EVERY_MIN` minutos perdidos).

| Preset | Parâmetros | Tokens de treino | Para que serve |
|---|---|---|---|
| `tiny` | ~33M | 0,5 B | validar o pipeline na T4 |
| `tiny-loop` | ~26M | 0,5 B | mesma computação do `tiny`, com blocos repetidos |
| `base` | ~124M | 8 B | modelo principal |
| `medium` | ~353M | 20 B | vários meses de CUs |

Com `AUTO_SHUTDOWN = True` o runtime é desligado ao terminar ou pausar. Para explorar o modelo à mão depois do treino, use `AUTO_SHUTDOWN = False`.

Este notebook é gerado a partir de `notebook/cells/` no repositório. Para mudar o código de forma permanente, edite lá e rode `python tools/build_notebook.py`.
