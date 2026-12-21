# Connor

Um modelo de linguagem treinado do zero no Google Colab, com retomada automática pelo Google Drive.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Miguell-J/Connor/blob/main/connor.ipynb)
[![CI](https://github.com/Miguell-J/Connor/actions/workflows/ci.yml/badge.svg)](https://github.com/Miguell-J/Connor/actions/workflows/ci.yml)

O notebook [`connor.ipynb`](connor.ipynb) faz o ciclo completo: tokeniza os dados, pré-treina um transformer decoder, mostra as curvas de loss, gera amostras e faz um fine-tuning curto para conversa. Checkpoints, dados tokenizados e histórico ficam no Drive, então o treino não depende da duração de uma sessão nem de qual GPU o Colab entregou.

## Começando

1. Abra o notebook pelo botão acima e escolha um runtime com GPU T4.
2. Deixe `PRESET = "tiny"` na primeira célula e use **Ambiente de execução > Executar tudo**. Esse teste treina um modelo pequeno e valida o pipeline inteiro gastando poucas unidades de computação.
3. Para o modelo principal, troque para `PRESET = "base"`:
   - rode uma vez em runtime **só com CPU** para tokenizar os dados no Drive (sem GPU o notebook pula o treino e desliga);
   - depois troque para **A100 ou L4** e execute tudo.
4. Se a sessão cair ou terminar, abra o notebook e execute tudo de novo. Ele continua do último checkpoint.

Preencha `CU_PER_HOUR` com a taxa mostrada em **Ver recursos** para o log estimar o custo restante em unidades de computação.

## Presets

| Preset | Parâmetros nos blocos (total) | Tokens de treino | Para que serve |
|---|---|---|---|
| `tiny` | 14M (53M) | 0,5 B | validar o pipeline na T4 |
| `tiny-loop` | 7M (46M) | 0,5 B | mesma computação do `tiny`, com blocos repetidos |
| `base` | 85M (162M) | 8 B | modelo principal, com a computação por token do GPT-2 small |
| `medium` | 302M (405M) | 20 B | exige vários meses de unidades de computação |

O total inclui as duas tabelas de vocabulário (entrada e saída), que não custam computação extra.

O orçamento de tokens de cada preset pode ser mudado em `TOTAL_TOKENS`.

## Como funciona

**Dados.** [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (amostra de 10B de tokens), tokenizado com o BPE do GPT-2 em shards de 100M de tokens. A preparação é retomável arquivo por arquivo.

**Modelo.** Transformer decoder com RoPE, RMSNorm sem parâmetros, QK-norm, MLP com ReLU², sem bias e contexto de 1024 tokens. As tabelas de entrada e de saída são separadas, e a de saída começa em zero.

**Treino.** Otimizador Muon nas matrizes dos blocos e AdamW nas tabelas de entrada e de saída, precisão mista (bf16 na A100 e na L4, fp16 na T4), `torch.compile` e flash attention. O lote efetivo por passo é fixo: o micro-lote se ajusta à VRAM e o restante vira acumulação de gradiente, então trocar de GPU entre sessões não altera o treino.

**Retomada.** A cada `CKPT_EVERY_MIN` minutos o notebook grava modelo, otimizadores, posição exata nos dados e histórico em `runs/<execução>/` no Drive. O checkpoint anterior é mantido como reserva: se a sessão cair no meio de uma cópia, a retomada usa o anterior. Interrupções manuais e erros inesperados também salvam antes de parar.

**Chat.** Depois do pré-treino, um fine-tuning em [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) no formato `User: ... / Assistant: ...`. Roda por padrão nos presets `base` e `medium`.

## Experimento: profundidade recorrente

Os blocos entre `loop_start` e `loop_end` podem ser repetidos `n_loops` vezes com os mesmos pesos, a ideia do HRM aplicada a um modelo de linguagem. O preset `tiny-loop` tem 4 blocos próprios e 8 camadas efetivas: a mesma computação do `tiny` com metade dos parâmetros nos blocos.

Para comparar, rode `tiny` e depois `tiny-loop`. A seção de curvas do notebook mostra as duas execuções lado a lado, por tokens vistos e por horas de GPU.

## O que esperar

O modelo `base` treinado assim escreve texto fluente em inglês e sustenta conversas simples depois do fine-tuning. Ele erra fatos com frequência e fica muito abaixo de assistentes comerciais. O valor do projeto é ter o ciclo completo sob o seu controle e poder experimentar com ele.

## Estrutura do repositório

```
connor.ipynb              notebook gerado, é o que roda no Colab
notebook/cells/           código-fonte: um arquivo por célula (.py código, .md texto)
tools/build_notebook.py   gera o notebook a partir das células
tests/                    testes da camada de dados e do treino em CPU
.github/workflows/ci.yml  CI: notebook em dia + testes
```

## Desenvolvimento

O código-fonte são os arquivos em `notebook/cells/`. Depois de editar, regenere o notebook:

```bash
python tools/build_notebook.py
```

Para rodar os testes:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pytest
```

Os testes executam as mesmas células do notebook em CPU, com um modelo minúsculo e dados sintéticos. Eles cobrem a tokenização em shards, a leitura em lote, o treino de ponta a ponta, pausa, interrupção e retomada com pesos idênticos aos de um treino sem interrupção, recuperação de checkpoint corrompido, causalidade do modelo e o otimizador. A camada de dados também roda só com numpy: `python tests/test_data_layer.py`.

O CI roda em CPU. Os caminhos que só existem em GPU (precisão mista, `torch.compile` e escolha automática do micro-lote) são exercitados pela primeira vez no Colab, e é para isso que serve o preset `tiny`.

## Licença

MIT. Veja [LICENSE](LICENSE).
