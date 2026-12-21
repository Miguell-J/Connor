## Treino

- **Otimizador:** Muon nas matrizes dos blocos e AdamW nas tabelas de entrada e de saída.
- **Lote efetivo fixo:** cada passo usa sempre `tokens_per_step` tokens. O micro-lote se ajusta à VRAM e o resto vira acumulação de gradiente, então trocar de GPU entre sessões não muda o treino.
- **Checkpoint:** modelo, otimizadores, posição nos dados e histórico vão para `runs/<execução>/` no Drive a cada `CKPT_EVERY_MIN` minutos, sempre mantendo o checkpoint anterior como reserva.
- **Interromper à mão:** *Interromper execução* salva um checkpoint antes de parar. O mesmo acontece em erros inesperados.
- **Lixeira do Drive:** cada checkpoint novo pode mandar o anterior para a lixeira do Drive, que conta na cota até ser esvaziada. Em treinos longos, esvazie de vez em quando ou aumente `CKPT_EVERY_MIN`.
