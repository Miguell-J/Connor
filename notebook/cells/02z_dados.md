## Dados

Os textos são baixados do Hugging Face arquivo por arquivo, tokenizados e gravados no Drive em shards de 100M de tokens. Cada arquivo concluído é registrado em `manifest.json`: se a sessão cair, a preparação continua do arquivo seguinte. Durante o treino os shards são copiados do Drive para o disco local conforme são usados.
