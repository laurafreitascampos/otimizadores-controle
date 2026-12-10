# Registro de decisões

Uma linha por decisão que alguém (inclusive eu daqui a seis meses) poderia
perguntar "por que foi assim?". Acrescente no fim; não apague as antigas,
marque como substituídas.

| Data | Decisão | Motivo |
|---|---|---|
| 12/10/2026 | Repositório novo (`otimizadores-controle`) em vez de continuar o do Lab de IA | O Lab de IA fica congelado como registro do trabalho entregue; aqui o código vira pacote (`optctrl`) com registros e configs. Detalhes em [`migracao.md`](migracao.md) |
| 12/10/2026 | `SGD_PID_Classic` renomeado para `SGD_PID_Paper` (alias mantido) | O nome antigo era enganoso: a forma "clássica" é a Eq. (10) do artigo de An et al.; a forma separada é a do código de referência |
| 12/10/2026 | CIFAR-10 não foi migrado do código NumPy | Será refeito em PyTorch com DataLoader; o NumPy fica só como referência pedagógica em `reference/numpy/` |
| 12/10/2026 | Sintonização só na validação; teste intocado até a avaliação final | Comparação justa entre otimizadores (protocolo herdado do Lab de IA). Replicações de artigos que reportam no teste usam `eval_on: test`, documentado no config |
| 12/10/2026 | Cada `results.json` grava o commit do git, se havia alterações não commitadas e o ambiente | Saber exatamente qual código gerou cada número do relatório |
| 13/10/2026 | Figuras e tabelas do relatório geradas por script (`scripts/report_assets.py`) | Nada é digitado a partir de gráficos; o que falta rodar aparece como "Pendente" no PDF |
| 09/12/2026 | Tag `v1.0-pfc1` no commit `ed06455` | Marca o estado do código entregue no PFC I |
| 09/12/2026 | `pfc-relatorio-repo.zip` removido da raiz e `*.zip` no `.gitignore` | O zip era cópia do que já estava versionado; arquivos binários grandes não vão para o git |
| 10/12/2026 | Ambiente com `venv` (não conda) | Basta instalar o PyTorch com CUDA pelo seletor do site e depois `pip install -e`; conda não acrescenta nada aqui |
| 10/12/2026 | Licença MIT e `CITATION.cff` | Permite reúso com atribuição e faz o GitHub mostrar o botão "Cite this repository" |
| 10/12/2026 | Pendências viram issues no GitHub (rótulos `pfc2`, `ideia-orientador`, `organizacao`); os ⬜ dos .md apontam para elas | Dá para fechar cada pendência com o commit (`fecha #N`) e ver tudo numa lista só. Reuniões com o orientador não viram issue: dependem da agenda dele |
