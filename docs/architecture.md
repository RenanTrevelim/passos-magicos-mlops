# Arquitetura

Este documento descreve como os dados, o modelo e os processos se conectam, do arquivo Excel até a previsão em produção e o monitoramento.

---

## 1. Visão geral

```mermaid
flowchart TD
    A[Excel PEDE 2022-2025<br/>Volume raw] --> B[BRONZE<br/>1 tabela por ano, tudo como texto]
    B --> C[SILVER<br/>padronizado, limpo, sem nome do aluno]
    C --> Q[qualidade_dados<br/>verificações]
    C --> G[GOLD · alunos_features<br/>pares t → t+1 com alvo]
    C --> P[alunos_producao_2025<br/>features sem alvo]

    G --> N3[Notebook 03<br/>comparação de modelos]
    N3 --> E1[(MLflow<br/>passos_magicos_comparacao)]

    G --> T[src/train.py<br/>treino + baseline + quality gate]
    T --> E2[(MLflow<br/>passos_magicos_treino)]
    T -- passou --> CH[Unity Catalog<br/>@challenger]
    CH -- src/promote.py<br/>aprovação manual --> CP[Unity Catalog<br/>@champion]

    CP --> API[Endpoint<br/>passos-magicos-risco-quartzo]
    API --> INF[src/inference.py<br/>cliente]

    CP --> PR[src/predict.py]
    P --> PR
    PR --> TP[(tabela previsoes)]

    G --> M[src/monitor.py<br/>PSI]
    P --> M
    M --> TM[(tabela monitoramento_drift)]
```

---

## 2. Camadas de dados (Unity Catalog: `workspace.passos_magicos`)

| Camada | Tabela | Conteúdo |
|---|---|---|
| Arquivo | Volume `raw` | `BASE DE DADOS PEDE - DATATHON.xlsx` (abas PEDE2022 a PEDE2025) e o dicionário de dados |
| Bronze | `alunos_bronze_2022` … `_2025` | cópia fiel de cada aba, com todas as colunas como texto; só os nomes das colunas são ajustados |
| Silver | `alunos_silver` | os 4 anos padronizados e empilhados, sem o nome do aluno |
| Qualidade | `qualidade_dados` | resultado das verificações por ano |
| Gold | `alunos_features` | 1.248 pares *t → t+1* (2022→2023 e 2023→2024), com 14 features e o alvo |
| Produção | `alunos_producao_2025` | 1.062 alunos de 2025, com as mesmas features e sem alvo |
| Saída | `previsoes` | probabilidade e sinal de risco por aluno, com a versão do modelo e a data (histórico) |
| Saída | `monitoramento_drift` | PSI por feature e cenário, com a data (histórico) |

### Tratamentos na camada silver

| Problema encontrado | Tratamento |
|---|---|
| Nomes de colunas diferentes por ano (`INDE 22` / `INDE 2023`, `Defas` / `Defasagem`) | mapa de colunas por ano |
| Gênero `Menina` / `Feminino` e `Menino` / `Masculino` | padronizado |
| Pedra `Agata` / `Ágata` e o texto `INCLUIR` | padronizado; `INCLUIR` vira vazio |
| Idade de 2023 lida como data do Excel (`1900-01-08` = 8 anos) | convertida para número |
| Fase em formatos diferentes (`7`, `FASE 7`, `7E`, `ALFA`) | extraído o número (`ALFA` = 0) |
| **Reestruturação das fases em 2025** (uma fase por ano escolar) | convertida para a régua antiga (uma fase a cada dois anos), e a defasagem recalculada |
| Indicadores um pouco acima de 10 (`10,002`) | limitados à escala oficial 0–10 |
| Nome do aluno | removido |

---

## 3. Modelo

| Item | Valor |
|---|---|
| Algoritmo | Regressão Logística (`C = 0,01`, `class_weight = "balanced"`) |
| Pré-processamento | `SimpleImputer` (mediana) + `StandardScaler`, dentro do mesmo `Pipeline` |
| Features | `inde`, `ian`, `ida`, `ieg`, `iaa`, `ips`, `ipv`, `defasagem`, `idade`, `fase_num`, `anos_no_programa`, `pedra_ano_anterior_num`, `tem_historico`, `instituicao_publica` |
| Saída | probabilidade de estar na Pedra Quartzo no ano seguinte |
| Limiar de uso | 0,40 |
| Registro | `workspace.passos_magicos.modelo_risco_quartzo` (Unity Catalog) |

### Separação dos dados

Os dois pares de anos foram unidos (1.248 registros, 814 alunos, 126 casos positivos) e separados **por aluno** (pelo RA), para que o mesmo aluno nunca apareça em dois conjuntos:

| Conjunto | Registros | Casos positivos | Uso |
|---|---|---|---|
| Treino | 745 | 76 | ajuste dos modelos (notebook 03) |
| Validação | 248 | 24 | escolha do modelo e do limiar (notebook 03) |
| Teste | 255 | 26 | avaliação final e quality gate (`src/train.py`) |

O `src/train.py` treina o modelo final com **treino + validação** (993 registros) e avalia **uma única vez** no teste.

---

## 4. Ciclo de vida do modelo

```
src/train.py ──► avalia no teste ──► quality gate
                                        │
                        ┌───────────────┴───────────────┐
                    reprovado                        aprovado
                        │                               │
           só o registro no MLflow          nova versão no Unity Catalog
                                                  + apelido @challenger
                                                        │
                                            src/promote.py (pessoa decide)
                                                        │
                                              apelido @champion
                                         (endpoint e predict.py usam este)
```

- **`@challenger`:** a versão mais recente que passou no quality gate.
- **`@champion`:** a versão em produção. Só muda pelo `src/promote.py`, que também confere se a versão foi aprovada no gate.
- **Rollback:** no `src/promote.py`, `VERSAO_PARA_PROMOVER = <número>` devolve uma versão antiga a `@champion`.
- O código de produção pede sempre `models:/...@champion`, sem número de versão. Trocar o modelo não exige mudar código.

---

## 5. Servindo o modelo

### API (tempo real)

| Item | Valor |
|---|---|
| Endpoint | `passos-magicos-risco-quartzo` (Databricks Model Serving) |
| Recurso | CPU Small, com *scale to zero* |
| Entrada | JSON `dataframe_records` com as 14 features |
| Saída | `[chance de não cair, chance de cair]` por aluno |
| Autenticação | token de acesso do Databricks |
| Validação | *signature* do MLflow: colunas obrigatórias e tipos numéricos |

Exemplo de requisição:

```json
{
  "dataframe_records": [
    {"inde": 5.6, "ian": 5.0, "ida": 3.8, "ieg": 6.0, "iaa": 7.0, "ips": 5.0, "ipv": 5.2,
     "defasagem": -2, "idade": 15, "fase_num": 3, "anos_no_programa": 3,
     "pedra_ano_anterior_num": 1, "tem_historico": 1, "instituicao_publica": 1}
  ]
}
```

Resposta: `{"predictions": [[0.062, 0.938]]}` → 93,8% de chance de cair → sinalizado (≥ 0,40).

| Teste de entrada (`src/inference.py`) | Resultado |
|---|---|
| Alunos válidos | 93,8% (sinalizado) e 9,2% (não sinalizado) |
| Coluna `inde` faltando | recusado: `Model is missing inputs ['inde']` |
| `inde = "abc"` | recusado: `Failed to convert column inde to type 'float64'` |
| JSON mal formado | recusado: `Invalid input` |

A coluna `pedra_ano_anterior_num` é **opcional**: alunos novos não têm Pedra do ano anterior, e o modelo preenche o vazio com a mediana.

### Lote

O `src/predict.py` carrega o `@champion`, prevê todos os alunos de `alunos_producao_2025` e **acrescenta** (`append`) o resultado à tabela `previsoes`, com `versao_modelo` e `data_previsao` em cada linha. Isso garante rastreabilidade: para qualquer previsão, sabe-se qual modelo a fez e quando.

---

## 6. Orquestração

Job **`passos_magicos_pipeline`** (definição em `jobs/passos_magicos_pipeline.yml`):

```
dados ──► train ──► predict ──► monitor
```

| Tarefa | Tipo | O que faz |
|---|---|---|
| `dados` | notebook | `01_data_quality_and_features`: recria bronze, silver e gold |
| `train` | script | `src/train.py`: treina, aplica o gate e registra o `@challenger` |
| `predict` | script | `src/predict.py`: previsões com o `@champion` |
| `monitor` | script | `src/monitor.py`: PSI real e simulado |

- **Gatilho:** chegada de arquivo em `/Volumes/workspace/passos_magicos/raw/`. Quando a ONG publicar uma base nova, o pipeline roda sozinho.
- **Dependências:** cada tarefa só começa se a anterior terminar sem erro.
- **Fora do Job, de propósito:** `src/promote.py`. Colocar um modelo em produção é uma decisão humana.

---

## 7. Integração contínua

Workflow `.github/workflows/ci.yml`: a cada push na `main`, o GitHub Actions instala as dependências e roda `pytest`.

| Teste | O que protege |
|---|---|
| Separação não coloca o mesmo aluno no treino e no teste | vazamento de dados |
| Separação não perde linhas | integridade |
| Separação deixa ~20% dos alunos no teste | proporção |
| PSI ≈ 0 com dados iguais | alarme falso |
| PSI > 0,25 quando as notas caem | detecção de drift |
| PSI com colunas 0/1 | caso das variáveis binárias |
| API recusa entrada inválida | proteção do endpoint (roda só com acesso ao Databricks) |

Os testes usam dados falsos: não dependem do Databricks nem dos dados reais dos alunos. O CI já pegou um problema real: a separação quebrava em versões novas do pandas, algo que não aparecia no Databricks.

---

## 8. Segurança

- Nenhum token, senha ou chave no código ou no Git. Dentro do Databricks, a autenticação é automática.
- Os dados dos alunos ficam só no Unity Catalog. O `.gitignore` bloqueia arquivos de dados, `.env`, `mlruns` e modelos serializados.
- O nome do aluno é removido na silver; o RA é pseudonimizado.