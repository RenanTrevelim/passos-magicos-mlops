# Passos Mágicos · Risco de Pedra Quartzo

**Datathon Fase 5 · FIAP Pós Tech AI Scientist**

Pipeline de Machine Learning de ponta a ponta, construído no **Databricks** (Free Edition): dos dados brutos ao modelo em produção, com rastreamento no MLflow, quality gate, API, previsões em lote, monitoramento de drift, orquestração e CI.

> **Uso responsável:** a previsão é um **sinal de apoio** para a equipe pedagógica priorizar o acompanhamento. **Nunca** é um rótulo definitivo sobre o estudante, e nenhuma decisão sobre um aluno deve ser tomada só com base no modelo.

---

## 1. O problema

A Associação Passos Mágicos acompanha o desenvolvimento educacional de crianças e jovens pelo **INDE** (Índice de Desenvolvimento Educacional), que classifica cada aluno em uma **Pedra**: Quartzo, Ágata, Ametista ou Topázio. A **Pedra Quartzo** é a faixa de menor desempenho.

**Pergunta de negócio:** com os indicadores de um aluno no ano *t*, é possível identificar, com antecedência, quem estará na **Pedra Quartzo no ano *t+1***?

**Por que importa:** a equipe tem capacidade limitada de acompanhamento individual. Identificar cedo quem tem mais risco permite agir **antes** da queda, e não depois.

| Item | Definição |
|---|---|
| Unidade de análise | um aluno em um ano |
| Momento da previsão | fim do ano *t*, com os indicadores fechados |
| Alvo | `alvo = 1` se o aluno está na Pedra Quartzo no ano *t+1* |
| Features | 14 variáveis do ano *t* (indicadores, situação escolar, trajetória e contexto) |
| Prioridade | **encontrar** os alunos em risco (recall), aceitando alarmes falsos |

---

## 2. Resultado

Avaliação final no **conjunto de teste** (255 registros, 26 alunos que caíram para Quartzo), dados que não foram usados em nenhuma etapa de escolha do modelo:

| | Alunos sinalizados | Recall | ROC AUC |
|---|---|---|---|
| Baseline · regra `INDE < 6,5` | 37 | 0,538 | — |
| **Modelo · Regressão Logística** | 92 | **0,808** | **0,857** |

O modelo encontra **21 de cada 26** alunos que caem para Quartzo, contra 14 da regra simples.

**Quality gate (definido antes do teste): aprovado nos 4 critérios.**

| Critério | Regra |
|---|---|
| Recall | ≥ 0,70 |
| ROC AUC | ≥ 0,75 |
| Comparação com o baseline | Recall do modelo ≥ Recall da regra `INDE < 6,5` |
| Justiça | diferença de recall entre gêneros ≤ 0,15 |

Na validação, o modelo também encontrou **2× mais alunos em risco que a regra do INDE** e **2,5× mais que uma seleção aleatória** do mesmo número de alunos.

---

## 3. Arquitetura (resumo)

```
Excel (Volume raw)
   │
   ▼
BRONZE ──► SILVER ──► verificações de qualidade ──► GOLD (features + alvo)
                                                       │
                     ┌─────────────────────────────────┤
                     ▼                                 ▼
          03 · comparação de modelos           src/train.py (quality gate)
          (MLflow: 10 runs)                        │ passou
                                                       ▼
                                         Unity Catalog: @challenger
                                                       │ src/promote.py (aprovação manual)
                                                       ▼
                                         Unity Catalog: @champion
                                          │                    │
                                          ▼                    ▼
                                Endpoint (API REST)    src/predict.py (lote)
                                          │                    │
                                 src/inference.py        tabela previsoes
                                                               │
                                                     src/monitor.py (PSI)
```

**Orquestração:** o Job `passos_magicos_pipeline` roda `dados → train → predict → monitor` sempre que chega um arquivo novo no Volume `raw`.
**CI:** o GitHub Actions roda os testes automáticos a cada push na `main`.

Detalhes em [`docs/architecture.md`](docs/architecture.md).

---

## 4. Estrutura do repositório

```
passos-magicos-mlops/
├── notebooks/
│   ├── 01_data_quality_and_features   # bronze → silver → qualidade → gold
│   ├── 02_eda                         # análise exploratória
│   └── 03_comparando_modelos          # baselines, 6 modelos, ajuste, limiar, SHAP (MLflow)
├── src/
│   ├── train.py        # treino oficial + baseline + quality gate → @challenger
│   ├── promote.py      # @challenger → @champion (com rollback)
│   ├── inference.py    # cliente da API: entrada válida e inválida
│   ├── predict.py      # previsões em lote dos alunos de 2025
│   └── monitor.py      # monitoramento de drift (PSI): real + simulado
├── tests/
│   └── test_pipeline.py   # testes automáticos (separação sem vazamento, PSI, API)
├── jobs/
│   └── passos_magicos_pipeline.yml   # definição do Job (infraestrutura como código)
├── docs/
│   ├── architecture.md
│   ├── model_card.md
│   └── monitoring_plan.md
├── .github/workflows/ci.yml   # CI: pytest a cada push
├── data/                      # vazio no Git (dados dos alunos não são versionados)
├── requirements.txt
└── README.md
```

---

## 5. Como reproduzir

**Pré-requisitos:** Databricks (Free Edition ou superior), com o arquivo `BASE DE DADOS PEDE - DATATHON.xlsx` no Volume `/Volumes/workspace/passos_magicos/raw/`.

| Passo | O que rodar | Resultado |
|---|---|---|
| 1 | `notebooks/01_data_quality_and_features` → **Run all** | tabelas bronze, silver, `qualidade_dados`, `alunos_features` e `alunos_producao_2025` |
| 2 | `notebooks/02_eda` → **Run all** | análise exploratória |
| 3 | `notebooks/03_comparando_modelos` → **Run all** | comparação de modelos no experimento `passos_magicos_comparacao` |
| 4 | `src/train.py` → **Run** | modelo testado; se passar no gate, vira `@challenger` |
| 5 | `src/promote.py` → **Run** | `@challenger` promovido a `@champion` |
| 6 | **Serving** → endpoint `passos-magicos-risco-quartzo` servindo a versão `@champion` | API REST |
| 7 | `src/inference.py` → **Run** | testes da API (válido e inválido) |
| 8 | `src/predict.py` → **Run** | tabela `previsoes` |
| 9 | `src/monitor.py` → **Run** | tabela `monitoramento_drift` |

Os passos 1, 4, 8 e 9 também rodam juntos pelo Job (`jobs/passos_magicos_pipeline.yml`).

**Testes:**

```bash
pip install -r requirements.txt
pytest -v
```

---

## 6. Decisões principais

| Decisão | Por quê |
|---|---|
| Alvo = Pedra Quartzo no ano seguinte | `Atingiu PV` só existe em 2022; a Pedra existe em todos os anos e tem significado pedagógico claro |
| Separação treino / validação / teste **por aluno** | o mesmo aluno aparece em dois pares de anos; sortear linhas colocaria o mesmo aluno no treino e no teste (vazamento) |
| Regressão Logística (`C = 0,01`) | única a passar de 70% de recall com folga na validação, curvas acima do baseline, sem sobreajuste (gap 0,000) e fácil de explicar |
| Limiar de **0,40** | prioridade em encontrar os alunos em risco; deixar de identificar um aluno custa mais que acompanhar um aluno a mais |
| Gênero **fora** do modelo | usado só para verificar se o modelo é justo entre grupos |
| Promoção a produção **manual** | treinar não é publicar: uma pessoa aprova antes de o modelo afetar os alunos |
| Endpoint devolve a probabilidade | o limiar fica com quem consome a API e pode ser ajustado sem retreinar |

---

## 7. Mapa para a avaliação

| Critério | Peso | Onde está |
|---|---|---|
| Problema | 15% | seção 1 deste README; `notebooks/01` (alvo e features); `notebooks/02_eda` |
| Modelagem | 20% | `notebooks/03_comparando_modelos`: baselines, 6 modelos, ajuste, limiar, curva de aprendizado, SHAP |
| MLflow | 15% | experimentos `passos_magicos_comparacao` e `passos_magicos_treino`; Unity Catalog com `@challenger` / `@champion` |
| Deploy | 25% | endpoint `passos-magicos-risco-quartzo`; `src/inference.py` (entrada válida e inválida); `src/predict.py` |
| MLOps | 15% | quality gate; promoção manual com rollback; Job orquestrado; monitoramento de drift; CI com testes |
| Impacto | 10% | seção 2; `docs/model_card.md` (uso responsável e justiça); impacto em alunos encontrados |

---

## 8. Segurança e privacidade

- **Nenhum token ou senha no código.** Dentro do Databricks, a autenticação é automática; a API exige token de acesso.
- **Dados dos alunos fora do Git.** O `.gitignore` bloqueia `data/`, `*.csv`, `*.xlsx`, `*.parquet`, `.env`, `mlruns` e modelos serializados.
- **Nome do aluno removido** já na camada silver. O RA é um identificador pseudonimizado.
- **Gênero não é feature**: é usado apenas para medir justiça.

---

## 9. Limitações (resumo)

- Base pequena: **126 casos positivos** no total, e **26 no teste**. Cada aluno vale cerca de 4 pontos de recall no teste.
- Os **RAs de 2025 foram renumerados**, então 2025 não tem alvo e é usado só como dado de produção.
- Em **2025 a ONG mudou o sistema de fases**. O monitoramento detectou a mudança, e a fase foi convertida para a régua antiga.
- Ainda há drift em IPS, IPV e IAA em 2025, sem explicação conhecida.

Detalhes em [`docs/model_card.md`](docs/model_card.md) e [`docs/monitoring_plan.md`](docs/monitoring_plan.md).