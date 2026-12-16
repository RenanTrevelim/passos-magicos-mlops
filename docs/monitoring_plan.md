# Plano de Monitoramento

Um modelo em produção pode piorar sem dar erro nenhum: ele continua respondendo, mas os alunos mudaram, ou a forma de registrar os dados mudou. Este plano define **o que** é monitorado, **como**, **quando** e **o que fazer** quando algo muda.

---

## 1. O que é monitorado

| O quê | Pergunta | Ferramenta |
|---|---|---|
| **Drift dos dados** | os alunos de hoje se parecem com os do treino? | `src/monitor.py` (PSI por feature) |
| **Taxa de sinalização** | o modelo está sinalizando muito mais (ou menos) alunos que no teste? | tabela `previsoes` |
| **Saúde da API** | o endpoint está respondendo? | Databricks Serving → Metrics / Logs |
| **Saúde do pipeline** | o Job rodou sem erro? | Job `passos_magicos_pipeline` + notificação por e-mail em caso de falha |
| **Desempenho real** | o modelo acertou? | quando os resultados do ano seguinte chegam (recall, ROC AUC, recall por gênero) |

---

## 2. Como o drift é medido: PSI

O **PSI** (Population Stability Index) compara a distribuição de cada feature entre a **referência** (os dados com que o modelo foi treinado, `alunos_features`) e os **dados atuais** (`alunos_producao_2025`).

- **Colunas contínuas** (INDE, IDA, ...): divididas em 10 faixas pelos quantis da referência; compara-se a proporção de alunos em cada faixa.
- **Colunas com poucos valores** (0/1, fases): compara-se a proporção de cada valor.

| PSI | Status | Ação |
|---|---|---|
| < 0,10 | 🟢 estável | nenhuma |
| 0,10 a 0,25 | 🟡 atenção | acompanhar na próxima execução |
| > 0,25 | 🔴 drift | investigar a causa (ver seção 5) |

O resultado de cada execução é **acrescentado** à tabela `monitoramento_drift` (cenário, feature, PSI, status e data), formando um histórico.

---

## 3. Quando roda

- **Automaticamente**, como a última tarefa do Job `passos_magicos_pipeline` (`dados → train → predict → monitor`), que dispara quando um arquivo novo chega ao Volume `raw`.
- **Manualmente**, a qualquer momento: `src/monitor.py` → **Run**.

---

## 4. Prova de que o alarme funciona (cenário simulado)

A cada execução, o monitor também roda um **cenário simulado**: os mesmos alunos de 2025 com uma piora proposital (IDA −2 pontos, IEG −20%, IPS −1 ponto), como num semestre ruim.

| Feature | Real (2025) | Simulado | |
|---|---|---|---|
| IDA | 0,20 🟡 | **3,19 🔴** | disparou |
| IEG | 0,15 🟡 | **5,74 🔴** | disparou |
| IPS | 0,60 🔴 | **2,76 🔴** | aumentou |
| demais features | iguais | iguais | não mudaram, como esperado |

O monitor detecta exatamente as colunas alteradas e não dispara nas outras. Os testes automáticos (`tests/test_pipeline.py`) também garantem que o PSI fica perto de zero com dados iguais e passa de 0,25 quando os dados mudam.

---

## 5. Achados em 2025

### 5.1 Mudança na definição da fase (corrigida)

Na primeira execução, a `fase_num` teve **PSI de 1,41** e apareceram as fases 8 a 11, que o modelo nunca tinha visto. Investigando a base, a causa foi identificada: **em 2025 a Passos Mágicos reestruturou as fases**.

| Escola | Até 2024 | Em 2025 |
|---|---|---|
| 3º e 4º ano | Fase 1 | Fases 1 e 2 |
| 5º e 6º ano | Fase 2 | Fases 3 e 4 |
| 7º e 8º ano | Fase 3 | Fases 5 e 6 |
| 9º ano | Fase 4 | Fase 7 |
| 1º, 2º e 3º EM | Fases 5, 6 e 7 | Fases 8, 9 e 10 |
| — | Fase 8 (universitários) | Fase 11 (Casa Mágica) |

**Não era drift dos alunos, era mudança da régua.** A correção foi feita no notebook 01: a fase de 2025 é convertida para a régua antiga pelo ano escolar, e a defasagem é recalculada.

| Feature | PSI antes | PSI depois |
|---|---|---|
| `fase_num` | 1,41 🔴 | 0,40 🔴 |
| `defasagem` | 0,27 🔴 | 0,13 🟡 |

O PSI restante da fase é **drift real**: em 2025 há bem menos alunos no ALFA (7% contra 26% na referência).

**Lição:** o monitoramento não serve só para detectar mudanças nos alunos, mas também **mudanças na forma de registrar os dados**, que fariam o modelo prever com base em uma informação incompatível.

### 5.2 Drift que permanece

| Feature | PSI | Hipótese |
|---|---|---|
| `anos_no_programa` | 0,67 🔴 | em 2025, o ingresso mais antigo é 2021 (ninguém passa de 4 anos); provável efeito da renumeração dos RAs |
| `ips` | 0,60 🔴 | mudança real dos alunos ou do critério de avaliação |
| `ipv` | 0,32 🔴 | idem; é a variável de **maior peso** no modelo |
| `iaa` | 0,31 🔴 | idem |

**Efeito observado:** o modelo sinalizou **42,8%** dos alunos de 2025, contra **36%** no teste. A correção das fases mudou isso em apenas 1 aluno, o que indica que a diferença vem principalmente dos indicadores (IPV, IPS, IAA).

**Recomendação:**
1. Validar com a equipe da Passos Mágicos se houve mudança na forma de calcular IPS, IPV e IAA em 2025;
2. Até lá, usar as previsões de 2025 com cautela, reforçando o papel de sinal de apoio;
3. Retreinar o modelo quando o alvo de 2025 estiver disponível (Pedras de 2026).

---

## 6. O que fazer quando o alarme dispara

```
PSI > 0,25 em alguma feature
        │
        ▼
1. É mudança na FORMA do dado? (formato novo, categoria nova, escala diferente)
        │
   sim ─┴─ não
    │        │
    ▼        ▼
Corrigir no      2. É mudança REAL dos alunos?
notebook 01          │
(como as fases)      ▼
    │           Avaliar o impacto: a taxa de sinalização mudou?
    │           As features afetadas têm peso alto no modelo?
    │                │
    │                ▼
    │           3. Retreinar com os dados novos (src/train.py)
    │                │
    │                ▼
    │           4. Passou no quality gate? → @challenger
    │                │
    │                ▼
    │           5. Uma pessoa revisa e roda o src/promote.py → @champion
    │
    └──► rodar o Job de novo e conferir se o PSI voltou ao normal
```

---

## 7. Critérios para retreinar

Retreinar quando **qualquer** um destes acontecer:

| Gatilho | Limite |
|---|---|
| Novos resultados disponíveis | sempre que chegar o alvo de um novo ano (Pedras do ano seguinte) |
| Drift em features importantes | PSI > 0,25 em INDE, IPV, IDA ou IEG, confirmado como mudança real |
| Taxa de sinalização | variação maior que 10 pontos percentuais em relação ao teste |
| Desempenho real | recall abaixo de 0,70 ou diferença entre gêneros acima de 0,15, medidos com os resultados reais |

Um modelo retreinado só substitui o atual se passar no quality gate **e** for aprovado no `src/promote.py`. Se o novo modelo der problema, o `src/promote.py` permite voltar à versão anterior (rollback).

---

## 8. Próximos passos do monitoramento

- Medir o **desempenho real** das previsões de 2025 quando as Pedras de 2026 estiverem disponíveis.
- Incluir **recall por recorte** (gênero, fase, tipo de escola) no monitoramento.
- Ativar as **inference tables** do endpoint (quando disponíveis no plano) para registrar as requisições recebidas pela API.