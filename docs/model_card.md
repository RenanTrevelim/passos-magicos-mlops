# Model Card · Risco de Pedra Quartzo

Ficha técnica do modelo, no formato de *model card*: o que ele faz, como foi avaliado, onde funciona bem, onde não funciona e como deve (e não deve) ser usado.

---

## 1. Resumo

| Item | Valor |
|---|---|
| Nome | `workspace.passos_magicos.modelo_risco_quartzo` |
| Versão em produção | `@champion` (versão 1) |
| Tipo | classificação binária |
| Algoritmo | Regressão Logística (`C = 0,01`, `class_weight = "balanced"`, `max_iter = 3000`) |
| Pré-processamento | mediana para valores vazios + padronização (no mesmo `Pipeline`) |
| Saída | probabilidade de o aluno estar na **Pedra Quartzo no ano seguinte** |
| Limiar de uso | **0,40** (probabilidade ≥ 0,40 → aluno sinalizado) |
| Autor | Renan Assis Trevelim |
| Contexto | Datathon Fase 5 · FIAP Pós Tech AI Scientist |

---

## 2. Uso pretendido

**Para que serve:** ajudar a equipe pedagógica da Passos Mágicos a **priorizar** quais alunos acompanhar mais de perto, identificando, no fim de um ano, quem tem mais risco de estar na Pedra Quartzo no ano seguinte.

**Quem usa:** coordenadores e educadores da associação, como **um dos insumos** da decisão, ao lado do conhecimento que já têm de cada aluno.

**Usos fora do escopo (não fazer):**
- tomar qualquer decisão sobre um aluno **só** com base no modelo (ex.: matrícula, bolsa, mudança de turma);
- rotular ou comunicar ao aluno ou à família que ele "vai cair";
- usar em outra instituição ou população sem reavaliar;
- usar com dados de outro formato (ex.: o novo sistema de fases de 2025 sem conversão).

> **A previsão é um sinal de apoio, nunca um rótulo definitivo.**

---

## 3. Dados

**Fonte:** base do PEDE (Pesquisa Extensiva do Desenvolvimento Educacional) de 2022 a 2025, fornecida pela Passos Mágicos para o Datathon.

| Ano | Alunos | Uso |
|---|---|---|
| 2022 → 2023 | 570 pares | treino / validação / teste |
| 2023 → 2024 | 678 pares | treino / validação / teste |
| 2025 | 1.062 alunos | produção (sem alvo) |

**Alvo:** `1` se o aluno estava na Pedra Quartzo no ano seguinte. Taxa geral: **10,1%** (126 de 1.248), uma classe rara.

**Features (14, todas do ano *t*):**

| Grupo | Features |
|---|---|
| Indicadores | `inde`, `ian`, `ida`, `ieg`, `iaa`, `ips`, `ipv` |
| Situação escolar | `defasagem`, `idade`, `fase_num` |
| Tempo no programa | `anos_no_programa` |
| Trajetória | `pedra_ano_anterior_num`, `tem_historico` |
| Contexto | `instituicao_publica` |

**Fora do modelo, de propósito:**
- **Nome**: removido já na camada silver;
- **Gênero**: mantido só para medir justiça;
- **IPP**: não existe em 2022;
- **INDE e Pedra do ano seguinte**: só usados para montar o alvo (usá-los como feature seria vazamento).

**Separação:** por aluno (RA), em 60% treino, 20% validação e 20% teste, para que o mesmo aluno nunca apareça em dois conjuntos.

---

## 4. Como o modelo foi escolhido

1. **Baselines (regras sem ML):** "Quartzo continua Quartzo" (B1) e "`INDE < 6,5`" (B2).
2. **Seis modelos** comparados na validação: Regressão Logística, Árvore de Decisão, Random Forest, KNN, XGBoost e LightGBM.
3. **Ajuste de hiperparâmetros** dos três melhores (Logística, Random Forest e XGBoost) com `RandomizedSearchCV`, validação cruzada por aluno e critério F1 Macro.
4. **Escolha:** a Regressão Logística foi a única a chegar a mais de 70% de recall com folga na validação (83% com limiar 0,40), com curvas ROC e de precisão × recall acima do B2. O XGBoost teve a melhor precisão no topo da lista (AP de 0,44), mas não chegou a 70% de recall nem com limiar de 0,20.
5. **Limiar:** 0,40, porque a prioridade é **encontrar** os alunos em risco.

Todos os experimentos estão no MLflow, no experimento `passos_magicos_comparacao`.

---

## 5. Desempenho

### Validação (escolha do modelo)

| Modelo / regra | ROC AUC | AP | Recall (limiar escolhido) |
|---|---|---|---|
| **Regressão Logística** | 0,81 | 0,36 | **0,833** (20 de 24, limiar 0,40) |
| XGBoost | 0,82 | 0,44 | 0,667 (limiar 0,20) |
| Random Forest | 0,80 | 0,37 | 0,542 (limiar 0,50) |
| B2 · `INDE < 6,5` | 0,78 | 0,32 | 0,417 |

- **Validação cruzada** (5 dobras por aluno, no treino): ROC AUC de **0,841 ± 0,028**.
- **Curva de aprendizado:** diferença final entre treino e validação de **0,000**. Não há sinal de sobreajuste.

### Teste (avaliação final, `src/train.py`)

| | Sinalizados | Encontrados | Recall | ROC AUC |
|---|---|---|---|---|
| B2 · `INDE < 6,5` | 37 | 14 de 26 | 0,538 | — |
| **Modelo** | 92 | **21 de 26** | **0,808** | **0,857** |

**Leitura:** o modelo encontra 81% dos alunos que caem para Quartzo, sinalizando 36% da turma. A precisão é baixa por desenho (cerca de 1 em cada 4 sinalizados cai de fato): para uma ação preventiva de acompanhamento, um alarme falso custa pouco, e um aluno não identificado custa muito.

### Quality gate

| Critério | Resultado |
|---|---|
| Recall ≥ 0,70 | ✅ 0,808 |
| ROC AUC ≥ 0,75 | ✅ 0,857 |
| Recall ≥ recall do baseline | ✅ 0,808 contra 0,538 |
| Diferença de recall entre gêneros ≤ 0,15 | ✅ (valor registrado no MLflow como `teste_diferenca_genero`) |

---

## 6. Interpretação

Os pesos da Regressão Logística (dados padronizados) e o SHAP contam a mesma história:

| Efeito | Variáveis |
|---|---|
| **Diminuem** o risco (quanto maior, menor o risco) | IPV, INDE, IDA, defasagem (quanto mais em dia), IPS, IEG |
| **Aumentam** o risco (efeito pequeno) | anos no programa, idade, escola pública |

O modelo dá a cada aluno uma **explicação individual** (gráfico *waterfall* do SHAP no notebook 03). Exemplo da validação: um aluno com 78% de probabilidade, que de fato caiu, teve o risco puxado para cima principalmente por IPV, defasagem, IPS e INDE baixos.

**Atenção:** `idade` e `fase_num` têm correlação de 0,9 e devem ser lidas **juntas**: elas representam o atraso escolar. Os pesos não são efeitos causais.

---

## 7. Justiça

- O **gênero não é usado** pelo modelo.
- Mesmo assim, o recall foi medido separadamente para meninas e meninos no teste. A diferença ficou dentro do limite de 0,15 do quality gate.
- Na EDA, a taxa de queda para Quartzo é um pouco maior entre meninos (11% contra 7% no par 2022→2023). Isso reforça a importância de acompanhar o recall por gênero a cada novo treino.
- **Não foi avaliado:** outros recortes (idade, fase, tipo de escola). Recomenda-se incluí-los no monitoramento.

---

## 8. Limitações

| Limitação | Impacto |
|---|---|
| **Base pequena:** 126 casos positivos no total e 26 no teste | cada aluno vale ~4 pontos de recall no teste; os resultados têm variação natural (± 0,08 no recall entre dobras) |
| **RAs de 2025 renumerados** | não é possível ligar 2025 aos anos anteriores: 2025 não tem alvo e não entra no treino |
| **Teste não é "o ano seguinte"** | a separação por aluno mistura os dois pares de anos; a verificação no futuro fica por conta do monitoramento |
| **Mudança das fases em 2025** | a fase e a defasagem de 2025 foram convertidas para a régua antiga; a Casa Mágica (fase 11) não tem equivalente e fica com fase vazia |
| **Drift em 2025** em IPS, IPV, IAA e `anos_no_programa` | as previsões de 2025 (42,8% de sinalizados, contra 36% no teste) devem ser usadas com cautela até um novo treino |
| **Faixas das Pedras** | as faixas observadas nos dados (6,0 / 7,0 / 8,0) diferem das do documento PEDE 2025 (6,2 / 7,4 / 8,5); o alvo usa a Pedra registrada na base |

### Transparência sobre o processo

Uma primeira versão do projeto usou uma separação temporal (treino 2022→2023, teste 2023→2024), com 52 casos positivos no treino. Nela, o modelo teve recall de 0,676 no teste e **não passou** no quality gate. A base foi então reestruturada (os dois pares unidos e separados por aluno) para ganhar volume de dados. O quality gate foi mantido. Como os alunos do par 2023→2024 tiveram o desempenho agregado observado na primeira versão, isso fica registrado aqui.

---

## 9. Manutenção

- **Monitoramento:** `src/monitor.py` (PSI por feature) roda a cada execução do Job. Detalhes em `docs/monitoring_plan.md`.
- **Retreino recomendado:** quando os resultados de 2026 estiverem disponíveis (o alvo dos alunos de 2025), incluindo 2025 no treino.
- **Troca de modelo:** um novo modelo só vai para produção se passar no quality gate (`src/train.py`) **e** for aprovado por uma pessoa (`src/promote.py`).