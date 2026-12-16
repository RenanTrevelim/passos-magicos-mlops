# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 · Qualidade de dados e features
# MAGIC
# MAGIC **Projeto:** Datathon Passos Mágicos · Pós Tech AI Scientist
# MAGIC
# MAGIC **Objetivo deste notebook:** levar a base original até uma tabela pronta para o modelo, passando pelas camadas do Lakehouse:
# MAGIC
# MAGIC ```
# MAGIC Excel (Volume raw)  →  BRONZE (dado bruto, 1 tabela por ano)
# MAGIC                     →  SILVER (padronizado e limpo, todos os anos juntos)
# MAGIC                     →  verificações de qualidade
# MAGIC                     →  GOLD (features + alvo, prontas para o treino)
# MAGIC ```
# MAGIC
# MAGIC **Problema (Requisito 1):** prever, com os indicadores do aluno no ano *t*, se ele estará na **Pedra Quartzo** (faixa de menor desempenho do INDE) no ano *t+1*.
# MAGIC A previsão é um **sinal de apoio** para a equipe pedagógica priorizar acompanhamento, e **nunca** um rótulo definitivo sobre o estudante.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuração

# COMMAND ----------

# MAGIC %pip install openpyxl

# COMMAND ----------

# Reinicia o Python para usar a biblioteca recém-instalada
dbutils.library.restartPython()

# COMMAND ----------

import re
import unicodedata

import numpy as np
import pandas as pd
from pyspark.sql.types import StringType, StructField, StructType

# ---------- Onde ficam as coisas no Unity Catalog ----------
CATALOGO = "workspace"
SCHEMA = "passos_magicos"
CAMINHO_EXCEL = "/Volumes/workspace/passos_magicos/raw/BASE DE DADOS PEDE - DATATHON.xlsx"

# ---------- Regras do problema ----------
ANOS_TREINO_TESTE = {2022: "treino", 2023: "teste"}   # pares 2022→2023 (treino) e 2023→2024 (teste)
ANO_PRODUCAO = 2025                                   # RA renumerado: usado só para monitoramento

pd.set_option("display.max_columns", 60)

# COMMAND ----------

# ---------- Funções auxiliares para salvar tabelas Delta ----------

def nome_completo(tabela):
    """Ex.: 'alunos_silver' → 'workspace.passos_magicos.alunos_silver'."""
    return f"{CATALOGO}.{SCHEMA}.{tabela}"


def preparar_para_spark(dados):
    """Converte colunas de texto para str/None (o Spark não aceita misturas de tipos)."""
    dados = dados.copy()
    for coluna in dados.columns:
        if not pd.api.types.is_numeric_dtype(dados[coluna]):
            valores = []
            for valor in dados[coluna]:
                if pd.isna(valor):
                    valores.append(None)
                else:
                    valores.append(str(valor))
            dados[coluna] = pd.Series(valores, index=dados.index, dtype=object)
    return dados


def salvar_tabela(dados, tabela):
    """Salva um DataFrame do pandas como tabela Delta (sobrescreve)."""
    tabela_spark = spark.createDataFrame(preparar_para_spark(dados))
    (tabela_spark.write
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(nome_completo(tabela)))
    print(f"✅ {nome_completo(tabela)}: {len(dados)} linhas")


def salvar_tabela_como_texto(dados, tabela):
    """Bronze: salva TODAS as colunas como texto, preservando o dado original."""
    esquema = StructType([StructField(coluna, StringType(), True) for coluna in dados.columns])
    tabela_spark = spark.createDataFrame(preparar_para_spark(dados.astype(object)), schema=esquema)
    (tabela_spark.write
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(nome_completo(tabela)))
    print(f"✅ {nome_completo(tabela)}: {len(dados)} linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Ingestão → BRONZE
# MAGIC
# MAGIC Cada aba do Excel (um ano) vira uma tabela Delta **sem nenhuma transformação nos valores**.
# MAGIC Só os **nomes das colunas** são ajustados, porque o Delta não aceita espaços e acentos (ex.: `Instituição de ensino` → `instituicao_de_ensino`).
# MAGIC
# MAGIC Tudo é salvo como **texto**, para preservar exatamente o que veio no arquivo (inclusive erros como `INCLUIR` no lugar de um número).

# COMMAND ----------

def limpar_nome_coluna(nome):
    """'Instituição de ensino' → 'instituicao_de_ensino'."""
    sem_acento = unicodedata.normalize("NFKD", str(nome)).encode("ascii", "ignore").decode("ascii")
    so_letras_numeros = re.sub(r"[^0-9a-zA-Z]+", "_", sem_acento)
    return so_letras_numeros.strip("_").lower()


# Lê TODAS as abas do Excel: {"PEDE2022": tabela, "PEDE2023": tabela, ...}
abas = pd.read_excel(CAMINHO_EXCEL, sheet_name=None)

for nome_aba, tabela in abas.items():
    ano = int(nome_aba[-4:])

    bronze = tabela.copy()
    novos_nomes = []
    for coluna in bronze.columns:
        novos_nomes.append(limpar_nome_coluna(coluna))
    bronze.columns = novos_nomes

    salvar_tabela_como_texto(bronze, f"alunos_bronze_{ano}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Padronização → SILVER
# MAGIC
# MAGIC Os anos têm **nomes de colunas e formatos diferentes**. Aqui tudo vira um padrão único, e os 4 anos são empilhados numa tabela só.
# MAGIC
# MAGIC | Problema encontrado | Tratamento |
# MAGIC |---|---|
# MAGIC | Nomes diferentes (`Matem`/`Mat`, `INDE 22`/`INDE 2023`, `Defas`/`Defasagem`) | mapa de colunas por ano |
# MAGIC | Gênero `Menina`/`Feminino`, `Menino`/`Masculino` | padronizado para `Feminino`/`Masculino` |
# MAGIC | Pedra `Ágata`/`Agata` e o texto `INCLUIR` | padronizado; `INCLUIR` vira vazio |
# MAGIC | INDE com texto (`INCLUIR`) | convertido para número; texto vira vazio |
# MAGIC | Idade de 2023 lida como data (`1900-01-08` = 8 anos) | convertida de volta para número |
# MAGIC | Fase em formatos diferentes (`7`, `FASE 7`, `7E`, `ALFA`) | extraído o número da fase (`ALFA` = 0) |
# MAGIC | Indicadores um pouco acima de 10 (`10,002`, `10,01`) | limitados a 10 (escala oficial 0–10) |
# MAGIC | Instituição com várias descrições | agrupada em `Pública` / `Privada` / `Outro` |
# MAGIC | **Nome do aluno** (dado pessoal) | **removido** (não entra na silver) |
# MAGIC
# MAGIC Também ficam de fora: data de nascimento, turma, nomes dos avaliadores e textos livres.

# COMMAND ----------

# ---------- 3.1 Mapa: nome original da coluna → nome padrão, por ano ----------
COLUNAS_COMUNS = {
    "RA": "ra",
    "Fase": "fase",
    "Gênero": "genero",
    "Ano ingresso": "ano_ingresso",
    "Instituição de ensino": "instituicao",
    "IAN": "ian",
    "IDA": "ida",
    "IEG": "ieg",
    "IAA": "iaa",
    "IPS": "ips",
    "IPV": "ipv",
    "Nº Av": "n_avaliacoes",
}

COLUNAS_POR_ANO = {
    2022: {"Idade 22": "idade", "INDE 22": "inde", "Pedra 22": "pedra", "Pedra 21": "pedra_ano_anterior",
           "Matem": "nota_mat", "Portug": "nota_por", "Inglês": "nota_ing",
           "Defas": "defasagem", "Fase ideal": "fase_ideal"},
    2023: {"Idade": "idade", "INDE 2023": "inde", "Pedra 2023": "pedra", "Pedra 22": "pedra_ano_anterior",
           "IPP": "ipp", "Mat": "nota_mat", "Por": "nota_por", "Ing": "nota_ing",
           "Defasagem": "defasagem", "Fase Ideal": "fase_ideal"},
    2024: {"Idade": "idade", "INDE 2024": "inde", "Pedra 2024": "pedra", "Pedra 23": "pedra_ano_anterior",
           "IPP": "ipp", "Mat": "nota_mat", "Por": "nota_por", "Ing": "nota_ing",
           "Defasagem": "defasagem", "Fase Ideal": "fase_ideal"},
    2025: {"Idade": "idade", "INDE 2025": "inde", "Pedra 2025": "pedra", "Pedra 24": "pedra_ano_anterior",
           "IPP": "ipp", "Mat": "nota_mat", "Por": "nota_por", "Ing": "nota_ing",
           "Defasagem": "defasagem", "Fase Ideal": "fase_ideal"},
}

INDICADORES = ["inde", "ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv"]
COLUNAS_NUMERICAS = INDICADORES + ["nota_mat", "nota_por", "nota_ing", "defasagem", "ano_ingresso", "n_avaliacoes"]

PEDRAS = {"quartzo": "Quartzo", "agata": "Ágata", "ágata": "Ágata", "ametista": "Ametista",
          "topazio": "Topázio", "topázio": "Topázio"}
GENEROS = {"menina": "Feminino", "feminino": "Feminino", "menino": "Masculino", "masculino": "Masculino"}

# COMMAND ----------

# ---------- 3.2 Funções de limpeza ----------

def padronizar_texto(valor, mapa):
    """Usa o mapa para padronizar (ex.: 'Agata' → 'Ágata'). O que não está no mapa vira vazio."""
    if pd.isna(valor):
        return None
    return mapa.get(str(valor).strip().lower(), None)


def corrigir_idade(valor):
    """Em 2023 algumas idades vieram como data do Excel: '1900-01-08' significa 8 anos."""
    if pd.isna(valor):
        return np.nan
    texto = str(valor)
    if texto.startswith("1900-01-"):
        return float(texto[8:10])
    try:
        return float(texto)
    except ValueError:
        return np.nan


def numero_da_fase(valor):
    """'ALFA' → 0 | '7' → 7 | 'FASE 7' → 7 | '7E' → 7."""
    if pd.isna(valor):
        return np.nan
    texto = str(valor).upper().strip()
    if texto.startswith("ALFA"):
        return 0.0
    encontrado = re.search(r"\d+", texto)
    if encontrado:
        return float(encontrado.group())
    return np.nan


# Em 2025 a Passos Mágicos mudou o sistema de fases:
# antes, cada fase valia DOIS anos escolares; em 2025, cada fase vale UM ano.
# Este mapa converte a fase de 2025 para a régua antiga (a que o modelo aprendeu), pelo ano escolar.
FASE_2025_PARA_ANTIGA = {
    0: 0,             # ALFA (1º e 2º ano)
    1: 1, 2: 1,       # 3º e 4º ano   → Fase 1 antiga
    3: 2, 4: 2,       # 5º e 6º ano   → Fase 2 antiga
    5: 3, 6: 3,       # 7º e 8º ano   → Fase 3 antiga
    7: 4,             # 9º ano        → Fase 4 antiga
    8: 5,             # 1º EM         → Fase 5 antiga
    9: 6,             # 2º EM         → Fase 6 antiga
    10: 7,            # 3º EM         → Fase 7 antiga
    # 11 (Casa Mágica) não existe na régua antiga → fica vazio
}


def tipo_instituicao(valor):
    """Agrupa as várias descrições em Pública / Privada / Outro."""
    if pd.isna(valor):
        return None
    texto = str(valor).lower()
    if "públic" in texto or "public" in texto:
        return "Pública"
    if "privad" in texto or "decis" in texto or "jp ii" in texto:
        return "Privada"
    return "Outro"

# COMMAND ----------

# ---------- 3.3 Padronizar cada ano e empilhar ----------
partes = []

for nome_aba, tabela in abas.items():
    ano = int(nome_aba[-4:])

    mapa = dict(COLUNAS_COMUNS)
    mapa.update(COLUNAS_POR_ANO[ano])

    dados = tabela[list(mapa.keys())].rename(columns=mapa).copy()
    dados.insert(1, "ano", ano)

    # Números (texto como 'INCLUIR' vira vazio)
    for coluna in COLUNAS_NUMERICAS:
        if coluna in dados.columns:
            dados[coluna] = pd.to_numeric(dados[coluna], errors="coerce")

    # Indicadores na escala oficial 0–10
    for coluna in INDICADORES:
        if coluna in dados.columns:
            dados[coluna] = dados[coluna].clip(lower=0, upper=10)

    # Textos padronizados
    dados["idade"] = dados["idade"].apply(corrigir_idade)
    dados["fase_num"] = dados["fase"].apply(numero_da_fase)

    # 2025: converte a fase nova para a régua antiga e recalcula a defasagem
    if ano == 2025:
        fase_ideal_num = dados["fase_ideal"].apply(numero_da_fase).map(FASE_2025_PARA_ANTIGA)
        dados["fase_num"] = dados["fase_num"].map(FASE_2025_PARA_ANTIGA)
        dados["defasagem"] = dados["fase_num"] - fase_ideal_num

    dados["genero"] = dados["genero"].apply(lambda v: padronizar_texto(v, GENEROS))
    dados["pedra"] = dados["pedra"].apply(lambda v: padronizar_texto(v, PEDRAS))
    dados["pedra_ano_anterior"] = dados["pedra_ano_anterior"].apply(lambda v: padronizar_texto(v, PEDRAS))
    dados["instituicao_tipo"] = dados["instituicao"].apply(tipo_instituicao)

    partes.append(dados)

silver = pd.concat(partes, ignore_index=True)

# Colunas que só existem em alguns anos (ex.: IPP não existe em 2022) ficam vazias nos outros
if "ipp" not in silver.columns:
    silver["ipp"] = np.nan

salvar_tabela(silver, "alunos_silver")
display(silver.groupby("ano").size().rename("alunos").reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Verificações de qualidade (Requisito 2)
# MAGIC
# MAGIC | Verificação | O que confere |
# MAGIC |---|---|
# MAGIC | `linhas` | quantidade de alunos por ano |
# MAGIC | `ra_duplicado` | o mesmo aluno aparecendo 2 vezes no mesmo ano |
# MAGIC | `nulos_<indicador>_pct` | % de alunos sem aquele indicador |
# MAGIC | `fora_0_10_<indicador>` | valores fora da escala 0–10 (depois da limpeza, deve ser 0) |
# MAGIC | `pedra_inconsistente_com_inde` | a Pedra informada bate com a faixa do INDE? |
# MAGIC
# MAGIC **Faixas observadas nos dados** (todas as edições): Quartzo < 6,0 · Ágata 6,0–7,0 · Ametista 7,0–8,0 · Topázio ≥ 8,0.
# MAGIC (O gráfico do documento PEDE 2025 mostra cortes 6,2 / 7,4 / 8,5, que **não correspondem** à Pedra registrada na base.)

# COMMAND ----------

def faixa_pedra(inde):
    """Pedra pela faixa observada nos dados."""
    if pd.isna(inde):
        return None
    if inde < 6.0:
        return "Quartzo"
    if inde < 7.0:
        return "Ágata"
    if inde < 8.0:
        return "Ametista"
    return "Topázio"


resultados = []

for ano in sorted(silver["ano"].unique()):
    dados_ano = silver[silver["ano"] == ano]

    resultados.append({"ano": ano, "verificacao": "linhas", "valor": len(dados_ano)})
    resultados.append({"ano": ano, "verificacao": "ra_duplicado", "valor": int(dados_ano["ra"].duplicated().sum())})

    for coluna in INDICADORES:
        pct_nulos = round(100 * dados_ano[coluna].isna().mean(), 1)
        fora = int(((dados_ano[coluna] < 0) | (dados_ano[coluna] > 10)).sum())
        resultados.append({"ano": ano, "verificacao": f"nulos_{coluna}_pct", "valor": pct_nulos})
        resultados.append({"ano": ano, "verificacao": f"fora_0_10_{coluna}", "valor": fora})

    com_pedra = dados_ano.dropna(subset=["inde", "pedra"])
    inconsistentes = int((com_pedra["inde"].apply(faixa_pedra) != com_pedra["pedra"]).sum())
    resultados.append({"ano": ano, "verificacao": "pedra_inconsistente_com_inde", "valor": inconsistentes})

qualidade = pd.DataFrame(resultados)
salvar_tabela(qualidade, "qualidade_dados")

display(qualidade.pivot(index="verificacao", columns="ano", values="valor").reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC **Achados importantes**
# MAGIC
# MAGIC - **`Atingiu PV` só está preenchido em 2022** → não serve como alvo ao longo dos anos.
# MAGIC - **IPP não existe em 2022** → fica fora das features do modelo.
# MAGIC - **2023 e 2024 têm ~7–9% de alunos sem indicadores** (sem avaliação naquele ano) → ficam fora dos pares de treino/teste.
# MAGIC - **O RA de 2025 foi renumerado:** o INDE 2024 registrado na aba de 2025 bate com a aba de 2024 em só ~1% dos casos para o mesmo RA (entre 2022, 2023 e 2024 a correspondência é de 100%). Por isso **2025 não é ligado aos anos anteriores** e é usado como **dados de produção** para o monitoramento.
# MAGIC - **2025 teve reestruturação das fases:** antes cada fase valia dois anos escolares; em 2025, cada fase vale um ano (Fase 1 a 10, mais a Fase 11, Casa Mágica). O monitoramento de drift detectou a mudança (PSI de 1,41 em `fase_num`). A fase e a defasagem de 2025 foram convertidas para a régua antiga pelo ano escolar. A Casa Mágica, sem equivalente na régua antiga, fica com fase vazia.

# COMMAND ----------

# Evidência: o RA de 2025 não é o mesmo aluno de 2024
aba_2024 = abas["PEDE2024"][["RA", "INDE 2024"]].copy()
aba_2025 = abas["PEDE2025"][["RA", "INDE 24"]].copy()
aba_2024["INDE 2024"] = pd.to_numeric(aba_2024["INDE 2024"], errors="coerce")
aba_2025["INDE 24"] = pd.to_numeric(aba_2025["INDE 24"], errors="coerce")

comparacao = aba_2024.merge(aba_2025, on="RA").dropna()
iguais = (comparacao["INDE 2024"] - comparacao["INDE 24"]).abs() < 0.01
print(f"Mesmo RA em 2024 e 2025: {len(comparacao)} | INDE 2024 igual nas duas abas: {iguais.mean():.0%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Features e alvo → GOLD
# MAGIC
# MAGIC **Unidade de análise:** um aluno em um ano.
# MAGIC **Momento da previsão:** fim do ano *t* (indicadores fechados).
# MAGIC **Alvo:** `alvo = 1` se o aluno estiver na **Pedra Quartzo no ano t+1**.
# MAGIC
# MAGIC | Par | Uso |
# MAGIC |---|---|
# MAGIC | 2022 → 2023 | treino |
# MAGIC | 2023 → 2024 | teste (validação temporal: o modelo nunca vê o "futuro") |
# MAGIC | 2025 | sem alvo: dados de produção para monitoramento |
# MAGIC
# MAGIC **Sem vazamento:** todas as features são do ano *t*, conhecidas antes do resultado. O INDE e a Pedra do ano *t+1* só entram para montar o alvo.
# MAGIC **Gênero** fica na tabela para análise por segmento, mas **não é feature** do modelo.

# COMMAND ----------

ORDEM_PEDRA = {"Quartzo": 1, "Ágata": 2, "Ametista": 3, "Topázio": 4}

FEATURES = [
    "inde", "ian", "ida", "ieg", "iaa", "ips", "ipv",   # indicadores do ano t
    "defasagem", "idade", "fase_num",                     # situação escolar
    "anos_no_programa",                                   # tempo na Passos Mágicos
    "pedra_ano_anterior_num", "tem_historico",            # trajetória
    "instituicao_publica",                                # contexto
]


def preparar_features(dados):
    """Cria as features derivadas. É a MESMA função usada no treino, no teste e na produção."""
    features = dados.copy()
    features["anos_no_programa"] = features["ano"] - features["ano_ingresso"]
    features["pedra_ano_anterior_num"] = features["pedra_ano_anterior"].map(ORDEM_PEDRA)
    features["tem_historico"] = features["pedra_ano_anterior"].notna().astype(int)
    features["instituicao_publica"] = (features["instituicao_tipo"] == "Pública").astype(int)
    return features

# COMMAND ----------

# ---------- 5.1 Pares ano t → ano t+1 (treino e teste) ----------
pares = []

for ano_atual, split in ANOS_TREINO_TESTE.items():
    atual = preparar_features(silver[silver["ano"] == ano_atual])

    ano_seguinte = silver[silver["ano"] == ano_atual + 1][["ra", "pedra", "inde"]]
    ano_seguinte = ano_seguinte.rename(columns={"pedra": "pedra_ano_seguinte", "inde": "inde_ano_seguinte"})

    par = atual.merge(ano_seguinte, on="ra", how="inner")          # só alunos presentes nos dois anos
    par = par.dropna(subset=["inde", "pedra_ano_seguinte"])         # precisa do indicador hoje e da Pedra no ano seguinte
    par["alvo"] = (par["pedra_ano_seguinte"] == "Quartzo").astype(int)
    par["split"] = split

    pares.append(par)

COLUNAS_GOLD = ["ra", "ano", "split", "genero", "pedra"] + FEATURES + ["pedra_ano_seguinte", "inde_ano_seguinte", "alvo"]
gold = pd.concat(pares, ignore_index=True)[COLUNAS_GOLD]

salvar_tabela(gold, "alunos_features")

resumo_alvo = gold.groupby("split")["alvo"].agg(alunos="count", taxa_quartzo="mean").reset_index()
display(resumo_alvo)

# COMMAND ----------

# ---------- 5.2 Produção (2025): mesmas features, sem alvo ----------
producao = preparar_features(silver[silver["ano"] == ANO_PRODUCAO])
producao = producao.dropna(subset=["inde"])

COLUNAS_PRODUCAO = ["ra", "ano", "genero", "pedra"] + FEATURES
salvar_tabela(producao[COLUNAS_PRODUCAO], "alunos_producao_2025")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Resumo
# MAGIC
# MAGIC | Tabela | Conteúdo |
# MAGIC |---|---|
# MAGIC | `alunos_bronze_2022` … `_2025` | dado original, 1 tabela por ano, tudo como texto |
# MAGIC | `alunos_silver` | todos os anos padronizados e limpos, sem dados pessoais |
# MAGIC | `qualidade_dados` | resultado das verificações de qualidade |
# MAGIC | `alunos_features` | pares t → t+1 com features e alvo (treino 2022→2023, teste 2023→2024) |
# MAGIC | `alunos_producao_2025` | features de 2025, sem alvo, para o monitoramento |
# MAGIC
# MAGIC **Próximo notebook:** `02_train_and_evaluate` (baseline × modelos candidatos, MLflow e quality gate).
