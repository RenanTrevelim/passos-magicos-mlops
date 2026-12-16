"""Monitoramento de drift: os alunos de hoje ainda se parecem com os do treino?

No Databricks: abra este arquivo e clique em "Run".

Compara cada feature dos alunos de 2025 com os dados de treino usando o PSI
(Population Stability Index) e faz o mesmo com um cenário SIMULADO, com mudanças
propositais, para provar que o alarme dispara. Os resultados vão para a tabela
workspace.passos_magicos.monitoramento_drift.

Como ler o PSI:
    menor que 0,10  → 🟢 estável
    0,10 a 0,25     → 🟡 atenção
    maior que 0,25  → 🔴 drift (vale investigar e talvez retreinar)
"""

from datetime import datetime

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

TABELA_TREINO = "workspace.passos_magicos.alunos_features"           # o que o modelo aprendeu
TABELA_ATUAL = "workspace.passos_magicos.alunos_producao_2025"       # os alunos de hoje
TABELA_RESULTADO = "workspace.passos_magicos.monitoramento_drift"

FEATURES = [
    "inde", "ian", "ida", "ieg", "iaa", "ips", "ipv",
    "defasagem", "idade", "fase_num", "anos_no_programa",
    "pedra_ano_anterior_num", "tem_historico", "instituicao_publica",
]


def calcular_psi(referencia, atual):
    """PSI entre duas colunas: quanto a distribuição de 'atual' se afastou da 'referencia'."""
    referencia = referencia.dropna()
    atual = atual.dropna()

    if referencia.nunique() <= 10:
        # Poucos valores diferentes (ex.: 0/1, fases): compara a proporção de cada valor
        valores = sorted(set(referencia) | set(atual))
        pct_ref = np.array([(referencia == v).mean() for v in valores])
        pct_atual = np.array([(atual == v).mean() for v in valores])
    else:
        # Números contínuos: divide em 10 faixas usando os quantis da referência
        cortes = np.unique(np.quantile(referencia, np.linspace(0, 1, 11)))
        cortes[0], cortes[-1] = -np.inf, np.inf
        pct_ref = np.histogram(referencia, cortes)[0] / len(referencia)
        pct_atual = np.histogram(atual, cortes)[0] / len(atual)

    # Evita divisão por zero quando uma faixa fica vazia
    pct_ref = np.clip(pct_ref, 0.0001, None)
    pct_atual = np.clip(pct_atual, 0.0001, None)

    return float(np.sum((pct_atual - pct_ref) * np.log(pct_atual / pct_ref)))


def classificar(psi):
    if psi < 0.10:
        return "🟢 estável"
    if psi < 0.25:
        return "🟡 atenção"
    return "🔴 drift"


def comparar(cenario, treino, atual):
    """Calcula o PSI de todas as features e mostra o resultado."""
    linhas = []
    for feature in FEATURES:
        psi = calcular_psi(treino[feature], atual[feature])
        linhas.append({"cenario": cenario, "feature": feature, "psi": round(psi, 4), "status": classificar(psi)})

    resultado = pd.DataFrame(linhas).sort_values("psi", ascending=False)

    print(f"\n=============== {cenario} ===============")
    print(resultado[["feature", "psi", "status"]].to_string(index=False))

    com_drift = (resultado["psi"] >= 0.25).sum()
    print(f"\nFeatures com drift: {com_drift} de {len(FEATURES)}")
    return resultado


def main():
    spark = SparkSession.builder.getOrCreate()

    # 1) Dados: o que o modelo aprendeu × os alunos de hoje
    treino = spark.table(TABELA_TREINO).toPandas()
    atual = spark.table(TABELA_ATUAL).toPandas()
    treino[FEATURES] = treino[FEATURES].astype(float)
    atual[FEATURES] = atual[FEATURES].astype(float)

    print(f"Treino: {len(treino)} linhas | Atual (2025): {len(atual)} linhas")

    # 2) Cenário real: alunos de 2025
    real = comparar("Real · 2025", treino, atual)

    # 3) Cenário simulado: os mesmos alunos de 2025, com uma piora proposital
    #    (ex.: um semestre ruim em que o desempenho e o engajamento caem)
    simulado = atual.copy()
    simulado["ida"] = (simulado["ida"] - 2).clip(lower=0)       # desempenho acadêmico cai 2 pontos
    simulado["ieg"] = (simulado["ieg"] * 0.8).clip(lower=0)     # engajamento cai 20%
    simulado["ips"] = (simulado["ips"] - 1).clip(lower=0)       # psicossocial cai 1 ponto

    teste_alarme = comparar("Simulado · queda de IDA, IEG e IPS", treino, simulado)

    # 4) Salva no Databricks (append: cada execução vira um novo registro no histórico)
    resultado = pd.concat([real, teste_alarme], ignore_index=True)
    resultado["data_monitoramento"] = datetime.now()
    spark.createDataFrame(resultado).write.mode("append").saveAsTable(TABELA_RESULTADO)
    print(f"\nResultado salvo em {TABELA_RESULTADO} ✔")


if __name__ == "__main__":
    main()