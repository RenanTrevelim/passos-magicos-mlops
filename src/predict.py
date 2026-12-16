"""Inferência em lote: o modelo @champion prevê o risco dos alunos de 2025.

No Databricks: abra este arquivo e clique em "Run".
As previsões são salvas na tabela workspace.passos_magicos.previsoes.
"""

from datetime import datetime

import mlflow
import numpy as np
from pyspark.sql import SparkSession

TABELA_ALUNOS = "workspace.passos_magicos.alunos_producao_2025"
TABELA_PREVISOES = "workspace.passos_magicos.previsoes"
NOME_MODELO = "workspace.passos_magicos.modelo_risco_quartzo"

FEATURES = [
    "inde", "ian", "ida", "ieg", "iaa", "ips", "ipv",
    "defasagem", "idade", "fase_num", "anos_no_programa",
    "pedra_ano_anterior_num", "tem_historico", "instituicao_publica",
]

THRESHOLD = 0.40   # o mesmo do train.py


def main():
    spark = SparkSession.builder.getOrCreate()
    mlflow.set_registry_uri("databricks-uc")

    # 1) Carrega o modelo de produção pelo apelido (não importa qual versão seja)
    versao = mlflow.MlflowClient().get_model_version_by_alias(NOME_MODELO, "champion").version
    modelo = mlflow.pyfunc.load_model(f"models:/{NOME_MODELO}@champion")
    print(f"Modelo: {NOME_MODELO} versão {versao} (@champion)")

    # 2) Alunos de 2025
    alunos = spark.table(TABELA_ALUNOS).toPandas()
    alunos[FEATURES] = alunos[FEATURES].astype(float)

    # 3) Previsão: o modelo devolve [chance de NÃO cair, chance de cair]
    probabilidade = np.asarray(modelo.predict(alunos[FEATURES]))[:, 1]

    # 4) Monta a tabela de previsões
    previsoes = alunos[["ra", "ano", "pedra", "inde"]].copy()
    previsoes["probabilidade"] = probabilidade.round(4)
    previsoes["sinal_risco"] = (probabilidade >= THRESHOLD).astype(int)
    previsoes["versao_modelo"] = str(versao)
    previsoes["data_previsao"] = datetime.now()

    print(f"Alunos avaliados: {len(previsoes)}")
    print(f"Sinalizados (probabilidade >= {THRESHOLD}): {previsoes['sinal_risco'].sum()} "
          f"({previsoes['sinal_risco'].mean():.1%})")

    # 5) Salva no Databricks. "append" guarda o histórico: cada execução vira um novo lote
    spark.createDataFrame(previsoes).write.mode("append").saveAsTable(TABELA_PREVISOES)
    print(f"Previsões salvas em {TABELA_PREVISOES} ✔")

    # 6) Os 10 alunos com maior risco (só o RA, sem dados pessoais)
    print("\nTop 10 maior risco:")
    print(previsoes.sort_values("probabilidade", ascending=False)
          [["ra", "pedra", "inde", "probabilidade"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()