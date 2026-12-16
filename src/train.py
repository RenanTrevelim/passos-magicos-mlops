"""Treino oficial: Regressão Logística × baseline no teste + quality gate.

No Databricks: abra este arquivo e clique em "Run".
Passou no gate → registra o modelo como @challenger. Depois rode o src/promote.py.
"""

import mlflow
from mlflow.models import infer_signature
from pyspark.sql import SparkSession
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TABELA = "workspace.passos_magicos.alunos_features"
NOME_MODELO = "workspace.passos_magicos.modelo_risco_quartzo"

FEATURES = [
    "inde", "ian", "ida", "ieg", "iaa", "ips", "ipv",
    "defasagem", "idade", "fase_num", "anos_no_programa",
    "pedra_ano_anterior_num", "tem_historico", "instituicao_publica",
]

C = 0.01           # escolhido no notebook 03
THRESHOLD = 0.40   # escolhido no notebook 03


def separar_por_aluno(dados):
    """Mesma separação do notebook 03: 60% treino, 20% validação, 20% teste, sorteando alunos."""
    alunos = dados.groupby("ra")["alvo"].max()
    ras = alunos.index.to_numpy()   # lista simples de RAs (funciona em qualquer versão do pandas)

    ra_temp, ra_teste = train_test_split(ras, test_size=0.2, stratify=alunos.to_numpy(), random_state=42)
    ra_treino, ra_val = train_test_split(ra_temp, test_size=0.25, stratify=alunos.loc[ra_temp].to_numpy(), random_state=42)

    treino = dados[dados["ra"].isin(ra_treino) | dados["ra"].isin(ra_val)]   # treino + validação
    teste = dados[dados["ra"].isin(ra_teste)]
    return treino, teste


def main():
    # 1) Dados
    dados = SparkSession.builder.getOrCreate().table(TABELA).toPandas()
    dados["alvo"] = dados["alvo"].astype(int)
    dados[FEATURES] = dados[FEATURES].astype(float)
    treino, teste = separar_por_aluno(dados)
    y_teste = teste["alvo"]

    # 2) Treino
    modelo = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("modelo", LogisticRegression(C=C, class_weight="balanced", max_iter=3000)),
    ])
    modelo.fit(treino[FEATURES], treino["alvo"])

    # 3) Previsões no teste: modelo × baseline (regra sem ML: INDE < 6,5)
    probabilidade = modelo.predict_proba(teste[FEATURES])[:, 1]
    pred_modelo = (probabilidade >= THRESHOLD).astype(int)
    pred_baseline = (teste["inde"] < 6.5).astype(int)

    recall_modelo = recall_score(y_teste, pred_modelo)
    recall_baseline = recall_score(y_teste, pred_baseline)
    roc_auc = roc_auc_score(y_teste, probabilidade)

    meninas = teste["genero"] == "Feminino"
    diferenca_genero = abs(recall_score(y_teste[meninas], pred_modelo[meninas])
                           - recall_score(y_teste[~meninas], pred_modelo[~meninas]))

    print(f"Teste: {len(teste)} alunos | {y_teste.sum()} caíram para Quartzo")
    print(f"Baseline → sinalizou {pred_baseline.sum()} | Recall {recall_baseline:.3f}")
    print(f"Modelo   → sinalizou {pred_modelo.sum()} | Recall {recall_modelo:.3f} | ROC AUC {roc_auc:.3f}")

    # 4) Quality gate
    gate = {
        "Recall >= 0.70": recall_modelo >= 0.70,
        "ROC AUC >= 0.75": roc_auc >= 0.75,
        "Recall >= baseline": recall_modelo >= recall_baseline,
        "Diferença entre gêneros <= 0.15": diferenca_genero <= 0.15,
    }
    for regra, passou in gate.items():
        print("✅" if passou else "❌", regra)

    aprovado = all(gate.values())
    print("\n✅ PASSOU no quality gate!" if aprovado else "\n❌ NÃO PASSOU no quality gate.")

    # 5) Salvar no MLflow (passando ou não)
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment("/Users/trevelimrenan@gmail.com/passos_magicos_treino")

    with mlflow.start_run(run_name="treino_regressao_logistica"):
        mlflow.log_params({"C": C, "threshold": THRESHOLD})
        mlflow.log_metrics({
            "teste_recall": recall_modelo,
            "teste_roc_auc": roc_auc,
            "baseline_recall": recall_baseline,
            "teste_diferenca_genero": diferenca_genero,
        })
        mlflow.set_tag("quality_gate", "aprovado" if aprovado else "reprovado")

        # O endpoint vai devolver a PROBABILIDADE; quem usa aplica o threshold (0,40)
        exemplo = teste[FEATURES].head(5)
        info = mlflow.sklearn.log_model(
            modelo,
            name="modelo",
            pyfunc_predict_fn="predict_proba",
            signature=infer_signature(exemplo, modelo.predict_proba(exemplo)),
            input_example=exemplo,
        )

    # 6) Passou? Registra como @challenger
    if aprovado:
        versao = mlflow.register_model(info.model_uri, NOME_MODELO).version
        mlflow.MlflowClient().set_registered_model_alias(NOME_MODELO, "challenger", versao)
        print(f"Versão {versao} registrada como @challenger. Para produção, rode o src/promote.py")


if __name__ == "__main__":
    main()