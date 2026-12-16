"""
PROMOÇÃO DO MODELO PARA PRODUÇÃO - Risco de Pedra Quartzo

Como rodar no Databricks: abra este arquivo e clique em "Run".

É o "botão de aprovar":
    1. Pega o modelo @challenger (registrado pelo src/train.py quando passa no gate)
    2. Confere se ele passou mesmo no quality gate
    3. Mostra as métricas dele ao lado do @champion atual
    4. Dá o apelido @champion para ele → a partir daí, é ele que vai para produção

Rollback (voltar uma versão antiga): troque VERSAO_PARA_PROMOVER por um número
(ex.: VERSAO_PARA_PROMOVER = 1) e rode de novo.
"""

import mlflow

NOME_MODELO = "workspace.passos_magicos.modelo_risco_quartzo"

# None = promove o @challenger | um número = promove essa versão (rollback)
VERSAO_PARA_PROMOVER = None


def buscar_por_apelido(cliente, apelido):
    """Devolve a versão do modelo que tem esse apelido, ou None se nenhuma tiver."""
    try:
        return cliente.get_model_version_by_alias(NOME_MODELO, apelido)
    except Exception:
        # O MLflow dá erro quando o apelido ainda não existe (ex.: primeira vez)
        return None


def mostrar_versao(cliente, titulo, versao):
    """Mostra o resultado do gate e as métricas de teste de uma versão."""
    run = cliente.get_run(versao.run_id)
    metricas = run.data.metrics

    print(f"\n--- {titulo}: versão {versao.version} ---")
    print(f"Quality gate:    {run.data.tags.get('quality_gate')}")
    print(f"Recall (teste):  {metricas.get('teste_recall', 0):.3f}")
    print(f"ROC AUC (teste): {metricas.get('teste_roc_auc', 0):.3f}")
    print(f"Baseline recall: {metricas.get('baseline_recall', 0):.3f}")


def main():
    mlflow.set_registry_uri("databricks-uc")   # os modelos estão no Unity Catalog
    cliente = mlflow.MlflowClient()

    # 1) Qual versão vai ser promovida?
    if VERSAO_PARA_PROMOVER is None:
        candidato = buscar_por_apelido(cliente, "challenger")

        if candidato is None:
            print("❌ Não existe nenhum @challenger.")
            print("Rode o src/train.py: ele só registra o modelo quando passa no quality gate.")
            return
    else:
        candidato = cliente.get_model_version(NOME_MODELO, str(VERSAO_PARA_PROMOVER))

    # 2) Segurança: só promove modelo aprovado no quality gate
    run_candidato = cliente.get_run(candidato.run_id)

    if run_candidato.data.tags.get("quality_gate") != "aprovado":
        print(f"❌ A versão {candidato.version} não passou no quality gate. Promoção cancelada.")
        return

    # 3) Mostrar o candidato ao lado do @champion atual
    champion_atual = buscar_por_apelido(cliente, "champion")

    mostrar_versao(cliente, "Candidato", candidato)

    if champion_atual is None:
        print("\n--- @champion atual: nenhum (esta é a primeira promoção) ---")
    else:
        mostrar_versao(cliente, "@champion atual", champion_atual)

        if champion_atual.version == candidato.version:
            print(f"\nA versão {candidato.version} já é o @champion. Nada a fazer.")
            return

    # 4) Promover: o apelido @champion vai para o candidato
    cliente.set_registered_model_alias(NOME_MODELO, "champion", candidato.version)

    print(f"\n✅ Versão {candidato.version} promovida a @champion. Ela agora é o modelo de produção.")

    if champion_atual is not None:
        print(f"Para voltar à versão anterior: coloque VERSAO_PARA_PROMOVER = {champion_atual.version} e rode de novo.")


if __name__ == "__main__":
    main()