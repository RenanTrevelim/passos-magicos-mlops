"""Cliente da API: manda alunos para o endpoint e mostra o risco de cada um.

No Databricks: abra este arquivo e clique em "Run".
Dentro do Databricks não precisa de token: o login é feito automaticamente.
"""

from mlflow.deployments import get_deploy_client

ENDPOINT = "passos-magicos-risco-quartzo"
THRESHOLD = 0.40   # o mesmo do train.py

# Dois alunos inventados: um com indicadores baixos e outro com indicadores altos
ALUNOS = [
    {"inde": 5.6, "ian": 5.0, "ida": 3.8, "ieg": 6.0, "iaa": 7.0, "ips": 5.0, "ipv": 5.2,
     "defasagem": -2, "idade": 15, "fase_num": 3, "anos_no_programa": 3,
     "pedra_ano_anterior_num": 1, "tem_historico": 1, "instituicao_publica": 1},
    {"inde": 8.4, "ian": 10.0, "ida": 8.5, "ieg": 9.2, "iaa": 9.0, "ips": 7.5, "ipv": 8.3,
     "defasagem": 0, "idade": 11, "fase_num": 2, "anos_no_programa": 2,
     "pedra_ano_anterior_num": 4, "tem_historico": 1, "instituicao_publica": 1},
]

cliente = get_deploy_client("databricks")


def prever(alunos):
    """Manda os alunos para a API e devolve a chance de cada um cair para Quartzo."""
    resposta = cliente.predict(endpoint=ENDPOINT, inputs={"dataframe_records": alunos})

    # A API devolve [chance de NÃO cair, chance de cair] para cada aluno: ficamos com a segunda
    return [previsao[1] for previsao in resposta["predictions"]]


def testar_entrada_invalida(titulo, alunos):
    """Manda dados errados e confere se a API recusa."""
    try:
        prever(alunos)
        print(f"❌ {titulo}: a API ACEITOU dados errados (não deveria!)")
    except Exception as erro:
        print(f"✅ {titulo}: a API recusou, como esperado")
        print(f"   Motivo: {str(erro)[:150]}...")


def main():
    # 1) Alunos válidos
    print("=== Teste 1: alunos válidos ===")
    probabilidades = prever(ALUNOS)

    for numero, probabilidade in enumerate(probabilidades, start=1):
        sinal = "🔴 SINALIZADO" if probabilidade >= THRESHOLD else "🟢 não sinalizado"
        print(f"Aluno {numero}: {probabilidade:.1%} de chance de cair → {sinal}")

    # 2) Coluna faltando: tira o "inde" dos dois alunos
    print("\n=== Teste 2: coluna faltando ===")
    sem_inde = [{coluna: valor for coluna, valor in aluno.items() if coluna != "inde"} for aluno in ALUNOS]
    testar_entrada_invalida("Sem a coluna inde", sem_inde)

    # 3) Tipo errado: texto no lugar de número
    print("\n=== Teste 3: tipo errado ===")
    com_texto = [dict(ALUNOS[0], inde="abc")]
    testar_entrada_invalida("inde = 'abc'", com_texto)


if __name__ == "__main__":
    main()