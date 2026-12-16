"""Testes automáticos do pipeline (rodam no GitHub Actions a cada push).

Usam dados FALSOS e pequenos: não precisam do Databricks nem dos dados reais dos alunos.

Rodar localmente:  pytest -v
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Deixa a raiz do projeto visível para o Python (para achar o "src")
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.monitor import calcular_psi  # noqa: E402
from src.train import separar_por_aluno  # noqa: E402


# ---------- Dados falsos ----------

def criar_alunos_falsos(quantidade=200):
    """Cria alunos falsos. Metade aparece em dois anos (como na base real)."""
    linhas = []
    for numero in range(quantidade):
        ra = f"RA-{numero}"
        alvo = 1 if numero % 10 == 0 else 0          # 10% viram Quartzo, como na base real
        linhas.append({"ra": ra, "ano": 2022, "alvo": alvo})
        if numero % 2 == 0:                          # metade dos alunos tem uma segunda linha
            linhas.append({"ra": ra, "ano": 2023, "alvo": alvo})
    return pd.DataFrame(linhas)


# ---------- Separação treino / teste ----------

def test_separacao_nao_coloca_o_mesmo_aluno_no_treino_e_no_teste():
    treino, teste = separar_por_aluno(criar_alunos_falsos())

    alunos_nos_dois = set(treino["ra"]) & set(teste["ra"])

    assert len(alunos_nos_dois) == 0, f"Vazamento: {alunos_nos_dois}"


def test_separacao_nao_perde_nenhuma_linha():
    dados = criar_alunos_falsos()
    treino, teste = separar_por_aluno(dados)

    assert len(treino) + len(teste) == len(dados)


def test_separacao_deixa_cerca_de_20_por_cento_no_teste():
    dados = criar_alunos_falsos()
    treino, teste = separar_por_aluno(dados)

    alunos_no_teste = teste["ra"].nunique() / dados["ra"].nunique()

    assert 0.15 <= alunos_no_teste <= 0.25


# ---------- Monitoramento (PSI) ----------

def test_psi_quase_zero_quando_os_dados_sao_iguais():
    notas = pd.Series(np.random.default_rng(42).normal(7, 1, 1000))

    assert calcular_psi(notas, notas) < 0.10


def test_psi_dispara_quando_as_notas_caem():
    notas = pd.Series(np.random.default_rng(42).normal(7, 1, 1000))
    notas_piores = notas - 2

    assert calcular_psi(notas, notas_piores) > 0.25


def test_psi_funciona_com_coluna_de_zero_e_um():
    antes = pd.Series([0] * 500 + [1] * 500)       # 50% escola pública
    depois = pd.Series([0] * 100 + [1] * 900)      # 90% escola pública

    assert calcular_psi(antes, antes) < 0.10
    assert calcular_psi(antes, depois) > 0.25


# ---------- API (só roda com acesso ao Databricks) ----------

@pytest.mark.skipif(not os.getenv("DATABRICKS_HOST"), reason="sem acesso ao Databricks")
def test_api_recusa_entrada_invalida():
    from src.inference import ALUNOS, prever

    aluno_sem_inde = {coluna: valor for coluna, valor in ALUNOS[0].items() if coluna != "inde"}

    with pytest.raises(Exception):
        prever([aluno_sem_inde])