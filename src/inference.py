"""Ponte entre a interface Streamlit e o modelo já treinado do projeto.

Este módulo NÃO treina outro modelo e NÃO redefine o pré-processamento:

- reutiliza ``src/preprocessing.py`` (``engenharia_atributos``, ``FEATURE_COLUMNS``
  e ``carregar_csvs``), exatamente como os notebooks 02, 03 e 04;
- carrega ``models/modelo_final.joblib``, que é um ``Pipeline`` completo com o
  ``ColumnTransformer`` e o ``GradientBoostingClassifier`` já ajustados nos
  891 registros de ``train.csv``;
- devolve ``predict_proba()[:, 1] * 100``, a probabilidade da classe 1
  (``Survived = 1``).

O formulário informa 6 campos, mas o pipeline espera as 9 colunas de
``FEATURE_COLUMNS``. As 3 que não estão no formulário (``Embarked``, ``Deck`` e
``Title``) são preenchidas com as modas **reais observadas em train.csv**, e não
com valores arbitrários: ``Title`` pela moda condicionada ao sexo, ``Embarked``
e ``Deck`` pela moda global (``Deck = 'U'`` é também o comportamento nativo da
engenharia de atributos para ``Cabin`` ausente).

Os caminhos são ancorados neste arquivo (``Path(__file__)``), e não em
``Path.cwd()``, para que a interface funcione independente da pasta de onde o
Streamlit for iniciado.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PASTA_DADOS = RAIZ / "titanic"
CAMINHO_MODELO = RAIZ / "models" / "modelo_final.joblib"

# Mesmo padrão de import usado pelos notebooks: src/ entra no sys.path.
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import preprocessing as pp  # noqa: E402  (import após o ajuste de sys.path)

ARQUIVOS_KAGGLE = ("train.csv", "test.csv", "gender_submission.csv")


@lru_cache(maxsize=1)
def carregar_modelo():
    """Carrega o Pipeline treinado. Nenhum ajuste (fit) é executado aqui."""
    if not CAMINHO_MODELO.is_file():
        raise FileNotFoundError(
            f"{CAMINHO_MODELO} não existe. Gere o artefato executando o "
            "notebook notebooks/04_previsoes.ipynb (consulte o README.md)."
        )
    return joblib.load(CAMINHO_MODELO)


@lru_cache(maxsize=1)
def carregar_treino() -> pd.DataFrame:
    """Lê titanic/train.csv, a mesma fonte usada pelos notebooks."""
    faltando = [n for n in ARQUIVOS_KAGGLE if not (PASTA_DADOS / n).is_file()]
    if faltando:
        raise FileNotFoundError(
            f"Arquivos ausentes em {PASTA_DADOS}: {', '.join(faltando)}. "
            "Baixe os três CSVs do Kaggle ou restaure a pasta titanic/ "
            "(consulte o README.md)."
        )
    return pp.carregar_csvs(PASTA_DADOS)["train"]


@lru_cache(maxsize=1)
def indicadores_eda() -> dict:
    """Números do dashboard, calculados dos dados reais de train.csv."""
    treino = carregar_treino()
    sobreviventes = int(treino[pp.TARGET].sum())
    return {
        "passageiros": int(len(treino)),
        "sobreviventes": sobreviventes,
        "nao_sobreviventes": int(len(treino)) - sobreviventes,
        "taxa_sobrevivencia": float(treino[pp.TARGET].mean() * 100),
        "idade_mediana": float(treino["Age"].median()),
        "tarifa_mediana": float(treino["Fare"].median()),
    }


@lru_cache(maxsize=1)
def referencia_colunas_ausentes() -> dict:
    """Modas reais de train.csv para Embarked, Deck e Title (por sexo)."""
    base = pp.engenharia_atributos(carregar_treino())
    titulo_por_sexo = (
        base.groupby("Sex")["Title"]
        .agg(lambda s: s.mode(dropna=True).iat[0])
        .to_dict()
    )
    return {
        "embarked": base["Embarked"].mode(dropna=True).iat[0],
        "deck": base["Deck"].mode(dropna=True).iat[0],
        "titulo_por_sexo": titulo_por_sexo,
    }


def montar_features(
    idade: float,
    sexo: str,
    classe: int,
    tarifa: float,
    sibsp: int,
    parch: int,
) -> pd.DataFrame:
    """Constrói as 9 colunas esperadas pelo pipeline usando a engenharia atual.

    ``engenharia_atributos`` é aplicada integralmente (FamilySize, IsAlone,
    Deck, Title, Pclass como texto). Como o formulário não pede Name, Cabin ou
    Embarked, as três features correspondentes são completadas com as modas
    reais de treino, em vez de valores inventados.
    """
    if sexo not in ("male", "female"):
        raise ValueError("sexo deve ser 'male' ou 'female', como em train.csv.")

    referencia = referencia_colunas_ausentes()

    bruto = pd.DataFrame(
        [
            {
                pp.ID: 0,
                pp.TARGET: 0,
                "Age": float(idade),
                "Sex": sexo,
                "Pclass": int(classe),
                "Fare": float(tarifa),
                "SibSp": int(sibsp),
                "Parch": int(parch),
                "Name": None,
                "Ticket": None,
                "Cabin": None,
                "Embarked": None,
            }
        ]
    )
    # O acessor .str do pandas exige dtype object, como no CSV original.
    for coluna in ("Name", "Ticket", "Cabin", "Embarked"):
        bruto[coluna] = bruto[coluna].astype("object")

    base = pp.engenharia_atributos(bruto)
    base["Embarked"] = referencia["embarked"]
    base["Deck"] = referencia["deck"]
    base["Title"] = referencia["titulo_por_sexo"][sexo]

    return base[pp.FEATURE_COLUMNS].copy()


def probabilidade_sobrevivencia(
    idade: float,
    sexo: str,
    classe: int,
    tarifa: float,
    sibsp: int,
    parch: int,
) -> float:
    """Probabilidade de Survived=1, em porcentagem (0 a 100)."""
    X = montar_features(idade, sexo, classe, tarifa, sibsp, parch)
    return float(carregar_modelo().predict_proba(X)[0, 1] * 100)
