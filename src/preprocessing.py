"""Pré-processamento e engenharia de atributos do Titanic Analytics.

As decisões deste módulo retomam o notebook 01_analise_exploratoria.ipynb:
891 passageiros rotulados, 38,38% de sobrevivência, 177 ausências em Age,
687 em Cabin (77,10%), 2 em Embarked, nenhuma em Fare no treino (1 em test.csv),
efeito forte de Sex e Pclass e padrão não linear de tamanho de família.

Nenhum parâmetro é estimado fora do conjunto de treinamento. As derivações de
atributos são determinísticas e podem ser aplicadas antes da divisão; imputadores,
escalador e codificador são ajustados apenas em X_train.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID = "PassengerId"
TARGET = "Survived"
RANDOM_STATE = 42
TEST_SIZE = 0.20

NUMERIC_FEATURES = ["Age", "Fare", "FamilySize", "IsAlone"]
CATEGORICAL_FEATURES = ["Sex", "Pclass", "Embarked", "Deck", "Title"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Colunas brutas que não entram na matriz de features. Name, Ticket e Cabin são
# texto de alta cardinalidade; SibSp e Parch são resumidos por FamilySize.
COLUNAS_NAO_UTILIZADAS = [ID, TARGET, "Name", "Ticket", "Cabin", "SibSp", "Parch"]

# Equivalências fixas de títulos. Não dependem de contagens dos dados.
TITULOS_EQUIVALENTES = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "the Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dona": "Rare",
    "Dr": "Rare",
    "Jonkheer": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
}


def localizar_pasta_kaggle() -> Path:
    """Encontra a pasta extraída com os três CSVs sem fixar caminho absoluto."""
    base = Path.cwd()
    candidatos = [base / "titanic"] + [p / "titanic" for p in base.parents]
    for candidato in candidatos:
        if all(
            (candidato / nome).is_file()
            for nome in ("train.csv", "test.csv", "gender_submission.csv")
        ):
            return candidato.resolve()
    raise FileNotFoundError("Pasta extraída do Kaggle não localizada.")


def carregar_csvs(pasta: Path | None = None) -> dict[str, pd.DataFrame]:
    """Lê os arquivos originais em modo somente leitura."""
    pasta = pasta or localizar_pasta_kaggle()
    return {
        "train": pd.read_csv(pasta / "train.csv"),
        "test": pd.read_csv(pasta / "test.csv"),
        "gender_submission": pd.read_csv(pasta / "gender_submission.csv"),
    }


def engenharia_atributos(df: pd.DataFrame) -> pd.DataFrame:
    """Cria atributos derivados por regras fixas, sem estatísticas da amostra.

    - FamilySize = SibSp + Parch + 1 (EDA: sozinhos 30,35%, famílias 2-4 57,88%).
    - IsAlone sinaliza o grupo de 537 passageiros sozinhos.
    - Deck usa a primeira letra de Cabin; 'U' representa os 687 desconhecidos.
    - Title recupera o tratamento do nome e agrupa títulos raros.
    - Pclass vira texto para ser codificado como categoria ordinal discreta.
    """
    out = df.copy()

    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["Deck"] = out["Cabin"].str[0].fillna("U")
    out["Title"] = (
        out["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    )
    out["Title"] = out["Title"].replace(TITULOS_EQUIVALENTES)
    out["Pclass"] = out["Pclass"].astype(str)

    return out


def construir_preprocessador() -> ColumnTransformer:
    """Monta o ColumnTransformer. O ajuste acontece depois, apenas em X_train.

    Numéricas: mediana (robusta à assimetria de Fare e Age) + padronização.
    Categóricas: moda + one-hot com categorias desconhecidas ignoradas, o que
    permite aplicar o mesmo transformador a test.csv sem revelar seus valores.
    """
    numericas = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categoricas = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numericas, NUMERIC_FEATURES),
            ("cat", categoricas, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def separar_treino_validacao(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Divisão estratificada 80/20 de train.csv.

    Retorna X_train, X_val, y_train, y_val, ids_train, ids_val. Survived sai
    apenas como alvo; PassengerId fica separado para rastrear passageiros.
    """
    if TARGET not in df.columns:
        raise ValueError("A divisão estratificada exige a coluna Survived.")

    base = engenharia_atributos(df)
    X = base[FEATURE_COLUMNS].copy()
    y = base[TARGET].astype(int)
    ids = base[ID].copy()

    if TARGET in X.columns or ID in X.columns:
        raise ValueError("Survived e PassengerId não podem ser features.")

    return train_test_split(
        X, y, ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def ajustar_e_transformar(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    preprocessador: ColumnTransformer | None = None,
):
    """Ajusta no treino e transforma treino e validação com os mesmos parâmetros."""
    preprocessador = preprocessador or construir_preprocessador()
    nomes = preprocessador.fit(X_train).get_feature_names_out()

    treino = pd.DataFrame(
        preprocessador.transform(X_train), columns=nomes, index=X_train.index
    )
    validacao = pd.DataFrame(
        preprocessador.transform(X_val), columns=nomes, index=X_val.index
    )
    return treino, validacao, preprocessador


def parametros_aprendidos(preprocessador: ColumnTransformer) -> dict:
    """Expõe o que foi estimado em X_train, para conferência de vazamento."""
    num = preprocessador.named_transformers_["num"]
    cat = preprocessador.named_transformers_["cat"]
    return {
        "medianas_numericas": dict(
            zip(NUMERIC_FEATURES, num.named_steps["imputer"].statistics_.tolist())
        ),
        "modas_categoricas": dict(
            zip(CATEGORICAL_FEATURES, cat.named_steps["imputer"].statistics_.tolist())
        ),
        "medias_scaler": dict(
            zip(NUMERIC_FEATURES, num.named_steps["scaler"].mean_.tolist())
        ),
        "categorias_onehot": cat.named_steps["onehot"].categories_,
        "n_features_saida": len(preprocessador.get_feature_names_out()),
    }


def transformar_novos_dados(
    df: pd.DataFrame, preprocessador: ColumnTransformer
) -> pd.DataFrame:
    """Aplica um transformador já ajustado a dados novos (ex.: test.csv).

    Reservado para a etapa de previsão: não gera saídas nem usa Survived.
    """
    base = engenharia_atributos(df)
    nomes = preprocessador.get_feature_names_out()
    return pd.DataFrame(
        preprocessador.transform(base[FEATURE_COLUMNS]),
        columns=nomes,
        index=df.index,
    )
