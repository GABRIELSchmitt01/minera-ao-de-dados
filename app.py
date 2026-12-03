"""Titanic Analytics — interface de demonstração acadêmica.

Execução (a partir da pasta Titanic-Analytics):

    streamlit run app.py

A interface apenas apresenta os dados e consulta o modelo já treinado em
models/modelo_final.joblib, por meio de src/inference.py. Nenhum modelo é
treinado e nenhum pré-processamento é redefinido aqui.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parent
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import inference  # noqa: E402  (import após o ajuste de sys.path)

# Rótulos em português -> valores exatos presentes em train.csv.
SEXO = {"Masculino": "male", "Feminino": "female"}

st.set_page_config(
    page_title="Titanic Analytics",
    page_icon="🚢",
    layout="centered",
)

st.title("Titanic Analytics")
st.caption(
    "Demonstração acadêmica de Mineração de Dados · "
    "Gradient Boosting treinado sobre o dataset Titanic do Kaggle."
)

# Falta de dados ou do modelo é sinalizada antes de montar o formulário.
try:
    eda = inference.indicadores_eda()
    inference.carregar_modelo()
    referencia = inference.referencia_colunas_ausentes()
except FileNotFoundError as exc:
    st.error(f"Artefato necessário não encontrado: {exc}")
    st.info(
        "Consulte a seção 'Reproduzindo em outro computador' do README.md "
        "para gerar/restaurar os arquivos."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Dashboard da análise exploratória (valores reais de titanic/train.csv)
# ---------------------------------------------------------------------------
st.subheader("Análise exploratória · train.csv")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Passageiros", f"{eda['passageiros']:,}".replace(",", "."))
c2.metric("Sobreviventes", f"{eda['sobreviventes']:,}".replace(",", "."))
c3.metric("Não sobreviventes", f"{eda['nao_sobreviventes']:,}".replace(",", "."))
c4.metric("Taxa de sobrevivência", f"{eda['taxa_sobrevivencia']:.2f}%")

# ---------------------------------------------------------------------------
# Formulário do passageiro
# ---------------------------------------------------------------------------
st.subheader("Simular um passageiro")
with st.form("formulario_passageiro"):
    esquerda, direita = st.columns(2)
    with esquerda:
        idade = st.number_input(
            "Idade",
            min_value=0,
            max_value=100,
            value=int(eda["idade_mediana"]),
            step=1,
            help="Mediana de train.csv usada como valor inicial.",
        )
        sexo_rotulo = st.selectbox("Sexo", list(SEXO))
        classe = st.selectbox(
            "Classe",
            options=[1, 2, 3],
            index=2,
            format_func=lambda c: f"{c}ª classe",
        )
    with direita:
        tarifa = st.number_input(
            "Tarifa paga (Fare)",
            min_value=0.0,
            value=round(eda["tarifa_mediana"], 4),
            step=0.5,
            format="%.4f",
        )
        sibsp = st.number_input(
            "Irmãos/cônjuges a bordo (SibSp)",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
        )
        parch = st.number_input(
            "Pais/filhos a bordo (Parch)",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
        )
    calcular = st.form_submit_button(
        "Calcular probabilidade de sobrevivência", type="primary"
    )

# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------
if calcular:
    probabilidade = inference.probabilidade_sobrevivencia(
        idade=idade,
        sexo=SEXO[sexo_rotulo],
        classe=classe,
        tarifa=tarifa,
        sibsp=sibsp,
        parch=parch,
    )
    probabilidade = min(100.0, max(0.0, probabilidade))

    st.subheader("Resultado")
    st.metric("Probabilidade de sobrevivência", f"{probabilidade:.2f}%")
    st.progress(
        probabilidade / 100.0,
        text=f"{probabilidade:.1f}% de chance de sobreviver",
    )
    st.caption(
        "Probabilidade da classe 1 (Survived = 1), obtida com "
        "``predict_proba()`` do Gradient Boosting salvo em "
        "``models/modelo_final.joblib``."
    )

with st.expander("Como os dados do formulário são preparados"):
    titulos = referencia["titulo_por_sexo"]
    st.markdown(
        f"""
- O modelo espera as 9 colunas de `src/preprocessing.py`: `Age`, `Fare`,
  `FamilySize`, `IsAlone`, `Sex`, `Pclass`, `Embarked`, `Deck` e `Title`.
- `FamilySize = SibSp + Parch + 1`, `IsAlone` e a conversão de `Pclass` em
  texto são geradas pela **mesma** `engenharia_atributos()` usada nos notebooks.
- `Embarked`, `Deck` e `Title` não são pedidos no formulário. Para não inventar
  valores, são preenchidos com as **modas reais de `train.csv`**:
  `Embarked = '{referencia['embarked']}'`, `Deck = '{referencia['deck']}'` e
  `Title = '{titulos['female']}'` para sexo feminino ou
  `'{titulos['male']}'` para sexo masculino.
- O `ColumnTransformer` e o classificador já vêm ajustados dentro do `.joblib`;
  esta interface **não treina** nenhum modelo e não altera o pré-processamento.
- Como o formulário não coleta nome, `Title` é uma aproximação estatística.
  Essa é a única simplificação da demonstração e está registrada no README.
"""
    )

st.caption(
    "Fonte dos dados: Kaggle — Titanic: Machine Learning from Disaster. "
    "Projeto acadêmico de Mineração de Dados."
)
