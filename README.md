# Titanic Analytics

Projeto acadêmico desenvolvido para a disciplina de **Mineração de Dados**, com o objetivo de aplicar, na prática, as etapas de um processo de descoberta de conhecimento em dados (KDD) utilizando o dataset **Titanic - Machine Learning from Disaster**, do Kaggle.

O percurso foi executado até a geração das previsões finais: preparação do ambiente, análise exploratória, pré-processamento, comparação de algoritmos, avaliação e exportação de um arquivo de submissão. Cada etapa está registrada em um notebook próprio. Como fechamento, o projeto ganhou uma **interface interativa em Streamlit** que consulta o modelo já treinado, sem retreinar nada.

## Objetivo acadêmico

Vivenciar o ciclo completo de um projeto de mineração de dados: compreensão do problema, obtenção e entendimento dos dados, análise exploratória, pré-processamento, construção e avaliação de modelos de aprendizado de máquina, além da documentação e interpretação dos resultados.

O projeto também serve como prática de desenvolvimento em Python no VS Code, organização de projetos de ciência de dados e uso de ambientes virtuais para reprodutibilidade.

## Problema investigado

O problema central é uma **classificação binária supervisionada**:

> Quais características dos passageiros estão associadas à sobrevivência ao naufrágio do Titanic e quão bem é possível prever se um passageiro sobreviveu?

- **Variável-alvo:** `Survived` (`0` = não sobreviveu; `1` = sobreviveu).
- **Dados de treino:** `titanic/train.csv` — 891 passageiros, 12 colunas, com `Survived`.
- **Dados de teste:** `titanic/test.csv` — 418 passageiros, 11 colunas, sem `Survived`.
- **Referência de formato:** `titanic/gender_submission.csv` — 418 linhas, usado apenas como molde e checagem de sanidade.
- **Submissão gerada:** `reports/results/submission.csv` — 418 linhas, `PassengerId` e `Survived`.

Cópias idênticas dos três arquivos do Kaggle também existem em `data/raw/` (duplicatas locais, não versionadas).

## Tecnologias utilizadas

| Tecnologia | Finalidade |
| --- | --- |
| Python 3.12.10 | Linguagem principal do projeto |
| pandas 3.1.2 | Manipulação e análise de dados tabulares |
| numpy 2.5.5 | Computação numérica |
| matplotlib 3.11.2 | Visualização de dados |
| seaborn 0.13.2 | Visualizações estatísticas |
| scikit-learn 1.9.1 | Pipelines, `ColumnTransformer`, imputação, codificação, modelos e métricas |
| joblib 1.6.0 | Persistência dos pipelines treinados |
| Jupyter 1.1.1 / ipykernel 7.4.0 | Notebooks e kernels interativos |
| Streamlit 1.68.0 | Interface interativa de demonstração |
| VS Code | Ambiente de desenvolvimento |
| Git | Controle de versão |
| `.venv` | Ambiente virtual local do projeto |

As versões das dependências diretas estão fixadas em `requirements.txt`.

## Estrutura de diretórios

```text
Titanic-Analytics/
├── app.py                                # interface Streamlit (executar com: streamlit run app.py)
├── data/
│   ├── raw/                              # cópias dos CSVs do Kaggle (ignoradas pelo Git)
│   └── processed/                        # reservado; nenhum dataset processado foi gravado
├── titanic/                              # CSVs do Kaggle VERSIONADOS: fonte dos notebooks e da interface
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── notebooks/
│   ├── .gitkeep
│   ├── 01_analise_exploratoria.ipynb
│   ├── 02_preprocessamento.ipynb
│   ├── 03_modelagem.ipynb
│   └── 04_previsoes.ipynb
├── src/
│   ├── .gitkeep
│   ├── preprocessing.py                  # derivações, ColumnTransformer e divisão estratificada
│   └── inference.py                      # ponte entre a interface e o modelo_final.joblib
├── models/
│   ├── .gitkeep
│   ├── melhor_modelo.joblib              # etapa 4, ajustado em 712 linhas (gerado localmente)
│   └── modelo_final.joblib               # etapa 5, reajustado em 891 linhas (VERSIONADO)
├── reports/
│   ├── figures/                          # reservado; gráficos ficam embutidos nos notebooks
│   └── results/
│       ├── validacao_cruzada.csv
│       ├── metricas_validacao.csv
│       ├── importancia_permutacao.csv
│       └── submission.csv
├── .venv/                                # ambiente virtual (ignorado pelo Git)
├── .gitignore
├── requirements.txt
└── README.md
```

`data/processed/` e `reports/figures/` contêm apenas `.gitkeep`. O pré-processamento é executado dentro dos pipelines, e as figuras foram salvas como saídas dos notebooks, sem arquivos avulsos.

## Dados

Fonte oficial: [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data).

| Arquivo | Conteúdo |
| --- | --- |
| `train.csv` | 891 passageiros, 12 colunas, incluindo `Survived` |
| `test.csv` | 418 passageiros, 11 colunas, sem `Survived` |
| `gender_submission.csv` | Exemplo de submissão com 418 linhas |

Os arquivos foram encontrados localmente em `C:\Users\gabri\Downloads\titanic` e copiados para `data/raw/` na preparação do ambiente. Posteriormente, a pasta extraída `titanic/` foi adicionada ao workspace e passou a ser a fonte lida pelos notebooks, por descoberta dinâmica de caminho. Os hashes SHA-256 das duas localizações são idênticos: nenhum dado foi alterado, recriado ou obtido de outra fonte.

Os três CSVs de `titanic/` **fazem parte do repositório**, pois os notebooks e a interface dependem deles. Caso precise baixá-los novamente, será necessário autenticar na API do Kaggle, aceitar as regras da competição e salvar os três arquivos em `titanic/`, com esses nomes exatos.

## Etapas executadas

| # | Etapa | Artefato principal | Registro obtido |
| --- | --- | --- | --- |
| 1 | Preparação do ambiente | `.venv/`, `requirements.txt` | Python 3.12.10 e dependências instaladas no ambiente virtual |
| 2 | Análise exploratória | `notebooks/01_analise_exploratoria.ipynb` | 891 passageiros rotulados, 38,38% de sobrevivência; 177 ausências em `Age`, 687 em `Cabin` |
| 3 | Pré-processamento e engenharia de atributos | `src/preprocessing.py`, `notebooks/02_preprocessamento.ipynb` | 26 features, divisão estratificada 712/179 com `random_state=42` |
| 4 | Modelagem e avaliação | `notebooks/03_modelagem.ipynb`, `models/melhor_modelo.joblib` | 7 candidatos comparados; Gradient Boosting com ROC-AUC 0,8941 na validação cruzada e 0,8441 na validação |
| 5 | Previsões finais | `notebooks/04_previsoes.ipynb`, `models/modelo_final.joblib`, `reports/results/submission.csv` | Pipeline reajustado nos 891 registros; 418 previsões, sendo 149 de sobrevivência |
| 6 | Interface de demonstração | `app.py`, `src/inference.py` | Dashboard da EDA + formulário com `predict_proba()` do modelo já salvo |

As decisões de preparação foram tomadas a partir da EDA: mediana para `Age` e `Fare`, moda para `Embarked`, `Deck` derivado de `Cabin` com `U` para ausentes, `Title` extraído de `Name`, `FamilySize` e `IsAlone`, e one-hot com `handle_unknown="ignore"`. O `ColumnTransformer` fica dentro do `Pipeline`, de modo que nenhum parâmetro é estimado com dados de validação ou de teste.

Na modelagem, a seleção foi feita por ROC-AUC médio em validação cruzada de 5 folds, antes de abrir a validação. O Gradient Boosting venceu esse critério, embora a Regressão Logística tenha apresentado o melhor ROC-AUC na validação (0,8704 contra 0,8441); a diferença foi registrada como limitação, sem trocar o critério após ver os resultados.

## Interface Streamlit

A interface é uma camada de apresentação fina: **não treina modelo, não cria algoritmo novo e não redefine o pré-processamento**.

- Título **Titanic Analytics** e um pequeno dashboard com passageiros, sobreviventes, não sobreviventes e taxa de sobrevivência — todos calculados de `titanic/train.csv` em tempo de execução.
- Formulário com idade, sexo, classe, tarifa, `SibSp` e `Parch`.
- Botão que retorna a probabilidade de sobrevivência em porcentagem (0% a 100%) e uma barra de progresso.
- O cálculo usa `predict_proba(X)[0, 1] * 100` do `Pipeline` carregado de `models/modelo_final.joblib` (`prep` + `GradientBoostingClassifier`), via `src/inference.py`.

### Colunas esperadas e as três features fora do formulário

O pipeline espera as 9 colunas definidas em `src/preprocessing.py`: `Age`, `Fare`, `FamilySize`, `IsAlone`, `Sex`, `Pclass`, `Embarked`, `Deck` e `Title`. A interface aplica a **mesma** `engenharia_atributos()` para gerar `FamilySize`, `IsAlone`, `Deck` e a conversão de `Pclass` em texto.

O formulário não pede `Name`, `Cabin` ou `Embarked`, de onde viriam `Title`, `Deck` e `Embarked`. Para não inventar valores, essas três features são preenchidas com as **modas reais observadas em `train.csv`**, calculadas em `src/inference.py`:

| Feature | Valor usado | Origem |
| --- | --- | --- |
| `Embarked` | `S` | moda global de `train.csv` |
| `Deck` | `U` | moda global (e comportamento nativo da engenharia para `Cabin` ausente) |
| `Title` | `Miss` (feminino) / `Mr` (masculino) | moda de `Title` condicionada ao `Sex` |

**Limitação registrada:** como o formulário não coleta o nome, `Title` é uma aproximação estatística por sexo (não distingue, por exemplo, `Mrs`/`Master`). Nenhum outro valor é aproximado, e o resultado exibido é sempre a probabilidade real devolvida por `predict_proba()`. A própria interface mostra essa explicação em um painel expansível.

## Resultados e limitações

- As métricas de desempenho vêm da validação de 179 linhas da etapa 4 (modelagem). `test.csv` não possui rótulos no projeto, então não há acurácia ou ROC-AUC calculados sobre as previsões finais.
- `reports/results/submission.csv` é uma submissão gerada localmente. Não foi enviada ao Kaggle e não tem pontuação externa conhecida.
- O `gender_submission.csv` marca 152 sobreviventes; o modelo previu 149, com 55 linhas de divergência. Esse arquivo é um palpite de referência, não o gabarito.
- `models/melhor_modelo.joblib` foi ajustado em 712 linhas e `models/modelo_final.joblib` em 891. São artefatos diferentes, mantidos para não apagar o resultado da etapa 4.
- `IsAlone` é um limiar determinístico de `FamilySize` e não acrescentou informação na análise de importância por permutação; o one-hot foi aplicado sem descartar a primeira categoria. Essas escolhas estão discutidas nos notebooks 02 e 03.

## Como instalar e executar

Todos os comandos partem da **raiz do projeto** (`Titanic-Analytics/`). Os notebooks usam `Path.cwd()` para localizar `src/preprocessing.py` e `titanic/`, portanto abra o Jupyter/VS Code com essa pasta como diretório de trabalho.

### 1. Ambiente virtual e dependências

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS (bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Notebooks Jupyter

Abra o Jupyter com a raiz do projeto como diretório de trabalho e selecione o kernel do `.venv`:

```powershell
.\.venv\Scripts\jupyter.exe lab
```

```bash
source .venv/bin/activate
jupyter lab
```

A ordem de leitura/execução é `01` → `02` → `03` → `04`. Para reexecutar um notebook pela linha de comando e gravar as saídas no próprio arquivo:

```powershell
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/04_previsoes.ipynb
```

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/04_previsoes.ipynb
```

### 3. Interface Streamlit

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

```bash
source .venv/bin/activate
streamlit run app.py
```

O Streamlit abre automaticamente `http://localhost:8501`. Para encerrar, pressione `Ctrl+C` no terminal. A interface funciona mesmo se for iniciada de outra pasta: os caminhos de `src/inference.py` são ancorados no próprio arquivo (`Path(__file__)`).

## Reproduzindo em outro computador (faculdade)

Após clonar o repositório, basta criar o `.venv`, instalar `requirements.txt` e rodar `streamlit run app.py`. **Não é necessário retreinar nada**: os três CSVs em `titanic/` e o `models/modelo_final.joblib` já estão versionados.

O que **não** está no repositório e como gerar/restaurar localmente, se precisar:

| Artefato | Situação | Como obter |
| --- | --- | --- |
| `.venv/` | ignorado (correto) | `python -m venv .venv` + `pip install -r requirements.txt` |
| `data/raw/*.csv` | ignorado (cópias duplicadas) | copiar os três arquivos de `titanic/` para `data/raw/`, se quiser manter a cópia local |
| `models/melhor_modelo.joblib` | ignorado (artefato intermediário da etapa 4) | executar `notebooks/03_modelagem.ipynb` por completo |
| `reports/results/submission.csv` | **versionado** | executar `notebooks/04_previsoes.ipynb` para regerar (sobrescreve com os mesmos parâmetros) |
| `models/modelo_final.joblib` | **versionado** | executar `notebooks/04_previsoes.ipynb` para regerar, caso queira confirmar o treino |
| Gráficos | ignorados em `reports/figures/` | estão embutidos como saídas dos notebooks; reexecute os notebooks para regerar |

O notebook 04 depende de `src/preprocessing.py`, de `titanic/` e de `models/melhor_modelo.joblib` (ele lê esse artefato para conferir os hiperparâmetros). Se for executar o 04 do zero, rode antes o notebook 03 para gerar `melhor_modelo.joblib`. Ao ser executado, o 04 recria `models/modelo_final.joblib` e `reports/results/submission.csv` com os mesmos parâmetros.

Se os CSVs de `titanic/` estiverem ausentes, baixe `train.csv`, `test.csv` e `gender_submission.csv` do Kaggle (é preciso estar autenticado e ter aceito as regras da competição) e coloque-os em `titanic/` com esses nomes. Sem eles, a interface exibe uma mensagem de erro orientando a restauração.

## Organização dos arquivos e Git

O `.gitignore` exclui `.venv/`, caches Python/Jupyter, `data/raw/*.csv`, `models/*` (com exceção de `modelo_final.joblib`) e `reports/figures/*`. Consequentemente:

- **Versionados:** os quatro notebooks (com saídas e gráficos), `app.py`, `src/preprocessing.py`, `src/inference.py`, `requirements.txt`, `.gitignore`, `README.md`, os CSVs de `titanic/`, os CSVs de `reports/results/` e `models/modelo_final.joblib`.
- **Não versionados:** `.venv/`, `__pycache__/`, checkpoints de notebook, as cópias duplicadas em `data/raw/`, `models/melhor_modelo.joblib` e figuras avulsas.

A decisão de versionar `titanic/` e `modelo_final.joblib` é intencional: são os artefatos mínimos para que os notebooks e a interface funcionem diretamente após um clone, sem download autenticado nem reexecução de treino. As duplicatas e o artefato intermediário ficaram de fora para não publicar arquivos desnecessários.

**Repositório Git:** o projeto está em um repositório único nesta pasta (`Titanic-Analytics/`), com o branch `master` publicado em `https://github.com/GABRIELSchmitt01/minera-ao-de-dados`. Não utilize o repositório da pasta pessoal nem o remoto de outros projetos. O `origin` foi configurado com a URL fornecida por quem publica; nenhum endereço inventado foi utilizado.

Em outro computador, basta clonar (a pasta local terá o nome do repositório, `minera-ao-de-dados`) e seguir a seção "Como instalar e executar":

```bash
git clone https://github.com/GABRIELSchmitt01/minera-ao-de-dados.git
cd minera-ao-de-dados
```

Para enviar alterações futuras:

```bash
git push
```

## Status do projeto

- [x] Estrutura de diretórios criada
- [x] Ambiente virtual configurado e dependências instaladas
- [x] Arquivos do Kaggle disponíveis e verificados por hash
- [x] Análise exploratória documentada e executada
- [x] Pré-processamento e engenharia de atributos implementados em módulo reutilizável
- [x] Divisão estratificada treino/validação registrada
- [x] Comparação de algoritmos, ajuste de hiperparâmetros e avaliação
- [x] Modelo final treinado nos 891 registros
- [x] 418 previsões geradas e `submission.csv` validado
- [x] Interface Streamlit integrada ao `modelo_final.joblib`
- [x] Documentação de instalação, notebooks, interface e reprodução em outro computador
- [x] Configuração do remoto e publicação no GitHub (`master` em `GABRIELSchmitt01/minera-ao-de-dados`)
- [ ] Envio ao Kaggle e obtenção de pontuação externa (fora do escopo do trabalho local)
