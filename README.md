# deteccao-fraudes-transacoes-credito-python
# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto prático em Python desenvolvido no bootcamp da DIO para detectar fraudes em transações reais de cartão de crédito, lidando com dados fortemente desbalanceados e explicando as decisões do modelo com **SHAP**.

## 1. O Problema e por que a Acurácia Engana

O dataset utilizado (`creditcard.csv`) é carregado diretamente via link (sem necessidade de subir o arquivo no repositório, pois ultrapassa 100 MB):

- **Link da base:** `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
- **Total:** `284.807` transações (`284.315` normais e apenas `492` fraudes)
- **Variáveis:** `Time` (momento), `Amount` (valor), `V1` a `V28` (transformadas por PCA por privacidade) e `Class` (`0` = normal, `1` = fraude)

Como apenas **0,17%** das transações são fraude (`99,83%` são normais), um modelo que respondesse *"não é fraude"* para tudo teria quase 100% de acurácia sem detectar nenhuma fraude. Por isso, a avaliação foca na **classe de fraude (`Class = 1`)** com:

- **Recall:** de todas as fraudes reais, quantas o modelo encontrou.
- **Precisão:** dos alertas emitidos como fraude, quantos eram fraude de verdade.
- **F1:** equilíbrio entre precisão e recall.

## 2. Preparação dos Dados

1. Criação da coluna `Amount_log` com `np.log1p(df["Amount"])` para suavizar valores extremos.
2. Remoção de `Class` (variável-alvo) e `Amount` (substituída por `Amount_log`), resultando em **30 variáveis**.
3. Separação em **treino (80%)** e **teste (20%)** com `stratify=y` e `random_state=42`, preservando **0,17%** de fraudes em ambos:
   - **Treino:** `227.845` transações (`394` fraudes)
   - **Teste:** `56.962` transações (`98` fraudes)
4. Padronização com `StandardScaler` ajustado **apenas no treino** (`fit_transform`) e aplicado ao teste (`transform`), evitando vazamento de dados (*data leakage*).

## 3. Comparação entre Modelos (classe de fraude)

| Modelo | Precisão | Recall | F1 | AUC (ROC) | AP (Precisão-Recall) | Acurácia |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (baseline) | 0.8312 | 0.6531 | 0.7314 | 0.9595 | 0.7386 | 0.9992 |
| Random Forest (`class_weight="balanced"`) | 0.9605 | 0.7449 | 0.8391 | 0.9529 | 0.8543 | 0.9995 |
| **XGBoost (`scale_pos_weight`)** | **0.8710** | **0.8265** | **0.8482** | **0.9726** | **0.8791** | **0.9995** |

- Na **curva ROC**, os três modelos ficam muito próximos (`AUC` entre `0.95` e `0.97`).
- Na **curva Precisão-Recall** (mais adequada para dados desbalanceados), o **XGBoost** se destaca claramente (`AP = 0.8791`), oferecendo o melhor equilíbrio entre pegar fraudes (**81 de 98**) e evitar alarmes falsos (**87,1%** de precisão).

## 4. Pipeline, GridSearchCV e Limiar de Decisão

Foi criado um `Pipeline` (`StandardScaler` + `LogisticRegression`) e testados hiperparâmetros com `GridSearchCV` (`cv=3`, `scoring="recall"`).

- **Melhores parâmetros:** `{'model__C': 1, 'model__class_weight': 'balanced'}`
- **Recall médio (validação cruzada):** `0.9163`

Comparação de limiares no conjunto de teste:

| Limiar | Precisão | Recall | F1 | Fraudes pegas (de 98) |
| :---: | :---: | :---: | :---: | :---: |
| 0.5 | 0.0603 | 0.9184 | 0.1131 | 90 |
| 0.3 | 0.0262 | 0.9184 | 0.0510 | 90 |

**Conclusão sobre o limiar:** otimizar apenas pelo `recall` fez a Regressão Logística balanceada gerar muitos falsos positivos (precisão caiu para **6%** em `0.5` e **2,6%** em `0.3`, sem encontrar nenhuma fraude adicional). Por isso, para um cenário real equilibrado, o **XGBoost com limiar padrão (`0.5`)** foi mantido como melhor modelo.

## 5. Explicabilidade (Importância das Variáveis e SHAP)

- **Top 5 variáveis no XGBoost:** `V14` (próxima de `0.60`), `V4`, `V12`, `V8` e **`Amount_log`** (criada na preparação dos dados).
- **Visão global (SHAP beeswarm):** confirmou o peso elevado de variáveis como `V12`, `V11`, `V10`, `V3`, `Time`, `V8` e `V16` na separação entre fraude e transação normal.
- **Explicação individual (SHAP waterfall):** em uma fraude real corretamente detectada (pontuação saindo de `E[f(X)] = -0.283` para `f(x) = 10.786`), os maiores empurrões para fraude foram **`V14` (`+7.02`)**, **`V10` (`+2.16`)**, **`V12` (`+1.25`)** e **`V7` (`+1.18`)**, enquanto `V8` (`-0.82`) e `V23` (`-0.75`) puxaram levemente na direção oposta.

## 6. O que mudei em relação à aula

1. **Divisão treino/teste `80/20` em vez de `70/30`:** adotei o padrão clássico de Machine Learning (`test_size=0.2`) para disponibilizar mais exemplos reais de fraude durante o treino (`394` fraudes no treino).
2. **`scale_pos_weight` no XGBoost:** compensou o desbalanceamento no XGBoost de forma análoga ao `class_weight="balanced"` do Random Forest.
3. **Padronização sem vazamento de dados:** `StandardScaler` ajustado exclusivamente no conjunto de treino antes de transformar o teste.
4. **Tabela comparativa consolidada:** adição de uma tabela resumida para comparar lado a lado Precisão, Recall, F1 e total de fraudes detectadas.
5. **Explicabilidade no modelo vencedor:** uso do `SHAP` atualizado (`--upgrade shap`) aplicado ao XGBoost, com visão global e explicação individual.

## 7. Como Executar

1. Abra o arquivo `deteccao-fraudes-transacoes-credito-python.ipynb` no **Google Colab**.
2. Clique em **Ambiente de execução → Executar tudo**.
3. O dataset será carregado automaticamente pelo link oficial (não é necessário baixar arquivos).
