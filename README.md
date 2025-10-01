# 🚀 Desafio de Previsão de Sucesso de Startups
Imagine que você foi contratado por uma das maiores aceleradoras do mundo. Sua missão? Desenvolver um modelo preditivo capaz de identificar quais startups apresentam maior probabilidade de se tornarem casos de sucesso no mercado.

A aceleradora, que já lançou unicórnios e empresas líderes globais, busca otimizar seus investimentos e estratégias de aceleração, apostando nas startups certas e maximizando o impacto econômico.

Você receberá uma base de dados com centenas de startups, incluindo informações sobre:

- 📈 Histórico de captação de recursos
- 🌍 Localização
- 🏭 Setor de atuação
- 🔗 Conexões estratégicas
- 🏆 Marcos alcançados
- Seu desafio será usar esses dados para prever se uma startup terá sucesso ou não.

## 🎯 Objetivo
Criar um modelo de machine learning que preveja, com boa acurácia, se uma startup será bem-sucedida.
Essa previsão apoiará investidores e aceleradoras na tomada de decisões mais estratégicas.

## 📊 Dados Disponíveis
A base contém informações de startups em arquivos separados para treino e teste:

- train.csv → conjunto de treinamento com startups + variável alvo (labels)
- test.csv → conjunto de teste (sem a coluna alvo)
- sample_submission.csv → modelo de submissão esperado

## 🎓 Atividade Individual de Predição
Nesta atividade, cada participante terá acesso ao mesmo conjunto de dados estruturado, representando um problema real de predição.
O desafio consiste em desenvolver modelos capazes de gerar previsões precisas, que serão avaliadas de acordo com uma métrica específica definida pelos professores.

⚙️ Correção
A correção será realizada automaticamente pela plataforma Kaggle, com base nos padrões de submissão definidos na competição.

👉 Atenção: é fundamental que todas as submissões sigam exatamente o formato estabelecido, pois qualquer desvio pode resultar em erro ou desclassificação.

Em situações específicas (como inconsistências, problemas técnicos ou suspeitas de irregularidade), a correção poderá ser revisada manualmente pelos professores.

# Contexto  

Este conjunto de dados reúne informações reais sobre startups de diferentes setores, incluindo histórico de rodadas de investimento, valores captados, localização e áreas de atuação.  

O objetivo é prever se uma **startup terá sucesso (ativa/adquirida) ou insucesso (fechada)** com base nessas variáveis.  

A base foi adaptada para fins acadêmicos: identificadores, colunas que poderiam gerar vazamento e valores inconsistentes foram removidos. Alguns campos podem conter valores ausentes (`NaN`), refletindo casos em que o evento não ocorreu ou não foi registrado.  

Mais do que buscar o melhor desempenho, este desafio incentiva os participantes a explorar técnicas de **pré-processamento, seleção de variáveis e modelagem preditiva** aplicadas ao empreendedorismo e inovação.  

---

# Visão geral  

- **Tarefa**: Classificação binária – prever labels (sucesso/insucesso da startup).  
- **Linhas**: 923  
- **Colunas**: 32  

### Observações gerais
- Colunas `age_*` podem ter `NaN` (evento não ocorreu).  
- `category_code` é uma variável categórica bruta.  
- As demais *dummies* são binárias `0/1`.  

---

# Variável alvo  

- **labels** | `int64` | Target | Indicador de sucesso | {0, 1}  
  - `1` = sucesso (ativa/adquirida)  
  - `0` = fechada  

Distribuição:  
- **1 (sucesso)** → 597 startups (~64,7%)  
- **0 (insucesso)** → 326 startups (~35,3%)  

👉 A base está moderadamente desbalanceada, mas adequada para modelagem preditiva.  

---

# Descrição das variáveis  

### Idades relativas (anos desde a fundação até o evento)  
- `age_first_funding_year` | float64 | Anos até o primeiro funding | ≥ 0 ou NaN  
- `age_last_funding_year` | float64 | Anos até o último funding | ≥ 0 ou NaN  
- `age_first_milestone_year` | float64 | Anos até o primeiro milestone | ≥ 0 ou NaN (muitos NaN)  
- `age_last_milestone_year` | float64 | Anos até o último milestone | ≥ 0 ou NaN (muitos NaN)  

---

### Estrutura, histórico e escala de captação  
- `relationships` | int64 | Contagem de relações (fundadores, executivos, investidores) | ≥ 0  
- `funding_rounds` | int64 | Número de rodadas de captação | ≥ 0  
- `funding_total_usd` | float64 | Total captado (USD) | Outliers suavizados (IQR → valores extremos viraram NaN)  
- `milestones` | int64 | Contagem de marcos relevantes | ≥ 0  
- `avg_participants` | float64 | Média de investidores por rodada | ≥ 0  

---

### Localização (dummies de estado – binárias)  
Representam o estado onde a startup está sediada (substituem `state_code`, removida para evitar redundância).  

- `is_CA`, `is_NY`, `is_MA`, `is_TX`, `is_otherstate` | int64 | {0,1}  

---

### Setor/mercado (categórica + dummies)  
- `category_code` | object | Setor principal declarado | string | Requer encoding (One-Hot/Target).  
- *Dummies já disponíveis*:  
  - `is_software`, `is_web`, `is_mobile`, `is_enterprise`,  
  - `is_advertising`, `is_gamesvideo`, `is_ecommerce`,  
  - `is_biotech`, `is_consulting`, `is_othercategory` | int64 | {0,1}  

📌 Você pode manter `category_code` (e fazer o encoding) ou trabalhar apenas com as dummies já disponíveis.  

---

### Sinalizadores de financiamento (rodadas e tipos)  
- `has_VC` | int64 | Recebeu venture capital? | {0,1}  
- `has_angel` | int64 | Recebeu investimento angel? | {0,1}  
- `has_roundA`, `has_roundB`, `has_roundC`, `has_roundD` | int64 | Teve a respectiva rodada? | {0,1}  

---

# Observações e políticas de dados  

- **Faltantes (`NaN`)**: principalmente em `age_*` e outliers de `funding_total_usd` → tratar no pipeline (ex.: imputação por mediana ou uso de modelos robustos).  
- **Escalas**: variáveis como `funding_total_usd`, `relationships`, `funding_rounds` e `avg_participants` têm ordens de grandeza diferentes → recomenda-se normalização/padronização (`StandardScaler`) em modelos lineares.  
- **Vazamento evitado**: colunas como `status`, `closed_at`, `is_top500`, datas cruas e identificadores foram removidas.  
- **Balanceamento**: verificar a proporção de labels ao treinar; se necessário, usar `class_weight`, *threshold tuning* ou métricas robustas (AUC/F1).  

---

# Arquivos  

- **train.csv** → dados de treino  
- **test.csv** → dados de teste  
- **sample_submission.csv** → exemplo de submissão em formato correto  


## Regras do Campeonato 
- Utilize seu e-mail do Inteli na competição, para que a gente possa identificar você e sua entrega. Sua participação deve ser individual! 
- Utilize Python e apenas as bibliotecas padrão do módulo: Numpy, Pandas, ScikitLearn. Encorajamos o uso de bibliotecas de visualização e gráficos para fortalecer suas análises e justificar suas escolhas. Para isso, utilize bibliotecas como: Matplotlib, Seaborn e/ou Plotly. 
- Não é permitido utilizar outras bibliotecas! Caso queira implementar algoritmos mais avançados, deverá fazê-lo apenas com as ferramentas permitidas. Não é permitido usar dados externos além do fornecido.
