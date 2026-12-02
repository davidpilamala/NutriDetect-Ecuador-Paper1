# NutriScan Ecuador

**Hyperparameter Optimization in Machine Learning Models for Automated Nutritional Status Assessment in Ecuadorian Children**

Presented at IEEE COLCOM 2026 (Paper ID 115).

**Authors:** David Alexander Pilamala, Alexandra Macarena Flores, Víctor José Huilca

**Institution:** Escuela Superior Politécnica de Chimborazo (ESPOCH), Morona Santiago Campus

## Description

This repository contains the code, data and dashboard of the study. A three-phase pipeline (CRISP-DM) was applied to ENDI 2022 and 2023–2024 data (27,511 children aged 24–59 months):

1. Multi-output regression of WHO z-scores (HAZ, WAZ, WHZ)
2. WHO rule-based classification (−2 SD threshold)
3. Supervised binary classification of nutritional risk

XGBoost with the optimal configuration (n_estimators = 500, max_depth = 8) achieved the best performance.

## Repository contents

- `paper2_hyperparameter_optimization_child_malnutrition.ipynb`: experiments notebook
- `Dataset_ENDI_2022_2023_UNIDO.csv` and `diccionario_variables.md`: dataset and variable dictionary
- `app.py` and `modelos/`: NutriScan dashboard (Streamlit) and trained models
- `requirements.txt`: dependencies

## Run the dashboard locally

```
pip install -r requirements.txt
streamlit run app.py
```

> This tool provides support and does not replace the judgment of a health professional.
