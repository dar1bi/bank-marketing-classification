# Bank Term Deposit Prediction

## Опис задачі

Задача бінарної класифікації: передбачити, чи підпише клієнт банку строковий депозит за результатами телефонної маркетингової кампанії.

**Датасет:** Bank Marketing Dataset (UCI Machine Learning Repository)  
- 41 188 спостережень  
- 20 ознак (демографічні, поведінкові, макроекономічні)  
- цільова змінна: `y` (yes / no)  

Датасет є **сильно незбалансованим**:
- 88.7% — "no"  
- 11.3% — "yes"  

---

## Що було зроблено

### 1. Exploratory Data Analysis (EDA)

- Аналіз розподілів числових та категоріальних ознак  
- Перевірка на пропуски та дублікати  
- Виявлення замаскованих пропусків (`unknown`)  
- Аналіз кореляцій та мультиколінеарності  
- Формулювання гіпотез щодо впливу ознак  

---

### 2. Preprocessing

- Видалення ознаки `duration` (**data leakage**)  
- Групування рівнів освіти:
  - `basic.4y`, `basic.6y`, `basic.9y` → `basic`  

#### Feature engineering (4 нові ознаки):

- `pdays_clean` — дні з попереднього контакту (999 → 0)  
- `was_contacted_before` — факт попереднього контакту  
- `had_previous_contacts` — контакти в минулих кампаніях  
- `campaign_log` — логарифм кількості контактів  

#### Пайплайни:

- StandardScaler → для лінійних моделей  
- Без scaling → для дерев  
- One-Hot Encoding → для категоріальних змінних  

---

### 3. Моделі

Було протестовано:

- Logistic Regression (+ SMOTE)  
- k-Nearest Neighbors (GridSearchCV)  
- Decision Tree (RandomizedSearchCV)  
- XGBoost (RandomizedSearchCV + Hyperopt)  
- LightGBM (RandomizedSearchCV + Hyperopt)  

---

### 4. Метрики

- **Основна:** F1-score (через незбалансованість даних)  
- **Додаткова:** ROC-AUC  

---

### 5. Інтерпретація та аналіз

- Feature importance (gain)  
- SHAP-аналіз:
  - summary plot  
  - dependence plots  
  - waterfall plots  

- Аналіз помилок:
  - confusion matrix  
  - розподіл ймовірностей  
  - оптимізація threshold  

---

## Результати експериментів

| Модель | Val AUC | Val F1 | Gap |
|-------|--------|--------|------|
| Logistic Regression (balanced) | 0.8008 | 0.4648 | -0.0065 |
| Logistic Regression (SMOTE) | 0.7993 | 0.4559 | 0.0008 |
| kNN | 0.7945 | 0.3183 | 0.0206 |
| Decision Tree | 0.8102 | 0.4750 | -0.0104 |
| XGBoost (baseline) | 0.8166 | 0.4853 | 0.0049 |
| XGBoost (RandomizedSearchCV) | 0.8178 | 0.5015 | 0.0283 |
| XGBoost (Hyperopt) | 0.8080 | 0.5058 | 0.1293 |
| LightGBM (baseline) | 0.8155 | 0.5289 | 0.0068 |
| LightGBM (RandomizedSearchCV) | 0.8147 | 0.5232 | 0.0402 |
| **LightGBM (Hyperopt)** | **0.8161** | **0.5292** | **0.0076** |

---

## Висновки

**Фінальна модель:** LightGBM (Hyperopt)  
- Val AUC = 0.816  
- Val F1 = 0.529  
- Gap = 0.008  

Обрана як найкраща за балансом якості та узагальнення.

---

## Ключові інсайти

- **Макроекономіка визначає конверсію**  
  Найважливіші ознаки: `euribor3m`, `nr.employed`, `emp.var.rate`

- **Канал комунікації має значення**  
  Мобільний контакт ефективніший за стаціонарний  

- **Занадто багато контактів шкодить**  
  Більше дзвінків → нижча конверсія  

- **Feature engineering працює**  
  Нові ознаки потрапили в топ-10  

- **Тюнінг має межі**  
  Hyperopt дав мінімальний приріст  
  XGBoost → overfitting (gap 0.13)  

---

## Що можна покращити

- Feature engineering:
  - interaction features  
  - target encoding  

- Додати зовнішні макроекономічні дані  

- Балансування:
  - SMOTE / ADASYN для boosting моделей  

- Time-based validation  

- Ensemble (stacking / blending)  

---

## Структура проєкту
├── Mid_term_Project.ipynb
├── process_bank_marketing.py
├── bank-additional-full.csv (не включено)
└── README.md

---

## Висновок

Модель показує хорошу здатність до класифікації в умовах незбалансованих даних, а також дозволяє отримати інтерпретовані бізнес-інсайти. Подальші покращення можливі через оптимізацію ознак, порогу класифікації та ансамблювання моделей.
