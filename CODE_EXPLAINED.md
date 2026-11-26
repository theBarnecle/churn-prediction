# Code explained (in plain language)

Read this before your presentation. It explains what each part does and why, and lists the questions examiners usually ask.

---

## The big picture

```
CSV data  →  clean  →  charts (EDA)  →  split 80/20  →  train 2 models  →  compare  →  save best  →  web app uses it
```

There are only **two code files**:
- `src/train.py` learns from the data and saves a model.
- `app.py` loads that saved model and makes predictions for new customers.

---

## `src/train.py`, step by step

### 1. `load_and_clean()`
- **Reads the CSV** with pandas, so the data becomes a table (a "DataFrame").
- **Fixes `TotalCharges`**: it's stored as text, and 11 customers have a blank value because they're brand new and haven't been billed. We convert it to numbers and fill the blanks with 0.
- **`SeniorCitizen`** is 0/1, so we change it to No/Yes to match the other columns.
- **Drops `customerID`**: an ID number can't predict anything.
- **Turns `Churn` into 1/0**: models need numbers, so 1 = left, 0 = stayed.

### 2. `make_eda_charts()`
EDA = **Exploratory Data Analysis**, which means looking at the data before modelling. It saves 6 charts to `reports/figures/`:
1. How many left vs stayed (the data is **imbalanced**: 26.5% left)
2. Churn by contract type: month-to-month is by far the worst
3. Churn by payment method: electronic check is the worst
4. Churn by internet service: fiber optic is the worst
5. Tenure histogram: new customers leave most
6. Monthly charges box plot: leavers pay more

### 3. `train_test_split(...)`
- **80%** of customers are used to *learn*, and **20%** are hidden away to *test*.
- Why? To check that the model works on customers it has **never seen**, not just memorised ones.
- `stratify=y` keeps the same 26.5% churn ratio in both parts.
- `random_state=42` makes the split the same every run, so results are repeatable.

### 4. `build_pipeline()`
A **Pipeline** chains the preparation steps and the model together:
- **`StandardScaler`** on numbers: puts tenure (0–72) and charges (0–8,000) on the same scale so big numbers don't dominate.
- **`OneHotEncoder`** on text columns: turns "Contract = One year" into separate 0/1 columns, because models only understand numbers.
- Then the **model**.

Why a pipeline? The app can pass in raw details ("Month-to-month", 70.0, ...) and the pipeline does all the conversion automatically, exactly the way it was done during training.

### 5. The two models
| Model | How it thinks (simple version) |
|---|---|
| **Logistic Regression** | Gives each factor a weight (+ raises risk, – lowers risk), adds them up, and converts the total to a probability from 0 to 100%. Simple and easy to explain. |
| **Random Forest** | Builds 300 decision trees ("if contract = monthly and tenure < 6 then..."), each on a random slice of data, then takes a vote. Captures more complex patterns. |

**`class_weight="balanced"`**: only about 1 in 4 customers leave. Without this, a lazy model could predict "stays" for everyone and still be 73% "accurate". This setting makes mistakes on leavers count more.

### 6. `evaluate()`: the metrics
Based on the confusion matrix (`07_confusion_matrix.png`):

| Metric | Meaning | Our score |
|---|---|---|
| **Accuracy** | % of all predictions that were right | 75% |
| **Precision** | Of customers we *flagged* as leaving, how many really left | 52% |
| **Recall** | Of customers who *really* left, how many we caught | **79%** |
| **F1** | Balance of precision and recall | 0.63 |
| **ROC-AUC** | How well the model ranks risky customers above safe ones (0.5 = random guessing, 1.0 = perfect) | **0.84** |

We pick the best model by ROC-AUC. Both scored 0.842, so the Random Forest was chosen (it also had slightly higher accuracy and F1).

### 7. `save_feature_importance()`
Plots the Logistic Regression weights (`08_feature_importance.png`). Orange bars raise churn risk and blue bars lower it. This answers "**why** do customers leave?"

### 8. `joblib.dump(...)`
Saves the trained pipeline to `models/churn_model.joblib`, so the app doesn't need to retrain every time.

---

## `app.py`
- **Streamlit** turns a Python script into a web page, with no HTML needed.
- `@st.cache_resource` loads the model only once.
- The **sidebar** has a dropdown or slider for every column the model was trained on. Column names must match the training data exactly.
- `pipeline.predict_proba(customer)[0, 1]` gives the **probability the customer leaves**.
- Risk bands: **≥70% high**, **40–70% medium**, **<40% low**, each with a suggested business action.
- "Risk factors" are plain-language reasons based on what the EDA charts showed.

---

## Likely viva / presentation questions

**Q: Why did you choose this problem?**
Churn directly costs companies money, and predicting it lets them act early. Keeping a customer is cheaper than getting a new one.

**Q: Why is accuracy not enough?**
The data is imbalanced (73% stay). A model that always says "stays" would be 73% accurate but useless. Recall and ROC-AUC show whether we actually catch leavers.

**Q: Why is precision only 52%?**
We deliberately traded precision for recall. Sending a discount to someone who would have stayed is cheap; losing a customer is expensive.

**Q: Why scale and one-hot encode?**
Models need numbers on similar scales. One-hot encoding converts categories to 0/1 without implying an order.

**Q: What's overfitting, and how did you avoid it?**
Overfitting is memorising the training data instead of learning general patterns. We test on a held-out 20%, and we limit the forest's tree depth (`max_depth=8`).

**Q: Biggest insight?**
Contract type. Month-to-month customers churn at 42.7% vs 2.8% for two-year contracts, so pushing customers onto longer contracts is the strongest lever.

**Q: The chart shows MonthlyCharges *lowering* risk, but leavers pay more. Why?**
MonthlyCharges, TotalCharges and tenure are strongly linked (total ≈ monthly × months), so the model splits their effect between them. The weights only make sense together, which is why the box plot in chart 6 is the clearer evidence that high bills mean higher churn. This is called **multicollinearity**.

**Q: What would you improve?**
See *Future scope* in the README: XGBoost, hyperparameter tuning, SHAP explanations, batch CSV upload, and cloud deployment.
