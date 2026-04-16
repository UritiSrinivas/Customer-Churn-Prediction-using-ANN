# 🧠 Customer Churn Prediction using ANN

Predicting whether a customer will leave a bank using Artificial Neural Networks (ANN) on the [`Churn_Modelling.csv`](https://www.kaggle.com/datasets/shubhendra7/churn-modelling) dataset.

---

## 📁 Dataset Overview

- **Dataset Name:** `Churn_Modelling.csv`
- **Source:** [Kaggle - Churn Modelling](https://www.kaggle.com/datasets/shubhendra7/churn-modelling)
- **Total Rows:** 10,000
- **Total Features:** 14 (excluding the row index)

### 🎯 Target Variable
- `Exited`:  
  - `1`: Customer left the bank (Churned)  
  - `0`: Customer stayed

---

## 🔍 Features

| Column Name        | Description                                   |
|--------------------|-----------------------------------------------|
| RowNumber          | Row index                                     |
| CustomerId         | Unique customer ID                            |
| Surname            | Customer surname                              |
| CreditScore        | Credit score                                  |
| Geography          | Country (France, Spain, Germany)              |
| Gender             | Male / Female                                 |
| Age                | Customer age                                  |
| Tenure             | Number of years the customer has stayed       |
| Balance            | Account balance                               |
| NumOfProducts      | Number of bank products the customer uses     |
| HasCrCard          | Whether the customer has a credit card (1/0)  |
| IsActiveMember     | Whether the customer is an active member (1/0)|
| EstimatedSalary    | Estimated salary                              |
| Exited             | ✅ Target variable (churned or not)           |

---

## Workflow 
![my image](workflow.png)