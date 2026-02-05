# PRODIGY ML Task-02: Customer Segmentation using K-Means

This project is part of the **PRODIGY InfoTech Machine Learning Internship (Task-02)**.

The objective of this task is to perform **customer segmentation** using the **K-Means clustering algorithm** based on customer spending behavior.

## Dataset
- `Mall_Customers.csv`
- Contains customer data including:
  - Annual Income (k$)
  - Spending Score (1–100)

## Methodology
- Selected relevant features from the dataset
- Applied **StandardScaler** for feature scaling
- Used the **Elbow Method** to determine the optimal number of clusters
- Applied **K-Means clustering** with 5 clusters
- Visualized customer segments using a scatter plot

## Files
- `task2.py` – K-Means clustering implementation
- `Mall_Customers.csv` – Dataset

## How to Run
```bash
pip install pandas matplotlib scikit-learn
python task2.py
