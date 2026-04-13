# ⚡ Electricity Theft Detection using Hybrid ML Model

## 🚀 Overview

Electricity theft is a major issue for power distribution companies, leading to huge financial losses.
This project presents a **machine learning-based system** to detect electricity theft using customer consumption patterns.

The system uses a **Hybrid XGBoost + Elephant Herding Optimization (EHO)** model and compares it with a **Logistic Regression baseline**.

---

## 🧠 Key Features

* 📊 Advanced Feature Engineering (15+ features)
* ⚖️ SMOTE for handling imbalanced data
* 🚀 Hybrid Model: XGBoost + EHO Optimization
* 📉 Baseline Comparison (Logistic Regression)
* 📈 Performance Visualization (Charts & Metrics)
* 🌐 Interactive Web App using Streamlit

---

## 📁 Dataset

* 👥 25,863 customers
* 📅 26 electricity consumption features
* 🆔 `CONS_NO` → Customer ID
* 🎯 `FLAG` →

  * 0 = Normal
  * 1 = Theft

---

## ⚙️ Tech Stack

* Python
* Scikit-learn
* XGBoost
* Imbalanced-learn (SMOTE)
* Pandas, NumPy
* Matplotlib, Seaborn
* Streamlit

---

## 📊 Model Performance

| Model                  | Accuracy | F1 Score | Recall | Precision |
| ---------------------- | -------- | -------- | ------ | --------- |
| 🔵 Hybrid XGB + EHO    | 87.74%   | 87.30%   | 84.27% | 90.54%    |
| 🔴 Logistic Regression | 61.38%   | 58.82%   | 55.17% | 63.00%    |

---

## 🏗️ Project Structure

```
electricity-theft-detection/
│── app.py
│── electricity_theft_detection.py
│── datasetsmall.csv
│── requirements.txt
│── README.md
```

---

## 📦 Installation

```bash
git clone https://github.com/yourusername/electricity-theft-detection.git
cd electricity-theft-detection
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

Then open:
👉 http://localhost:8501

---

## 📊 Features of the Web App

* Upload your dataset (CSV)
* Run theft detection pipeline
* View:

  * Model performance metrics
  * Confusion matrix
  * Feature importance
  * EHO convergence graph
* See detected theft customers

---

## 🧪 Methodology

1. Data Preprocessing
2. Feature Engineering
3. SMOTE (Class Balancing)
4. Feature Selection (XGBoost)
5. Model Training
6. EHO Optimization
7. Evaluation & Comparison

---

## 🔍 Key Insights

* Hybrid model significantly outperforms baseline
* Feature engineering plays a major role
* EHO improves model tuning effectively
* High precision reduces false theft alerts

---

## 🚧 Future Improvements

* Real-time smart meter integration
* Deep learning models (LSTM for time series)
* Cloud deployment (AWS / Streamlit Cloud)
* Explainable AI for decision transparency

---

## 👨‍💻 Authors

* **Akshay S**
* **Mohammed Faiz Y**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!

