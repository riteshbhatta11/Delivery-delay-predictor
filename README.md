# Delivery-delay-predictor
# 🚚 E-Commerce Shipping Delay Prediction & Interactive Simulator

An end-to-end machine learning pipeline and interactive Jupyter simulator designed to predict whether e-commerce shipments will arrive on time or experience delays. Built using Python, `scikit-learn`, and `ipywidgets`.

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Features](#-features)
- [Dataset](#-dataset)
- [Model Architecture & Performance](#-model-architecture--performance)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Interactive Simulator Guide](#-interactive-simulator-guide)

---

## 🌟 Overview
On-time delivery is a critical driver of customer satisfaction in e-commerce. This project ingests order, product, and logistics metadata to classify shipments as **On Time (`0`)** or **Delayed (`1`)**. Beyond offline model evaluation, the notebook provides a real-time **Interactive Delivery Delay Simulator** allowing logistics teams to test "what-if" scenarios by adjusting shipment parameters and probability alert thresholds.

---

## ✨ Features
- **Automated Data Ingestion with Fallback:** Automatically fetches the Kaggle dataset (`prachi13/e-commerce-shipping-data`) via `kagglehub`. If Kaggle API credentials are unavailable or offline, seamlessly generates a realistic 6,000-row synthetic fallback dataset so the notebook runs out-of-the-box without interruption.
- **Robust Preprocessing Pipeline:** Uses `scikit-learn`'s `ColumnTransformer` and `Pipeline` with median/most-frequent imputation, `StandardScaler` for numerical features, and `OneHotEncoder` for categorical variables.
- **Class-Balanced Modeling:** Trains a `RandomForestClassifier` configured with `class_weight="balanced"` to prevent bias toward the majority class.
- **Comprehensive Evaluation:** Outputs a full classification report (Precision, Recall, F1-Score), ROC-AUC, PR-AUC, and a Seaborn Confusion Matrix heatmap.
- **Interactive Widget UI:** Embedded `ipywidgets` dashboard to simulate custom orders and dynamically adjust the delay alert cutoff threshold.

---

## 📊 Dataset
The model utilizes the **E-Commerce Shipping Data** schema containing 11 predictor features and 1 binary target variable:

| Feature | Type | Description |
| :--- | :--- | :--- |
| `Warehouse_block` | Categorical | Warehouse block identifier (`A`, `B`, `C`, `D`, `F`) |
| `Mode_of_Shipment` | Categorical | Transport method (`Ship`, `Flight`, `Road`) |
| `Customer_care_calls` | Numerical | Number of inquiry calls made for the shipment |
| `Customer_rating` | Numerical | Customer rating (`1` = Lowest to `5` = Highest) |
| `Cost_of_the_Product` | Numerical | Cost of the product in USD (`$`) |
| `Prior_purchases` | Numerical | Number of previous purchases by the customer |
| `Product_importance` | Categorical | Priority level (`low`, `medium`, `high`) |
| `Gender` | Categorical | Customer gender (`F`, `M`) |
| `Discount_offered` | Numerical | Discount percentage applied to the order (`%`) |
| `Weight_in_gms` | Numerical | Package weight in grams |
| **`Reached.on.Time_Y.N`** | **Target** | Inverted during preprocessing so **`1` = Delayed** and **`0` = On Time** |

---

## 🤖 Model Architecture & Performance
- **Algorithm:** Random Forest Classifier (`n_estimators=200`, `max_depth=12`, `class_weight="balanced"`)
- **Validation Strategy:** Stratified 80/20 Train-Test Split (`random_state=42`)
- **Evaluation Metrics:**
  - **Accuracy:** ~62% (on synthetic fallback benchmark)
  - **ROC-AUC Score:** ~0.6703
  - **PR-AUC Score:** ~0.6814

*(Note: Performance metrics will vary slightly when authenticated with Kaggle to pull the live dataset.)*

---

## 🛠️ Installation & Setup

1. **Clone or download the notebook** into your local workspace or upload it to **Google Colab**.
2. **Install the required dependencies:**
   ```bash
   pip install -q kagglehub pandas numpy scikit-learn matplotlib seaborn ipywidgets
   ```
3. *(Optional)* **Configure Kaggle Authentication:**
   To download the live dataset instead of using the synthetic fallback, ensure your `kaggle.json` API token is placed in `~/.kaggle/kaggle.json` (or configured via Google Colab Secrets).

---

## 🚀 Usage

1. Open the Jupyter Notebook (`.ipynb`) in JupyterLab, VS Code, or Google Colab.
2. Run all cells sequentially.
3. Review the printed **Dataset Overview**, **Cleaning Report**, **Classification Metrics**, and **Confusion Matrix**.
4. Scroll to the bottom cell to interact with the **Interactive Delivery Delay Simulator**.

---

## 🎛️ Interactive Simulator Guide
Use the widget controls at the bottom of the notebook to simulate an incoming order:
- **Dropdowns:** Select `Warehouse Block`, `Shipment Mode`, and `Priority Level`.
- **Sliders:** Adjust `Product Cost ($)`, `Discount Offered (%)`, `Weight (grams)`, `Support Calls`, `Prior Purchases`, and `Customer Rating`.
- **Delay Alert Cutoff:** Set the probability threshold (from `0.15` to `0.85`) required to trigger a high-risk warning.
- Click **`Predict Delay Risk`** to view the calculated delay probability and SLA risk status (`[HIGH DELAY RISK]` vs. `[ON-TIME LIKELY]`).
