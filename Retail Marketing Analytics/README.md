# 🛒 Retail & Marketing Analytics
## Customer Segmentation and Growth Strategy

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![ML](https://img.shields.io/badge/ML-K--Means%20Clustering-orange)

---

## 📌 Overview

This end-to-end data science project analyses **retail customer data** to:

- **Segment customers** into distinct behavioural groups using **K-Means clustering**
- **Visualise patterns** through professional EDA and cluster charts
- **Generate marketing strategies** tailored to each customer segment

The project is designed to be **beginner-friendly** yet **portfolio-ready**, following industry best practices for code structure, documentation, and reproducibility.

---

## 📁 Project Structure

```
retail_marketing_analytics/
│
├── data/
│   └── customers.csv              ← Raw customer dataset (200 records)
│
├── notebooks/
│   └── customer_segmentation.ipynb ← Interactive Jupyter notebook
│
├── src/
│   └── analysis.py                ← Clean, modular Python pipeline
│
├── outputs/                       ← Auto-generated charts & results
│   ├── 01_distributions.png
│   ├── 02_gender_analysis.png
│   ├── 03_income_vs_spending.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_age_vs_spending.png
│   ├── 06_elbow_silhouette.png
│   ├── 07_clusters_income_vs_spending.png
│   ├── 08_pca_clusters.png
│   ├── 09_radar_chart.png
│   ├── 10_boxplots_per_cluster.png
│   ├── 11_segment_sizes.png
│   └── customers_segmented.csv    ← Dataset with cluster labels
│
├── requirements.txt               ← Python dependencies
└── README.md                      ← This file
```

---

## 📊 Dataset Features

| Column | Description |
|--------|-------------|
| `CustomerID` | Unique customer identifier |
| `Gender` | Male / Female |
| `Age` | Customer age in years |
| `AnnualIncome_k` | Annual income in thousands (USD) |
| `SpendingScore` | Score assigned by the store (1–100) |
| `PurchaseFrequency` | Number of purchases per year |
| `AvgOrderValue` | Average value per order (USD) |
| `LastPurchaseDays` | Days since last purchase |
| `LoyaltyYears` | Number of years as a customer |

---

## 🔬 Methodology

### 1. Data Preprocessing
- Handle missing values (`dropna`)
- Remove duplicate records
- Encode categorical variables (`Gender` → numeric)

### 2. Exploratory Data Analysis (EDA)
- Distribution histograms for Age, Income, and Spending Score
- Gender split and spending comparison
- Scatter plots (Income vs Spending Score, Age vs Spending Score)
- Correlation heatmap of all numeric features

### 3. K-Means Clustering
- **Feature scaling** with `StandardScaler` (zero mean, unit variance)
- **Optimal k selection** via Elbow Method + Silhouette Score
- **Final model** fitted with `k = 5` clusters using `k-means++` initialisation

### 4. Visualisation
- 2D scatter plot coloured by cluster
- PCA projection for multi-dimensional cluster separation
- Radar chart for cluster profile comparison
- Box plots per cluster for key features

---

## 👥 Customer Segments

| Cluster | Segment Name | Income | Spending | Key Trait |
|---------|-------------|--------|----------|-----------|
| 0 | 💰 Budget Shoppers | Low | Low | Price-sensitive, infrequent |
| 1 | 💼 High Earners — Low Spend | High | Low | Disengaged, shop elsewhere |
| 2 | ⭐ Premium Loyalists | High | High | Most valuable, frequent |
| 3 | 🛍️ Young Impulsive Buyers | Med | High | Trend-driven, FOMO buyers |
| 4 | 🔄 Casual Mid-Tier | Med | Med | Occasional, growth potential |

---

## 📣 Marketing Strategy Highlights

### 💰 Budget Shoppers
→ Flash sales, bundle deals, price-drop alerts

### 💼 High Earners — Low Spend
→ Premium catalogue, VIP events, concierge service

### ⭐ Premium Loyalists
→ Tiered loyalty programme, early access, personalised gifts

### 🛍️ Young Impulsive Buyers
→ Influencer campaigns, gamification, BNPL options

### 🔄 Casual Mid-Tier
→ Cross-sell recommendations, referral programme, subscriptions

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/retail-marketing-analytics.git
cd retail-marketing-analytics

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Python Pipeline

```bash
python src/analysis.py
```

All 11 charts and the labelled CSV will be saved in the `outputs/` folder.

### Run the Jupyter Notebook

```bash
jupyter notebook notebooks/customer_segmentation.ipynb
```

---

## 📈 Sample Outputs

The pipeline generates 11 visualisations including:
- Feature distributions
- Correlation heatmap
- Elbow & Silhouette plots
- Cluster scatter plots
- PCA projection
- Radar chart
- Per-cluster box plots

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `pandas` | Data loading & manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Base plotting |
| `seaborn` | Statistical visualisations |
| `scikit-learn` | Scaling, K-Means, PCA, Silhouette |
| `jupyter` | Interactive notebook |

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and share.

---

## 🙋‍♂️ Author

**Your Name**
- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [your-profile](https://linkedin.com/in/your-profile)

---

> ⭐ If you found this project helpful, please give it a star on GitHub!
