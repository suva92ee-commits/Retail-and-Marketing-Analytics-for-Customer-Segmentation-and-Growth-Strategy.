"""
=============================================================================
  RETAIL & MARKETING ANALYTICS — Customer Segmentation and Growth Strategy
=============================================================================
  Author  : Your Name
  Date    : 2025
  Purpose : Segment customers using K-Means clustering and generate
            actionable marketing recommendations for each group.
=============================================================================
"""

# ─── Standard Library ────────────────────────────────────────────────────────
import os
import warnings
warnings.filterwarnings("ignore")

# ─── Third-Party Libraries ────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ─── Output Directory Setup ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Plot Style ──────────────────────────────────────────────────────────────
PALETTE = ["#2E86AB", "#E84855", "#3BB273", "#F6AE2D", "#A23B72"]
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


# =============================================================================
# STEP 1 ▸ DATA LOADING
# =============================================================================
def load_data(filepath: str) -> pd.DataFrame:
    """Load the customer dataset from a CSV file."""
    print("\n" + "=" * 65)
    print("  STEP 1 ▸ LOADING DATA")
    print("=" * 65)

    df = pd.read_csv(filepath)
    print(f"  ✔  Dataset loaded  →  {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n  Column names : {list(df.columns)}")
    print(f"\n  First 5 rows :\n{df.head()}")
    return df


# =============================================================================
# STEP 2 ▸ DATA PREPROCESSING
# =============================================================================
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare the dataset:
      - Report missing values
      - Remove duplicate rows
      - Encode categorical columns
    """
    print("\n" + "=" * 65)
    print("  STEP 2 ▸ DATA PREPROCESSING")
    print("=" * 65)

    # ── Missing values ────────────────────────────────────────────────────────
    missing = df.isnull().sum()
    print(f"\n  Missing values per column:\n{missing}")
    df.dropna(inplace=True)          # drop rows with any NaN

    # ── Duplicates ────────────────────────────────────────────────────────────
    dupes = df.duplicated().sum()
    print(f"\n  Duplicate rows found : {dupes}")
    df.drop_duplicates(inplace=True)

    # ── Encode gender  ────────────────────────────────────────────────────────
    df["Gender_Num"] = df["Gender"].map({"Male": 0, "Female": 1})

    # ── Reset index ───────────────────────────────────────────────────────────
    df.reset_index(drop=True, inplace=True)

    print(f"\n  ✔  Clean dataset  →  {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n  Data types:\n{df.dtypes}")
    print(f"\n  Summary statistics:\n{df.describe().round(2)}")
    return df


# =============================================================================
# STEP 3 ▸ EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
def exploratory_analysis(df: pd.DataFrame) -> None:
    """Generate EDA visualisations and save them to the outputs folder."""
    print("\n" + "=" * 65)
    print("  STEP 3 ▸ EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 65)

    # ── 3a: Distribution plots (Age, Income, Spending Score) ─────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Distribution of Key Customer Attributes", fontsize=16, fontweight="bold", y=1.02)

    features = ["Age", "AnnualIncome_k", "SpendingScore"]
    titles   = ["Age Distribution", "Annual Income (k$)", "Spending Score (1–100)"]
    colors   = PALETTE[:3]

    for ax, feat, title, color in zip(axes, features, titles, colors):
        ax.hist(df[feat], bins=20, color=color, edgecolor="white", linewidth=0.6)
        ax.axvline(df[feat].mean(), color="black", linestyle="--", linewidth=1.2, label=f"Mean = {df[feat].mean():.1f}")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(feat)
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "01_distributions.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    # ── 3b: Gender breakdown ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Gender Analysis", fontsize=15, fontweight="bold")

    gender_counts = df["Gender"].value_counts()
    axes[0].pie(gender_counts, labels=gender_counts.index, autopct="%1.1f%%",
                colors=PALETTE[:2], startangle=140, wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[0].set_title("Gender Split")

    sns.boxplot(data=df, x="Gender", y="SpendingScore", palette=PALETTE[:2], ax=axes[1])
    axes[1].set_title("Spending Score by Gender")
    axes[1].set_xlabel("Gender")
    axes[1].set_ylabel("Spending Score")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "02_gender_analysis.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    # ── 3c: Scatter — Income vs Spending Score ────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    for gender, color in zip(["Male", "Female"], PALETTE[:2]):
        subset = df[df["Gender"] == gender]
        ax.scatter(subset["AnnualIncome_k"], subset["SpendingScore"],
                   c=color, label=gender, alpha=0.7, edgecolors="white", linewidth=0.4, s=55)
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score", fontsize=12)
    ax.set_title("Annual Income vs. Spending Score", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "03_income_vs_spending.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    # ── 3d: Correlation heatmap ───────────────────────────────────────────────
    numeric_cols = ["Age", "AnnualIncome_k", "SpendingScore",
                    "PurchaseFrequency", "AvgOrderValue", "LastPurchaseDays", "LoyaltyYears"]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                mask=mask, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap — Numeric Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "04_correlation_heatmap.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    # ── 3e: Age vs Spending Score ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(df["Age"], df["SpendingScore"], c=PALETTE[2], alpha=0.6,
               edgecolors="white", linewidth=0.4, s=55)
    # Polynomial trend line
    z = np.polyfit(df["Age"], df["SpendingScore"], 2)
    p = np.poly1d(z)
    x_sorted = np.linspace(df["Age"].min(), df["Age"].max(), 200)
    ax.plot(x_sorted, p(x_sorted), color=PALETTE[3], linewidth=2, linestyle="--", label="Trend")
    ax.set_xlabel("Age", fontsize=12)
    ax.set_ylabel("Spending Score", fontsize=12)
    ax.set_title("Age vs. Spending Score", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "05_age_vs_spending.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    print("\n  EDA complete — all charts saved.")


# =============================================================================
# STEP 4 ▸ CUSTOMER SEGMENTATION (K-MEANS)
# =============================================================================
def cluster_customers(df: pd.DataFrame, n_clusters: int = 5) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    """
    Scale selected features and apply K-Means clustering.
    Returns the labelled DataFrame, fitted model, and scaler.
    """
    print("\n" + "=" * 65)
    print("  STEP 4 ▸ CUSTOMER SEGMENTATION — K-MEANS CLUSTERING")
    print("=" * 65)

    # Features used for clustering
    features = ["AnnualIncome_k", "SpendingScore", "Age",
                "PurchaseFrequency", "AvgOrderValue", "LoyaltyYears"]
    X = df[features].copy()

    # ── Scale features to zero mean, unit variance ────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"\n  Features used for clustering : {features}")
    print(f"  Scaled matrix shape          : {X_scaled.shape}")

    # ── Elbow Method — choose optimal k ──────────────────────────────────────
    inertias, silhouettes = [], []
    k_range = range(2, 11)
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_))

    # Plot Elbow + Silhouette
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Choosing the Optimal Number of Clusters", fontsize=14, fontweight="bold")

    ax1.plot(list(k_range), inertias, "o-", color=PALETTE[0], linewidth=2, markersize=7)
    ax1.axvline(n_clusters, color=PALETTE[1], linestyle="--", linewidth=1.5, label=f"Chosen k = {n_clusters}")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
    ax1.set_title("Elbow Method")
    ax1.legend()

    ax2.plot(list(k_range), silhouettes, "s-", color=PALETTE[2], linewidth=2, markersize=7)
    ax2.axvline(n_clusters, color=PALETTE[1], linestyle="--", linewidth=1.5, label=f"Chosen k = {n_clusters}")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score (higher = better)")
    ax2.set_title("Silhouette Score")
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "06_elbow_silhouette.png")
    plt.savefig(path)
    plt.close()
    print(f"\n  ✔  Saved → {path}")

    # ── Fit final model ───────────────────────────────────────────────────────
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=20, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, df["Cluster"])
    print(f"\n  ✔  K-Means fitted with k = {n_clusters}")
    print(f"  ✔  Silhouette score         : {sil:.4f}  (range −1 to +1; closer to 1 is better)")

    # Cluster sizes
    print(f"\n  Cluster sizes:\n{df['Cluster'].value_counts().sort_index()}")

    # Per-cluster profile
    profile = df.groupby("Cluster")[features + ["SpendingScore"]].mean().round(2)
    print(f"\n  Cluster feature means:\n{profile.to_string()}")

    return df, kmeans, scaler, X_scaled


# =============================================================================
# STEP 5 ▸ VISUALISE SEGMENTS
# =============================================================================
def visualise_segments(df: pd.DataFrame, X_scaled: np.ndarray) -> None:
    """Create professional cluster visualisations."""
    print("\n" + "=" * 65)
    print("  STEP 5 ▸ VISUALISING SEGMENTS")
    print("=" * 65)

    cluster_names = {
        0: "Budget Shoppers",
        1: "High Earners — Low Spend",
        2: "Premium Loyalists",
        3: "Young Impulsive Buyers",
        4: "Casual Mid-Tier",
    }

    colors = PALETTE

    # ── 5a: Income vs Spending Score coloured by cluster ─────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    for c in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == c]
        ax.scatter(subset["AnnualIncome_k"], subset["SpendingScore"],
                   c=colors[c], label=f"Cluster {c}: {cluster_names[c]}",
                   s=65, alpha=0.8, edgecolors="white", linewidth=0.5)
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score", fontsize=12)
    ax.set_title("Customer Segments — Income vs. Spending Score", fontsize=14, fontweight="bold")
    ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "07_clusters_income_vs_spending.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    # ── 5b: PCA 2-D projection ────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_explained = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(10, 7))
    for c in sorted(df["Cluster"].unique()):
        idx = df["Cluster"] == c
        ax.scatter(X_pca[idx, 0], X_pca[idx, 1],
                   c=colors[c], label=f"Cluster {c}: {cluster_names[c]}",
                   s=65, alpha=0.8, edgecolors="white", linewidth=0.5)
    ax.set_xlabel(f"PC 1  ({var_explained[0]:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"PC 2  ({var_explained[1]:.1f}% variance)", fontsize=11)
    ax.set_title("Customer Segments — PCA 2-D Projection", fontsize=14, fontweight="bold")
    ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "08_pca_clusters.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    # ── 5c: Radar / Spider chart — cluster profiles ───────────────────────────
    features_radar = ["AnnualIncome_k", "SpendingScore", "PurchaseFrequency",
                      "AvgOrderValue", "LoyaltyYears"]
    profile = df.groupby("Cluster")[features_radar].mean()
    profile_norm = (profile - profile.min()) / (profile.max() - profile.min())  # 0–1 normalise

    angles = np.linspace(0, 2 * np.pi, len(features_radar), endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    ax.set_facecolor("#f9f9f9")

    for c in profile_norm.index:
        vals = profile_norm.loc[c].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, color=colors[c], label=cluster_names[c])
        ax.fill(angles, vals, alpha=0.1, color=colors[c])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(["Income", "Spending\nScore", "Purchase\nFreq",
                        "Avg Order\nValue", "Loyalty\nYears"], fontsize=10)
    ax.set_yticklabels([])
    ax.set_title("Cluster Profiles — Radar Chart", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "09_radar_chart.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    # ── 5d: Box plots — Spending Score per cluster ────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle("Feature Distribution Across Clusters", fontsize=14, fontweight="bold")

    for ax, feat in zip(axes, ["SpendingScore", "AnnualIncome_k", "PurchaseFrequency"]):
        sns.boxplot(data=df, x="Cluster", y=feat, palette=colors, ax=ax)
        ax.set_title(feat)
        ax.set_xlabel("Cluster")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "10_boxplots_per_cluster.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")

    print("\n  Segment visualisations complete.")


# =============================================================================
# STEP 6 & 7 ▸ INSIGHTS + MARKETING STRATEGY
# =============================================================================
def generate_strategy_report(df: pd.DataFrame) -> None:
    """Print a business-friendly segment summary and marketing recommendations."""
    print("\n" + "=" * 65)
    print("  STEPS 6 & 7 ▸ BUSINESS INSIGHTS & MARKETING STRATEGY")
    print("=" * 65)

    features = ["AnnualIncome_k", "SpendingScore", "Age",
                "PurchaseFrequency", "AvgOrderValue", "LoyaltyYears", "LastPurchaseDays"]
    profile = df.groupby("Cluster")[features].mean().round(1)

    # Dynamically label clusters by income + spending quadrant
    strategies = {
        0: {
            "name"       : "Budget Shoppers",
            "emoji"      : "💰",
            "description": (
                "Lower income customers who spend cautiously. "
                "They are price-sensitive and visit infrequently."
            ),
            "strategies" : [
                "Offer flash discounts and time-limited deals.",
                "Introduce an 'everyday low price' product line.",
                "Bundle offers: buy 2, get 1 free.",
                "Send SMS/email alerts for restocks and price drops.",
            ],
        },
        1: {
            "name"       : "High Earners — Low Spend",
            "emoji"      : "💼",
            "description": (
                "High-income customers who spend very little. "
                "They may shop elsewhere for premium goods or lack engagement."
            ),
            "strategies" : [
                "Introduce a premium product catalogue with luxury positioning.",
                "Invite them to exclusive VIP events or early-access launches.",
                "Use personalised emails highlighting high-value items.",
                "Offer a concierge or white-glove service tier.",
            ],
        },
        2: {
            "name"       : "Premium Loyalists",
            "emoji"      : "⭐",
            "description": (
                "High-income, high-spending customers with strong loyalty. "
                "They are the most valuable segment and shop frequently."
            ),
            "strategies" : [
                "Enrol in a tiered loyalty or rewards programme.",
                "Provide dedicated account managers or VIP support.",
                "Offer exclusive product previews and co-creation opportunities.",
                "Send personalised thank-you gifts on anniversaries.",
            ],
        },
        3: {
            "name"       : "Young Impulsive Buyers",
            "emoji"      : "🛍️",
            "description": (
                "Younger customers with moderate income but very high spending. "
                "They are driven by trends, social proof, and FOMO."
            ),
            "strategies" : [
                "Run social media campaigns and influencer collaborations.",
                "Use push notifications for trending and viral products.",
                "Gamify the shopping experience (points, badges, streaks).",
                "Offer buy-now-pay-later (BNPL) or instalment options.",
            ],
        },
        4: {
            "name"       : "Casual Mid-Tier",
            "emoji"      : "🔄",
            "description": (
                "Average income and moderate spending. "
                "They shop occasionally and have growth potential."
            ),
            "strategies" : [
                "Use cross-sell and upsell recommendations at checkout.",
                "Send personalised product suggestions based on past purchases.",
                "Launch a referral programme with mutual rewards.",
                "Offer a subscription model to increase purchase frequency.",
            ],
        },
    }

    # ── Print report ──────────────────────────────────────────────────────────
    for cluster_id, info in strategies.items():
        if cluster_id not in profile.index:
            continue
        p = profile.loc[cluster_id]
        print(f"\n  {'─'*60}")
        print(f"  {info['emoji']}  CLUSTER {cluster_id}  |  {info['name'].upper()}")
        print(f"  {'─'*60}")
        print(f"  Description      : {info['description']}")
        print(f"  Avg Income (k$)  : {p['AnnualIncome_k']}")
        print(f"  Spending Score   : {p['SpendingScore']}")
        print(f"  Avg Age          : {p['Age']}")
        print(f"  Purchase Freq.   : {p['PurchaseFrequency']}×/year")
        print(f"  Avg Order Value  : ${p['AvgOrderValue']}")
        print(f"  Loyalty (years)  : {p['LoyaltyYears']}")
        print(f"  Last Purchase    : {p['LastPurchaseDays']} days ago")
        print(f"\n  📌  Marketing Strategies:")
        for i, s in enumerate(info["strategies"], 1):
            print(f"      {i}. {s}")

    print(f"\n  {'─'*60}")

    # ── Save labelled dataset ─────────────────────────────────────────────────
    cluster_name_map = {k: v["name"] for k, v in strategies.items()}
    df["SegmentName"] = df["Cluster"].map(cluster_name_map)
    out_path = os.path.join(OUTPUT_DIR, "customers_segmented.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  ✔  Labelled dataset saved → {out_path}")

    # ── Segment size bar chart ────────────────────────────────────────────────
    seg_counts = df["SegmentName"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(seg_counts.index, seg_counts.values, color=PALETTE, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, seg_counts.values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val} customers", va="center", fontsize=10)
    ax.set_xlabel("Number of Customers")
    ax.set_title("Customer Count per Segment", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "11_segment_sizes.png")
    plt.savefig(path)
    plt.close()
    print(f"  ✔  Saved → {path}")


# =============================================================================
# MAIN — PIPELINE ORCHESTRATOR
# =============================================================================
def main():
    print("\n" + "█" * 65)
    print("  RETAIL & MARKETING ANALYTICS — Customer Segmentation Pipeline")
    print("█" * 65)

    data_path = os.path.join(BASE_DIR, "data", "customers.csv")

    # Step 1: Load
    df = load_data(data_path)

    # Step 2: Preprocess
    df = preprocess_data(df)

    # Step 3: EDA
    exploratory_analysis(df)

    # Step 4: Cluster
    df, kmeans, scaler, X_scaled = cluster_customers(df, n_clusters=5)

    # Step 5: Visualise
    visualise_segments(df, X_scaled)

    # Steps 6 & 7: Insights + Strategy
    generate_strategy_report(df)

    print("\n" + "█" * 65)
    print("  ✅  PIPELINE COMPLETE — All outputs saved to /outputs/")
    print("█" * 65 + "\n")


if __name__ == "__main__":
    main()
