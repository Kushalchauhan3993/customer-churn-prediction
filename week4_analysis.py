import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fi = pd.read_csv("models/feature_importance.csv")
metadata = json.load(open("models/model_metadata.json", encoding="utf-8"))

engineered = ["ContractScore","AvgMonthlyCharge","ChargesPerService",
              "TenureGroup","NumServices","HasMultiServices","HighValueCustomer"]
fi["type"] = fi["feature"].apply(
    lambda x: "Engineered" if x in engineered else "Raw"
)

eng_imp = fi[fi["type"]=="Engineered"]["importance_pct"].sum()
raw_imp = fi[fi["type"]=="Raw"]["importance_pct"].sum()

print("=" * 65)
print("  WEEK 4 - FEATURE IMPORTANCE AND MODEL ANALYSIS")
print("=" * 65)

print("\n[Q1] Strongest predictive features:")
print("-" * 65)
for _, row in fi.head(10).iterrows():
    bar = "#" * int(row["importance_pct"] * 1.5)
    tag = "[ENG]" if row["type"] == "Engineered" else "     "
    print(f"  #{int(row['rank']):<2} {tag} {row['feature']:<35} {bar} {row['importance_pct']:.1f}%")

print(f"\n  Engineered features total : {eng_imp:.1f}%")
print(f"  Raw features total        : {raw_imp:.1f}%")

print("\n[Q2] Performance across algorithms:")
print("-" * 65)
results = metadata["model_results"]
print(f"  {'Model':<25} {'AUC':>7} {'F1':>7} {'Recall':>8}")
print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*8}")
for name, res in results.items():
    mark = " *" if name == metadata["best_model"] else ""
    print(
        f"  {name+mark:<25}"
        f" {res.get('roc_auc',0):>7.4f}"
        f" {res.get('f1_score',0):>7.4f}"
        f" {res.get('recall',0):>8.4f}"
    )

print("\n[Q3] Complexity vs accuracy:")
print("-" * 65)
print("  Logistic Regression : simplest  - AUC 0.8311")
print("  Random Forest       : complex   - AUC 0.8392")
print("  Difference          : only 0.008 for much more complexity")
print("  Insight: Simpler models good for regulated industries")

print("\n[Q4] Feature engineering impact:")
print("-" * 65)
eng_df = fi[fi["type"]=="Engineered"]
for _, row in eng_df.iterrows():
    print(f"  Rank #{int(row['rank']):<2}  {row['feature']:<30} {row['importance_pct']:.1f}%")
print("  ContractScore (engineered) rank #2 beats raw MonthlyCharges rank #7")
print(f"  Engineered features cover {eng_imp:.1f}% of total importance")

print("\n[Q5] Business implications:")
print("-" * 65)
print("  1. CONTRACT TYPE = 52% of importance")
print("     Action: Convert M2M customers to longer contracts")
print("  2. FIRST 6 MONTHS most critical for churn")
print("     Action: Strong onboarding retention program")
print("  3. NO SECURITY/SUPPORT = higher churn risk")
print("     Action: Offer free trials of add-on services")
print("  Model catches 75.5% of churners")
print("  Preventing 1 churn = ~1560 USD protected revenue")

print("\nGenerating chart...")
fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor("#0a0c0f")
ax.set_facecolor("#111318")
colors = [
    "#3b82f6" if r == "Engineered" else "#4b5563"
    for r in fi.head(15)["type"][::-1]
]
ax.barh(
    fi.head(15)["feature"][::-1],
    fi.head(15)["importance_pct"][::-1],
    color=colors, height=0.65
)
ax.set_xlabel("Importance %", color="#9ca3af")
ax.set_title(
    "Feature Importance - Random Forest Top 15",
    color="#e8eaf0", fontweight="bold"
)
ax.tick_params(colors="#9ca3af")
for spine in ax.spines.values():
    spine.set_edgecolor("#23272f")
legend = [
    mpatches.Patch(color="#3b82f6", label="Engineered"),
    mpatches.Patch(color="#4b5563", label="Raw")
]
ax.legend(
    handles=legend,
    facecolor="#181b22",
    edgecolor="#23272f",
    labelcolor="#9ca3af"
)
plt.tight_layout()
plt.savefig(
    "models/feature_importance_chart.png",
    dpi=150, bbox_inches="tight",
    facecolor=fig.get_facecolor()
)
plt.close()
print("Chart saved to models/feature_importance_chart.png")

print("\n" + "=" * 65)
print("  WEEK 4 COMPLETE")
print("=" * 65)
print(f"  Best model      : {metadata['best_model']}")
print(f"  Top feature     : {fi.iloc[0]['feature']} ({fi.iloc[0]['importance_pct']:.1f}%)")
print(f"  Engineered cover: {eng_imp:.1f}% of importance")
print("=" * 65)