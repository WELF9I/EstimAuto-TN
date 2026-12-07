"""Step 03.4: exploratory data analysis (EDA) on the TRAINING SET ONLY [Ch02][Ch02.1].

Input : data/clean/split/train.csv     (validation.csv and test.csv are never read here)
Output: reports/figures/eda/*.png
        reports/figures/eda/resultats_eda.txt   (all the numbers quoted in the doc)

Nothing here changes the data: the EDA only informs the choices of Step 03.5 / 04.

Run from the repo root:  python src/eda/eda.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAIN = Path("data/clean/split/train.csv")
FIG = Path("reports/figures/eda")
FIG.mkdir(parents=True, exist_ok=True)

NUM = ["age_annees", "kilometrage_km", "km_par_an", "cylindree_l", "puissance_fiscale_cv"]
CAT = ["marque", "modele", "carburant", "boite_vitesses", "carrosserie", "etat", "gouvernorat", "couleur"]
OPT = ["opt_toutes_options", "opt_jantes_alu", "opt_camera", "opt_gps", "opt_cuir",
       "opt_toit_ouvrant", "opt_premiere_main", "opt_importe_fcr", "opt_carnet_entretien"]

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
BLEU, ORANGE = "#2a6f97", "#e07a1f"

lignes = []
def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lignes.append(s)


def section(titre):
    out("\n" + "=" * 80 + f"\n{titre}\n" + "=" * 80)


df = pd.read_csv(TRAIN, encoding="utf-8-sig")
df["log_prix"] = np.log(df["prix_tnd"])
y = df["prix_tnd"]

# ------------------------------------------------------------------ 1. notation
section("1. Notation [Ch02]")
features = NUM + CAT + OPT
out(f"Training set: n = {len(df)} listings. Target y = prix_tnd (TND).")
out(f"Candidate features: c = {len(features)} ({len(NUM)} numeric, {len(CAT)} categorical, {len(OPT)} option flags)")

# ------------------------------------------------------------------ 2. diagnostic
section("2. Missing values (train) [Ch02.1 4.1]")
miss = df[features].isna().sum()
for c, v in miss[miss > 0].sort_values(ascending=False).items():
    out(f"  {c:22} {v:5}  ({v / len(df):.1%})")
out(f"  rows with no missing value among the features: {df[features].notna().all(axis=1).sum()}")
out("  'Autres' / 'Autre' still used as a category:",
    {c: int((df[c] == v).sum()) for c, v in [("marque", "Autres"), ("carrosserie", "Autres"), ("couleur", "Autre")]})

# ------------------------------------------------------------------ 3. target
section("3. Target: price distribution [Ch03 stats, Ch02.1 4.2]")
d = y.describe(percentiles=[.05, .25, .5, .75, .95])
out(f"  mean = {y.mean():,.0f}   median = {y.median():,.0f}   (mean > median: right-skewed)")
out(f"  var (÷n) = {y.var(ddof=0):,.0f}   σ (÷n) = {y.std(ddof=0):,.0f}   s (÷n−1) = {y.std():,.0f}")
out(f"  min = {y.min():,.0f}  5% = {d['5%']:,.0f}  25% = {d['25%']:,.0f}  75% = {d['75%']:,.0f}  "
    f"95% = {d['95%']:,.0f}  max = {y.max():,.0f}")
out(f"  skewness: price = {y.skew():.2f}   log(price) = {df['log_prix'].skew():.2f}")


def tukey(s):
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


q1, q3, iqr, lo, hi = tukey(y)
out(f"  Tukey on price: Q1 = {q1:,.0f}, Q3 = {q3:,.0f}, IQR = {iqr:,.0f}, bounds [{lo:,.0f} ; {hi:,.0f}] "
    f"-> {(y > hi).sum()} above, {(y < lo).sum()} below")
q1l, q3l, iqrl, lol, hil = tukey(df["log_prix"])
out(f"  Tukey on log(price): bounds [{np.exp(lol):,.0f} ; {np.exp(hil):,.0f}] TND "
    f"-> {(df['log_prix'] > hil).sum()} above, {(df['log_prix'] < lol).sum()} below")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].hist(y / 1000, bins=80, color=BLEU)
ax[0].axvline(y.median() / 1000, color=ORANGE, ls="--", label=f"median {y.median() / 1000:.0f}k")
ax[0].axvline(y.mean() / 1000, color="k", ls=":", label=f"mean {y.mean() / 1000:.1f}k")
ax[0].set(title=f"Price (skewness {y.skew():.1f})", xlabel="price (thousand TND)", ylabel="listings")
ax[0].legend()
ax[1].hist(df["log_prix"], bins=60, color=BLEU)
ax[1].set(title=f"log(price) (skewness {df['log_prix'].skew():.2f})", xlabel="log(price)")
fig.suptitle("Target distribution, training set", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "01_distribution_prix.png"); plt.close(fig)

# ------------------------------------------------------------------ 4. numeric vs price
section("4. Numeric features vs price: Pearson r and Spearman ρ [Ch03, Ch02.1 4.6]")
out(f"  {'feature':22} {'r(price)':>9} {'r(log)':>8} {'ρ Spearman':>11}   n")
for c in NUM:
    s = df[[c, "prix_tnd", "log_prix"]].dropna()
    out(f"  {c:22} {s[c].corr(s['prix_tnd']):9.2f} {s[c].corr(s['log_prix']):8.2f} "
        f"{s[c].corr(s['prix_tnd'], method='spearman'):11.2f}   {len(s)}")

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for a, c in zip(axes.flat, NUM):
    s = df[[c, "log_prix"]].dropna()
    a.scatter(s[c], s["log_prix"], s=4, alpha=0.25, color=BLEU)
    med = s.groupby(pd.qcut(s[c], 15, duplicates="drop"), observed=True).agg(x=(c, "median"), y=("log_prix", "median"))
    a.plot(med["x"], med["y"], color=ORANGE, lw=2, label="median per bin")
    a.set(title=f"{c}  (r = {s[c].corr(s['log_prix']):.2f})", xlabel=c, ylabel="log(price)")
axes.flat[0].legend()
counts = df["opt_toutes_options"]
axes.flat[5].axis("off")
fig.suptitle("Numeric features vs log(price), training set", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "02_numeriques_vs_prix.png"); plt.close(fig)

# correlation matrix between numeric features (redundancy)
section("5. Correlation between numeric features (redundancy) [Ch02.1 4.6]")
cm = df[NUM + ["log_prix"]].corr()
out(cm.round(2).to_string())
paires = [(a, b, cm.loc[a, b]) for i, a in enumerate(NUM) for b in NUM[i + 1:] if abs(cm.loc[a, b]) >= 0.7]
out("  pairs with |r| >= 0.7:", [(a, b, round(r, 2)) for a, b, r in paires] or "none")
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm)), cm.columns, rotation=45, ha="right"); ax.set_yticks(range(len(cm)), cm.index)
ax.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(cm.iloc[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Pearson correlation matrix (train)", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "03_matrice_correlation.png"); plt.close(fig)

# ------------------------------------------------------------------ 6. categorical
section("6. Price by category (median, n) [boxplots]")
for c in ["carburant", "boite_vitesses", "carrosserie", "etat"]:
    t = df.groupby(c)["prix_tnd"].agg(["median", "count"]).sort_values("median", ascending=False)
    out(f"  {c}: " + "; ".join(f"{k} {v['median']:,.0f} (n={int(v['count'])})" for k, v in t.iterrows()))
    out(f"     missing: median {df.loc[df[c].isna(), 'prix_tnd'].median():,.0f} (n={df[c].isna().sum()})")
top = df["marque"].value_counts().head(15).index
t = df[df["marque"].isin(top)].groupby("marque")["prix_tnd"].median().sort_values(ascending=False)
out("  top-15 brands by median price: " + "; ".join(f"{k} {v:,.0f}" for k, v in t.items()))
g = df.groupby("gouvernorat")["prix_tnd"].agg(["median", "count"]).sort_values("median", ascending=False)
out("  governorates (median, n): " + "; ".join(f"{k} {v['median']:,.0f} ({int(v['count'])})" for k, v in g.iterrows()))
out(f"  brands: {df['marque'].nunique()} distinct; models: {df['modele'].nunique()} distinct, "
    f"{(df['modele'].value_counts() < 20).sum()} with < 20 listings "
    f"(covering {df['modele'].map(df['modele'].value_counts()).lt(20).sum()} listings)")


def boxplot(ax, col, ordre, titre):
    data = [df.loc[df[col] == k, "prix_tnd"] / 1000 for k in ordre]
    ax.boxplot(data, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#cfe3ef", color=BLEU), medianprops=dict(color=ORANGE, lw=2))
    ax.set_xticks(range(1, len(ordre) + 1), [f"{k}\n(n={len(d)})" for k, d in zip(ordre, data)],
                  rotation=30, ha="right", fontsize=7)
    ax.set(title=titre, ylabel="price (thousand TND)")


fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for a, c in zip(axes.flat[:3], ["carburant", "boite_vitesses", "carrosserie"]):
    ordre = df.groupby(c)["prix_tnd"].median().sort_values().index.tolist()
    boxplot(a, c, ordre, f"Price by {c}")
boxplot(axes.flat[3], "marque", t.sort_values().index.tolist(), "Price by brand (15 most frequent)")
fig.suptitle("Price by category, training set (whiskers 1.5 IQR, outliers hidden)", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "04_prix_par_categorie.png"); plt.close(fig)

# ------------------------------------------------------------------ 7. Simpson
section("7. Simpson's paradox check: correlation global vs within groups [Ch02.1 4.6]")
for x, grp in [("cylindree_l", "carrosserie"), ("kilometrage_km", "age_bucket"), ("puissance_fiscale_cv", "carburant")]:
    tmp = df.copy()
    tmp["age_bucket"] = pd.cut(tmp["age_annees"], [-1, 2, 5, 10, 15, 100], labels=["0-2", "3-5", "6-10", "11-15", "16+"])
    s = tmp[[x, "log_prix", grp]].dropna()
    glob = s[x].corr(s["log_prix"])
    par = {str(k): round(g[x].corr(g["log_prix"]), 2) for k, g in s.groupby(grp, observed=True) if len(g) >= 30}
    inverse = [k for k, v in par.items() if np.sign(v) != np.sign(glob)]
    out(f"  r({x}, log price) global = {glob:.2f}; within {grp}: {par}; sign reversed in: {inverse or 'none'}")

# ------------------------------------------------------------------ 8. identical features
section("8. Identical features, different prices ('a decisive variable is missing') [Ch02]")
cles = ["marque", "modele", "annee", "carburant", "boite_vitesses", "cylindree_l", "puissance_fiscale_cv",
        "carrosserie", "etat"]
s = df.dropna(subset=cles + ["kilometrage_km"]).copy()
s["km_tranche"] = (s["kilometrage_km"] // 20000).astype(int)
grp = s.groupby(cles + ["km_tranche"])["prix_tnd"]
stats = grp.agg(["count", "min", "max", "median"])
stats = stats[stats["count"] >= 2]
stats["ecart_rel"] = (stats["max"] - stats["min"]) / stats["median"]
out(f"  groups of >= 2 listings with the same 9 features and the same 20,000-km band: {len(stats)} groups, "
    f"{int(stats['count'].sum())} listings")
out(f"  relative spread (max-min)/median: median {stats['ecart_rel'].median():.0%}, "
    f"share of groups above 20%: {(stats['ecart_rel'] > 0.2).mean():.0%}, above 50%: {(stats['ecart_rel'] > 0.5).mean():.0%}")
ex = stats.sort_values("ecart_rel", ascending=False).head(6).reset_index()
for _, r in ex.iterrows():
    out(f"    {r['marque']} {r['modele']} {int(r['annee'])} {r['carburant']} {r['boite_vitesses']} "
        f"{r['cylindree_l']}L {int(r['puissance_fiscale_cv'])}CV, {int(r['km_tranche']) * 20}-{int(r['km_tranche']) * 20 + 20}k km: "
        f"{int(r['count'])} ads, {r['min']:,.0f} -> {r['max']:,.0f} TND")
# best achievable error if we predicted the group median for these listings
s = s.merge(stats[["median"]].rename(columns={"median": "med_groupe"}).reset_index(), on=cles + ["km_tranche"])
out(f"  even predicting each group's own median, MAE inside these groups = {(s['prix_tnd'] - s['med_groupe']).abs().mean():,.0f} TND "
    f"({((s['prix_tnd'] - s['med_groupe']).abs() / s['prix_tnd']).median():.1%} median relative error): irreducible error")

# ------------------------------------------------------------------ 9. etat Nouveau
section("9. 'etat' = Nouveau: new cars or not?")
for k, g in df.groupby("etat"):
    out(f"  {k:18} n={len(g):5}  median age {g['age_annees'].median():.0f} y, median km {g['kilometrage_km'].median():,.0f}, "
        f"median price {g['prix_tnd'].median():,.0f}")
for a in [(0, 2), (3, 10), (11, 100)]:
    sub = df[df["age_annees"].between(*a)]
    m = sub.groupby("etat")["prix_tnd"].median()
    out(f"  age {a[0]}-{a[1]}: median price Nouveau {m.get('Nouveau', np.nan):,.0f} vs Avec kilométrage "
        f"{m.get('Avec kilométrage', np.nan):,.0f}")

# ------------------------------------------------------------------ 10. options
section("10. Option flags: median price with / without (first look at H3)")
for c in OPT:
    a, b = df.loc[df[c] == 1, "prix_tnd"], df.loc[df[c] == 0, "prix_tnd"]
    # same comparison inside age buckets, to see if the option is not just a proxy for recent cars
    tmp = df.assign(b=pd.cut(df["age_annees"], [-1, 5, 10, 100]))
    within = tmp.groupby(["b", c], observed=True)["log_prix"].median().unstack()
    gain = np.exp((within[1] - within[0]).mean()) - 1
    out(f"  {c:22} with {len(a):4}: {a.median():7,.0f}   without: {b.median():7,.0f}   "
        f"ratio {a.median() / b.median():.2f}   same-age-band gap ≈ {gain:+.0%}")

# ------------------------------------------------------------------ 11. suspicious rows
section("11. Suspicious values still present (to decide in Step 03.5 / 04)")
out(f"  km_par_an > 100,000: {(df['km_par_an'] > 100000).sum()};  > 60,000: {(df['km_par_an'] > 60000).sum()}")
r = df["prix_tnd"] / df.groupby(["marque", pd.cut(df["age_annees"], [-1, 2, 5, 10, 15, 100])], observed=True)["prix_tnd"].transform("median")
out(f"  price > 4 x the median of its brand x age band: {(r > 4).sum()};  < 1/4: {(r < 0.25).sum()}")
for _, row in df.loc[r.sort_values(ascending=False).index[:5]].iterrows():
    out(f"    high: {row['marque']} {row['modele']} {int(row['annee'])} {row['kilometrage_km']} km -> {row['prix_tnd']:,.0f} TND")
for _, row in df.loc[r.sort_values().index[:5]].iterrows():
    out(f"    low : {row['marque']} {row['modele']} {int(row['annee'])} {row['kilometrage_km']} km -> {row['prix_tnd']:,.0f} TND")

# ------------------------------------------------------------------ 12. sources and time
section("12. Source / period (2 periods of 2026 inside train)")
for k, g in df.groupby("source"):
    out(f"  {k:9} n={len(g):5}  median price {g['prix_tnd'].median():,.0f}  median age {g['age_annees'].median():.0f}  "
        f"median km {g['kilometrage_km'].median():,.0f}")
tmp = df.assign(b=pd.cut(df["age_annees"], [-1, 2, 5, 10, 15, 100]))
m = tmp.groupby(["b", "source"], observed=True)["prix_tnd"].median().unstack()
out("  median price by age band and source:\n" + m.round(0).to_string())

# age curve figure (depreciation) with source
fig, ax = plt.subplots(figsize=(7, 4))
for k, col in [("khlifi", BLEU), ("scraping", ORANGE)]:
    g = df[df["source"] == k].groupby("age_annees")["prix_tnd"].median()
    g = g[df[df["source"] == k]["age_annees"].value_counts().sort_index() >= 15]
    ax.plot(g.index, g.values / 1000, marker="o", ms=3, color=col, label=f"{k} (Feb-May 2026)" if k == "khlifi" else f"{k} (Jul-Oct 2026)")
ax.set(title="Depreciation: median price by age, training set", xlabel="age (years)", ylabel="median price (thousand TND)")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "05_depreciation_par_age.png"); plt.close(fig)

(FIG / "resultats_eda.txt").write_text("\n".join(lignes), encoding="utf-8")
print(f"\nFigures and results written to {FIG}/")
