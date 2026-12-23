# ============================================================
# PROJET : ANALYSE DE LA CONSOMMATION D'EAU DES MÉNAGES
# Fichier : analyse.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

# Création du dossier figures
os.makedirs("figures", exist_ok=True)

# ---------- THÈME GLOBAL "EAU" ----------
PALETTE = ["#0077B6", "#00B4D8", "#90E0EF", "#48CAE4", "#023E8A", "#0096C7", "#ADE8F4"]
sns.set_theme(style="whitegrid", palette=PALETTE, font="DejaVu Sans")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 110,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "semibold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.2,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": True,
    "savefig.bbox": "tight",
    "savefig.dpi": 150,
})
print("✅ Thème configuré.")

# ============================================================
# ÉTAPE 1 : IMPORTATION & INSPECTION
# ============================================================
print("\n" + "="*60)
print("ÉTAPE 1 : IMPORTATION & INSPECTION")
print("="*60)

df = pd.read_csv("consommation_eau_menages_reduit.csv", encoding="utf-8-sig")

print(f"\nDimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
print("\n--- Aperçu ---")
print(df.head())
print("\n--- Types & valeurs manquantes ---")
df.info()
print("\n--- Stats descriptives ---")
print(df.describe().round(2))
print("\n--- Valeurs manquantes par colonne ---")
manquants = df.isnull().sum().sort_values(ascending=False)
print(manquants[manquants > 0])
print(f"\nDoublons : {df.duplicated().sum()}")

# ============================================================
# ÉTAPE 2 : NETTOYAGE
# ============================================================
print("\n" + "="*60)
print("ÉTAPE 2 : NETTOYAGE")
print("="*60)

n_avant = len(df)
df = df.dropna(subset=["eau_menage_litres_an"])
df = df.drop_duplicates()
print(f"Lignes avant : {n_avant} | après : {len(df)}")

# Règles métier
df.loc[df["lave_vaisselle"] == "no", "utilisations_lave_vaisselle_semaine"] = \
    df.loc[df["lave_vaisselle"] == "no", "utilisations_lave_vaisselle_semaine"].fillna(0)
df.loc[df["arrosage_jardin"] == "no", "arrosage_jardin_par_semaine"] = \
    df.loc[df["arrosage_jardin"] == "no", "arrosage_jardin_par_semaine"].fillna(0)

cols_num = ["douches_par_semaine", "duree_douche_minutes",
            "utilisations_lave_vaisselle_semaine",
            "utilisations_lave_linge_semaine",
            "arrosage_jardin_par_semaine",
            "eau_salle_de_bain_litres_an"]
for col in cols_num:
    df[col] = df[col].fillna(df[col].median())

print(f"Valeurs manquantes restantes : {df.isnull().sum().sum()}")

# Variables dérivées
df["eau_menage_m3"] = df["eau_menage_litres_an"] / 1000
df["eau_par_personne_m3_jour"] = df["eau_par_personne_litres_jour"] / 1000
df["tranche_menage"] = pd.cut(df["nombre_personnes"],
                              bins=[0, 1, 2, 3, 5, 20],
                              labels=["1 pers.", "2 pers.", "3 pers.", "4-5 pers.", "6+ pers."])
df["part_sdb_pct"] = 100 * df["eau_salle_de_bain_litres_an"] / df["eau_menage_litres_an"]
df["part_cuisine_pct"] = 100 * df["eau_cuisine_litres_an"] / df["eau_menage_litres_an"]
df["part_exterieur_pct"] = 100 * df["eau_exterieur_litres_an"] / df["eau_menage_litres_an"]
print("✅ Nettoyage terminé.")

# ============================================================
# ÉTAPE 3 : STATISTIQUES DESCRIPTIVES
# ============================================================
print("\n" + "="*60)
print("ÉTAPE 3 : STATISTIQUES DESCRIPTIVES")
print("="*60)

print("\n--- Consommation totale (m3/an) ---")
print(df["eau_menage_m3"].describe().round(2))
print(f"Médiane : {df['eau_menage_m3'].median():.2f} m3/an")
print(f"CV : {(df['eau_menage_m3'].std()/df['eau_menage_m3'].mean()*100):.1f} %")

print("\n--- Par type de logement ---")
print(df.groupby("type_logement")["eau_menage_m3"]
        .agg(["count", "mean", "median", "std"]).round(2))

print("\n--- Par tranche de ménage ---")
print(df.groupby("tranche_menage")["eau_menage_m3"]
        .agg(["count", "mean", "median"]).round(2))

# ============================================================
# GRAPHIQUES
# ============================================================
print("\n" + "="*60)
print("GÉNÉRATION DES GRAPHIQUES")
print("="*60)

# --- G1 : Histogramme consommation ---
fig, ax = plt.subplots()
sns.histplot(df["eau_menage_m3"], bins=30, kde=True, color=PALETTE[0], edgecolor="white", ax=ax)
ax.axvline(df["eau_menage_m3"].mean(), color="#E63946", ls="--", lw=2,
           label=f"Moyenne = {df['eau_menage_m3'].mean():.0f} m³")
ax.axvline(df["eau_menage_m3"].median(), color="#F4A261", ls="--", lw=2,
           label=f"Médiane = {df['eau_menage_m3'].median():.0f} m³")
ax.set_title("Distribution de la consommation annuelle d'eau des ménages")
ax.set_xlabel("Consommation annuelle (m³)")
ax.set_ylabel("Nombre de ménages")
ax.legend()
plt.savefig("figures/01_histogramme_conso.png")
plt.show()

# --- G2 : Boxplot par type de logement ---
fig, ax = plt.subplots()
sns.boxplot(data=df, x="type_logement", y="eau_menage_m3", palette=PALETTE, ax=ax)
sns.stripplot(data=df, x="type_logement", y="eau_menage_m3", color="black", size=3, alpha=0.4, ax=ax)
ax.set_title("Consommation annuelle selon le type de logement")
ax.set_xlabel("Type de logement")
ax.set_ylabel("Consommation annuelle (m³)")
plt.xticks(rotation=20)
plt.savefig("figures/02_boxplot_logement.png")
plt.show()

# --- G3 : Boxplot par tranche ---
fig, ax = plt.subplots()
sns.boxplot(data=df, x="tranche_menage", y="eau_menage_m3", palette=PALETTE, ax=ax)
ax.set_title("Consommation annuelle selon la taille du ménage")
ax.set_xlabel("Taille du ménage")
ax.set_ylabel("Consommation annuelle (m³)")
plt.savefig("figures/03_boxplot_tranche.png")
plt.show()

# --- G4 : Nuage de points + corrélation ---
fig, ax = plt.subplots()
sns.regplot(data=df, x="nombre_personnes", y="eau_menage_m3",
            scatter_kws={"s": 40, "alpha": 0.5, "color": PALETTE[0]},
            line_kws={"color": "#E63946", "lw": 2}, ax=ax)
r, p = stats.pearsonr(df["nombre_personnes"], df["eau_menage_m3"])
ax.set_title(f"Relation entre nombre de personnes et consommation annuelle\n(r = {r:.2f}, p = {p:.3f})")
ax.set_xlabel("Nombre de personnes dans le ménage")
ax.set_ylabel("Consommation annuelle (m³)")
plt.savefig("figures/04_nuage_personnes_conso.png")
plt.show()
print(f"\nCorrélation Pearson r = {r:.3f} | p = {p:.4f}")
print(f"Corrélation Spearman rho = {stats.spearmanr(df['nombre_personnes'], df['eau_menage_m3'])[0]:.3f}")

# --- G5 : Matrice de corrélation ---
cols_corr = ["nombre_personnes", "douches_par_semaine", "duree_douche_minutes",
             "utilisations_lave_vaisselle_semaine", "utilisations_lave_linge_semaine",
             "arrosage_jardin_par_semaine", "eau_salle_de_bain_litres_an",
             "eau_cuisine_litres_an", "eau_exterieur_litres_an",
             "eau_menage_litres_an", "eau_par_personne_litres_jour"]
corr = df[cols_corr].corr()
fig, ax = plt.subplots(figsize=(11, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Matrice de corrélation des variables numériques")
plt.savefig("figures/05_matrice_correlation.png")
plt.show()

# --- G6 : Barres par usage ---
usages = {
    "Salle de bain": df["eau_salle_de_bain_litres_an"].sum(),
    "Cuisine":       df["eau_cuisine_litres_an"].sum(),
    "Extérieur":     df["eau_exterieur_litres_an"].sum(),
}
total = sum(usages.values())
parts = {k: 100 * v / total for k, v in usages.items()}
fig, ax = plt.subplots()
bars = ax.bar(parts.keys(), parts.values(), color=PALETTE[:3], edgecolor="white", width=0.6)
for bar, val in zip(bars, parts.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f"{val:.1f}%", ha="center", fontweight="bold", fontsize=12)
ax.set_title("Répartition de la consommation totale d'eau selon les usages")
ax.set_xlabel("Usage")
ax.set_ylabel("Part de la consommation totale (%)")
ax.set_ylim(0, max(parts.values()) * 1.15)
plt.savefig("figures/06_barres_usages.png")
plt.show()

# --- G7 : Barres groupées usage x logement ---
df_group = df.groupby("type_logement")[
    ["eau_salle_de_bain_litres_an", "eau_cuisine_litres_an", "eau_exterieur_litres_an"]
].mean()
fig, ax = plt.subplots()
df_group.plot(kind="bar", ax=ax, color=PALETTE[:3], edgecolor="white", width=0.75)
ax.set_title("Consommation moyenne par usage et par type de logement")
ax.set_xlabel("Type de logement")
ax.set_ylabel("Consommation moyenne (L/an)")
ax.legend(["Salle de bain", "Cuisine", "Extérieur"], title="Usage")
plt.xticks(rotation=20)
plt.savefig("figures/07_barres_usages_logement.png")
plt.show()

# --- G8 : Distribution conso/personne/jour ---
fig, ax = plt.subplots()
sns.histplot(df["eau_par_personne_litres_jour"], bins=30, kde=True,
             color=PALETTE[1], edgecolor="white", ax=ax)
ax.axvline(df["eau_par_personne_litres_jour"].median(), color="#E63946", ls="--", lw=2,
           label=f"Médiane = {df['eau_par_personne_litres_jour'].median():.0f} L/j")
ax.set_title("Distribution de la consommation par personne et par jour")
ax.set_xlabel("Consommation (L/personne/jour)")
ax.set_ylabel("Nombre de ménages")
ax.legend()
plt.savefig("figures/08_histo_conso_personne.png")
plt.show()

# --- G9 : Comparaison mensuelle ---
fig, ax = plt.subplots()
sns.boxplot(data=df, x="mois", y="eau_menage_m3", palette=PALETTE, ax=ax)
ax.set_title("Comparaison de la consommation annuelle : Août vs Septembre 2019")
ax.set_xlabel("Mois")
ax.set_ylabel("Consommation annuelle (m³)")
plt.savefig("figures/09_comparaison_mois.png")
plt.show()

# --- G10 : Top 10 zones ---
top_zones = df.groupby("zone")["eau_menage_m3"].mean().sort_values(ascending=False).head(10)
fig, ax = plt.subplots()
bars = ax.barh(top_zones.index[::-1], top_zones.values[::-1],
               color=sns.color_palette("Blues_r", 10), edgecolor="white")
for bar, val in zip(bars, top_zones.values[::-1]):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
            f"{val:.0f}", va="center", fontweight="bold")
ax.set_title("Top 10 des zones par consommation moyenne annuelle")
ax.set_xlabel("Consommation moyenne (m³/an)")
ax.set_ylabel("Zone")
plt.savefig("figures/10_top_zones.png")
plt.show()

# --- G11 : Impact des équipements ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=df, x="lave_vaisselle", y="eau_menage_m3", palette=PALETTE, ax=axes[0])
axes[0].set_title("Consommation selon présence d'un lave-vaisselle")
axes[0].set_xlabel("Lave-vaisselle")
axes[0].set_ylabel("Consommation (m³/an)")
sns.boxplot(data=df, x="arrosage_jardin", y="eau_menage_m3", palette=PALETTE, ax=axes[1])
axes[1].set_title("Consommation selon arrosage du jardin")
axes[1].set_xlabel("Arrosage jardin")
axes[1].set_ylabel("Consommation (m³/an)")
plt.tight_layout()
plt.savefig("figures/11_impact_equipements.png")
plt.show()

# ============================================================
# ÉTAPE 4 : SYNTHÈSE
# ============================================================
print("\n" + "="*60)
print("SYNTHÈSE DES RÉSULTATS")
print("="*60)
synth = pd.DataFrame({
    "Indicateur": [
        "Nombre de ménages analysés",
        "Consommation moyenne annuelle",
        "Consommation médiane annuelle",
        "Écart-type",
        "Consommation moyenne par personne/jour",
        "Part salle de bain",
        "Part cuisine",
        "Part extérieur",
        "Corrélation personnes/consommation",
    ],
    "Valeur": [
        f"{len(df)}",
        f"{df['eau_menage_m3'].mean():.0f} m³/an",
        f"{df['eau_menage_m3'].median():.0f} m³/an",
        f"{df['eau_menage_m3'].std():.0f} m³/an",
        f"{df['eau_par_personne_litres_jour'].mean():.0f} L/j",
        f"{df['part_sdb_pct'].mean():.1f} %",
        f"{df['part_cuisine_pct'].mean():.1f} %",
        f"{df['part_exterieur_pct'].mean():.1f} %",
        f"r = {r:.2f}",
    ]
})
print(synth.to_string(index=False))
synth.to_csv("figures/tableau_synthese.csv", index=False)

print("\n✅ ANALYSE TERMINÉE — 11 graphiques sauvegardés dans /figures")

# ============================================================
# FIGURE DU RAPPORT : consommation selon le nombre de personnes
# (fichier Yorkshire complet, le même que dans le rapport)
# ============================================================
df_york = pd.read_csv("Yorkshire Water consumer habits.csv",
                      low_memory=False).drop_duplicates()

plt.figure(figsize=(9, 5))
sns.boxplot(data=df_york,
            x="Number-Of-People",
            y="Household-Water-Use-Litres-Yearly",
            color=PALETTE[1],
            showfliers=False)
plt.title("Consommation du ménage selon le nombre de personnes")
plt.xlabel("Nombre de personnes")
plt.ylabel("Consommation annuelle (litres)")
plt.tight_layout()
plt.savefig("boxplot_taille.png", dpi=300)
plt.show()

print(f"Ménages analysés : {len(df_york)}")
print(df_york.groupby("Number-Of-People")["Household-Water-Use-Litres-Yearly"]
      .agg(["count", "median"]))