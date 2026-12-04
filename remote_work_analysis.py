from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")


def load_and_clean_datasets(path_2020="2020_rws.csv", path_2021="2021_rws.csv"):
    # Load survey datasets for 2020 and 2021
    df_2020 = pd.read_csv(path_2020)
    df_2021 = pd.read_csv(path_2021)

    # Strip leading and trailing whitespace across all string columns
    for frame in (df_2020, df_2021):
        for col in frame.select_dtypes(include=["object", "string"]).columns:
            frame[col] = frame[col].where(frame[col].isna(), frame[col].astype(str).str.strip())

    return df_2020, df_2021


def find_col(df, keywords):
    # Return the first column name containing any of the given keywords
    for kw in keywords:
        matches = [c for c in df.columns if kw.lower() in c.lower()]
        if matches:
            return matches[0]
    return None


# Map categorical hourly remote productivity responses onto a numeric percentage scale
PROD_MAP = {
    "50% or more less productive": -50.0,
    "40% less productive": -40.0,
    "30% less productive": -30.0,
    "20% less productive": -20.0,
    "10% less productive": -10.0,
    "About the same": 0.0,
    "10% more productive": 10.0,
    "20% more productive": 20.0,
    "30% more productive": 30.0,
    "40% more productive": 40.0,
    "50% or more more productive": 50.0,
}


def map_productivity(val):
    if pd.isna(val):
        return np.nan
    text = str(val).strip()
    if text in PROD_MAP:
        return PROD_MAP[text]
    for label, score in PROD_MAP.items():
        if label.lower() in text.lower():
            return score
    return np.nan


def standardize_time_bucket(val):
    # Normalize remote-work percentage categories across survey waves
    if pd.isna(val):
        return np.nan
    low = str(val).strip().lower()
    if "not" in low or "never" in low:
        return "0% (None)"
    if "less than 10" in low:
        return "<10%"
    if "50%" in low:
        return "50%"
    if "100%" in low:
        return "100% (Full)"
    return str(val).strip()


def run_chi_square(s1, s2, label1="2020", label2="2021"):
    # Reset indices prior to concatenation to avoid duplicate index issues
    combined = pd.concat(
        [
            pd.DataFrame({"Group": label1, "Value": s1.dropna().reset_index(drop=True)}),
            pd.DataFrame({"Group": label2, "Value": s2.dropna().reset_index(drop=True)}),
        ],
        ignore_index=True,
    )
    ct = pd.crosstab(combined["Group"], combined["Value"])
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n_total = ct.to_numpy().sum()
    min_dim = min(ct.shape) - 1
    cramers_v = np.sqrt(chi2 / (n_total * min_dim)) if (n_total > 0 and min_dim > 0) else np.nan
    return {
        "n": int(n_total),
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_val),
        "cramers_v": float(cramers_v),
    }


def run_mann_whitney_mgr_prod(df_2021, mgr_col, prod_score_col):
    # Compare perceived productivity scores between managers and non-managers
    sub = df_2021[[mgr_col, prod_score_col]].dropna()
    groups = sorted(sub[mgr_col].unique())
    if len(groups) < 2:
        return None
    g0 = sub.loc[sub[mgr_col] == groups[0], prod_score_col]
    g1 = sub.loc[sub[mgr_col] == groups[1], prod_score_col]
    u_stat, p_val = stats.mannwhitneyu(g0, g1, alternative="two-sided")
    # Rank-biserial correlation r = 1 - (2 * U) / (n0 * n1)
    r_rb = 1.0 - (2.0 * u_stat) / (len(g0) * len(g1))
    return {
        "group_0": str(groups[0]),
        "n_0": int(len(g0)),
        "mean_0": float(g0.mean()),
        "median_0": float(g0.median()),
        "group_1": str(groups[1]),
        "n_1": int(len(g1)),
        "mean_1": float(g1.mean()),
        "median_1": float(g1.median()),
        "u_stat": float(u_stat),
        "p_value": float(p_val),
        "rank_biserial_r": float(r_rb),
    }


def generate_visualizations(df_2020, df_2021, out_dir="figures"):
    # Create output directory and generate the five core project figures
    out_path = Path(out_dir)
    out_path.mkdir(exist_ok=True)

    c20_pref = find_col(df_2020, ["preferred to work remotely"])
    c21_pref = find_col(df_2021, ["preferred to work remotely"])
    c21_prod = find_col(df_2021, ["how productive are you, each hour, when you work remotely", "productivity"])
    c21_mgr = find_col(df_2021, ["manage people"])
    c21_ind = find_col(df_2021, ["industry"])
    c20_enc = find_col(df_2020, ["encouraged people to work remotely"])
    c21_enc = find_col(df_2021, ["encouraged people to work remotely"])

    buckets = ["0% (None)", "<10%", "10%", "20%", "30%", "40%", "50%", "60%", "70%", "80%", "90%", "100% (Full)"]
    likert = [
        "Strongly disagree",
        "Somewhat disagree",
        "Neither agree nor disagree",
        "Somewhat agree",
        "Strongly agree",
    ]

    # Figure 1: Preferred remote-working time distribution (2020 vs. 2021)
    if c20_pref and c21_pref:
        p20 = (df_2020[c20_pref].dropna().apply(standardize_time_bucket).value_counts(normalize=True) * 100).reindex(buckets).fillna(0)
        p21 = (df_2021[c21_pref].dropna().apply(standardize_time_bucket).value_counts(normalize=True) * 100).reindex(buckets).fillna(0)
        fig, ax = plt.subplots(figsize=(10, 4.2))
        pd.DataFrame({"2020": p20, "2021": p21}).plot(kind="bar", ax=ax, color=["#2b5c8f", "#d97724"], width=0.8)
        ax.set_title("Preferred Remote-Working Time Distribution (2020 vs. 2021)")
        ax.set_ylabel("Share of Respondents (%)")
        ax.tick_params(axis="x", rotation=30)
        plt.tight_layout()
        plt.savefig(out_path / "fig1_preference_2020_2021.png", dpi=200)
        plt.close()

    # Figure 2: Perceived remote productivity score distribution (2021)
    if c21_prod:
        df_2021["prod_score"] = df_2021[c21_prod].apply(map_productivity)
        s_prod = df_2021["prod_score"].dropna()
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.histplot(s_prod, bins=11, discrete=True, color="#2b5c8f", ax=ax)
        ax.axvline(s_prod.median(), color="#d97724", linestyle="--", linewidth=2, label=f"Median: {s_prod.median():+.0f}%")
        ax.set_title("Perceived Remote Productivity Score Distribution (2021)")
        ax.set_xlabel("Productivity Score vs. Workplace (%)")
        ax.set_ylabel("Respondent Count")
        ax.legend()
        plt.tight_layout()
        plt.savefig(out_path / "fig2_productivity_2021.png", dpi=200)
        plt.close()

        # Figure 3: Perceived productivity by management responsibility (2021)
        if c21_mgr:
            fig, ax = plt.subplots(figsize=(8, 4))
            sub_mgr = df_2021[[c21_mgr, "prod_score"]].dropna()
            sns.boxplot(data=sub_mgr, x=c21_mgr, y="prod_score", hue=c21_mgr, palette=["#2b5c8f", "#5b9bd5"], legend=False, ax=ax)
            ax.set_title("Perceived Productivity by Management Responsibility (2021)")
            ax.set_xlabel("Management Responsibility")
            ax.set_ylabel("Productivity Score (%)")
            plt.tight_layout()
            plt.savefig(out_path / "fig3_productivity_managers.png", dpi=200)
            plt.close()

    # Figure 4: Top 8 respondent industries (2021)
    if c21_ind:
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        top_ind = df_2021[c21_ind].dropna().value_counts().head(8).sort_values()
        top_ind.plot(kind="barh", color="#2b5c8f", ax=ax)
        ax.set_title("Top 8 Respondent Industries in 2021 Survey")
        ax.set_xlabel("Number of Respondents")
        plt.tight_layout()
        plt.savefig(out_path / "fig4_top_industries.png", dpi=200)
        plt.close()

    # Figure 5: Organizational encouragement (2020 vs. 2021)
    if c20_enc and c21_enc:
        e20 = (df_2020[c20_enc].dropna().value_counts(normalize=True) * 100).reindex(likert).fillna(0)
        e21 = (df_2021[c21_enc].dropna().value_counts(normalize=True) * 100).reindex(likert).fillna(0)
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        pd.DataFrame({"2020": e20, "2021": e21}).plot(kind="bar", ax=ax, color=["#2b5c8f", "#d97724"], width=0.75)
        ax.set_title("Organizational Encouragement of Remote Work (2020 vs. 2021)")
        ax.set_ylabel("Share of Respondents (%)")
        ax.tick_params(axis="x", rotation=20)
        plt.tight_layout()
        plt.savefig(out_path / "fig5_encouragement_2020_2021.png", dpi=200)
        plt.close()


def main():
    df_2020, df_2021 = load_and_clean_datasets()
    print(f"Loaded 2020: {df_2020.shape} | Loaded 2021: {df_2021.shape}")

    c20_pref = find_col(df_2020, ["preferred to work remotely"])
    c21_pref = find_col(df_2021, ["preferred to work remotely"])
    if c20_pref and c21_pref:
        res_pref = run_chi_square(
            df_2020[c20_pref].apply(standardize_time_bucket),
            df_2021[c21_pref].apply(standardize_time_bucket),
        )
        print("Preference (2020 vs. 2021):", res_pref)

    c21_prod = find_col(df_2021, ["how productive are you, each hour, when you work remotely", "productivity"])
    c21_mgr = find_col(df_2021, ["manage people"])
    if c21_prod and c21_mgr:
        df_2021["prod_score"] = df_2021[c21_prod].apply(map_productivity)
        res_mw = run_mann_whitney_mgr_prod(df_2021, c21_mgr, "prod_score")
        print("Management vs. Productivity (2021):", res_mw)

    generate_visualizations(df_2020, df_2021)
    print("Visualizations saved in figures/")


if __name__ == "__main__":
    main()
