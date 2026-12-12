import pandas as pd
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_FILE = "gisaid_arbo_2026_12_02_15.tsv"
OUTPUT_FILE = "submuestreo_lineajes_3III.tsv"
TARGET_TOTAL = 800
ASIA_RATIO = 0.15  # ~15% of the non-Mexico total for Asia

# ==========================================
# 2. PROCESSING FUNCTIONS
# ==========================================
def load_and_clean_data(filepath):
    df = pd.read_csv(filepath, sep="\t", low_memory=False)
    
    # Clean whitespace and extract Region / Country
    locations = df["Location"].astype(str).str.split("/", expand=True)
    df["Region"] = locations[0].str.strip() if 0 in locations.columns else "Unknown"
    df["Country"] = locations[1].str.strip() if 1 in locations.columns else "Unknown"
    
    # Extract collection year
    df["Year"] = pd.to_datetime(df["Collection date"], errors="coerce").dt.year
    df["Year"] = df["Year"].fillna(df["Collection date"].astype(str).str.extract(r"(\d{4})")[0]).astype(str)
    
    return df

def stratified_subsample(df_subset, target_count, seed=42):
    if len(df_subset) <= target_count or target_count <= 0:
        return df_subset
    
    # Group by Country and Year to distribute homogeneously
    grouped = df_subset.groupby(["Country", "Year"], group_keys=False)
    n_groups = len(grouped)
    cap_per_group = max(1, target_count // n_groups)
    
    # Sample up to the cap per Country-Year combination
    sampled = grouped.apply(lambda x: x.sample(n=min(len(x), cap_per_group), random_state=seed))
    
    # Fill remaining quota if spots are still available
    if len(sampled) < target_count:
        remaining = target_count - len(sampled)
        pool = df_subset.drop(sampled.index, errors="ignore")
        if len(pool) > 0:
            extra = pool.sample(n=min(len(pool), remaining), random_state=seed)
            sampled = pd.concat([sampled, extra])
            
    if len(sampled) > target_count:
        sampled = sampled.sample(n=target_count, random_state=seed)
        
    return sampled

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
def main():
    df = load_and_clean_data(INPUT_FILE)

    
    # Flexible lineage filter (covers underscores and dots)
    valid_lineages = ("3III_B", "3III_C", "3III.B", "3III.C")
    mask_lineage = df["Lineage"].astype(str).str.startswith(valid_lineages)
    
    # Target regions filter
    valid_regions = ["North America", "South America", "Asia"]
    df_filtered = df[mask_lineage & df["Region"].isin(valid_regions)].copy()
    
    # 1. Samples from Mexico (100%)
    df_mexico = df_filtered[df_filtered["Country"] == "Mexico"].copy()
    mexico_count = len(df_mexico)
    
    # 2. Quota allocation for the rest
    remaining_quota = max(0, TARGET_TOTAL - mexico_count)
    asia_quota = int(remaining_quota * ASIA_RATIO)
    americas_quota = remaining_quota - asia_quota
    
    # 3. Subsampling by region
    df_others = df_filtered[df_filtered["Country"] != "Mexico"]
    df_asia = df_others[df_others["Region"] == "Asia"]
    df_americas = df_others[df_others["Region"] != "Asia"]
    
    sampled_asia = stratified_subsample(df_asia, asia_quota)
    sampled_americas = stratified_subsample(df_americas, americas_quota)
    
    # Consolidate result
    df_final = pd.concat([df_mexico, sampled_americas, sampled_asia]).drop_duplicates(subset=["Accession ID"])
    df_final.to_csv(OUTPUT_FILE, sep="\t", index=False)
    
    print("--- SUBSAMPLING RESULTS ---")
    print(f"Mexico (100% retained): {len(df_mexico)}")
    print(f"Americas / Caribbean: {len(sampled_americas)}")
    print(f"Asia (reduced proportion): {len(sampled_asia)}")
    print(f"Total selected sequences: {len(df_final)}")
    print(f"Years represented ({len(df_final['Year'].unique())}): {sorted(df_final['Year'].unique().tolist())}")

if __name__ == "__main__":
    main()