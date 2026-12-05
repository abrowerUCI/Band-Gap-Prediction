#!/usr/bin/env python3

import os
import pickle
from tqdm import tqdm
import pandas as pd

from mp_api.client import MPRester

from matminer.featurizers.composition import ElementProperty, Stoichiometry
from matminer.featurizers.structure import DensityFeatures, SiteStatsFingerprint
from matminer.featurizers.site import CrystalNNFingerprint

# =============================
# Configuration
# =============================

API_KEY = os.getenv("PMG_MAPI_KEY")
if not API_KEY:
    raise ValueError("Please set PMG_MAPI_KEY environment variable")

CACHE_DIR = "cache"
SUMMARY_CACHE = os.path.join(CACHE_DIR, "summaries_1or2_stable.pkl")
FEATURE_CACHE = os.path.join(CACHE_DIR, "features_1or2_stable.pkl")

os.makedirs(CACHE_DIR, exist_ok=True)

# =============================
# Step 1: Fetch stable 1- or 2-element materials
# =============================

if os.path.exists(SUMMARY_CACHE):
    print("Loading cached data (stable 1-2 element materials)...")
    with open(SUMMARY_CACHE, "rb") as f:
        df = pickle.load(f)
else:
    print("Fetching stable materials with 1 or 2 elements from Materials Project...")

    material_ids = []
    formulas = []
    band_gaps = []
    formation_energies = []
    is_stables = []
    structures = []

    with MPRester(API_KEY) as mpr:
        docs = mpr.materials.summary.search(
            num_elements=[1, 2],   # Recommended name (nelements also works as alias)
            is_stable=True,
            fields=[
                "material_id",
                "formula_pretty",
                "band_gap",
                "formation_energy_per_atom",
                "is_stable",
                "structure"
            ],
            chunk_size=1000
        )

        for doc in tqdm(docs, desc="Downloading materials"):
            material_ids.append(doc.material_id)
            formulas.append(doc.formula_pretty)
            band_gaps.append(doc.band_gap)
            formation_energies.append(doc.formation_energy_per_atom)
            is_stables.append(doc.is_stable)
            structures.append(doc.structure)

    print(f"Retrieved {len(material_ids)} materials")

    df = pd.DataFrame({
        "material_id": material_ids,
        "formula_pretty": formulas,
        "band_gap": band_gaps,
        "formation_energy_per_atom": formation_energies,
        "is_stable": is_stables,
        "structure": structures,
    })

    with open(SUMMARY_CACHE, "wb") as f:
        pickle.dump(df, f)

df = df[df.structure.notnull()].reset_index(drop=True)
print(f"Usable materials: {len(df)}")

# =============================
# Step 3: Featurization (safe on macOS)
# =============================

if os.path.exists(FEATURE_CACHE):
    print("Loading cached features...")
    with open(FEATURE_CACHE, "rb") as f:
        data = pickle.load(f)
else:
    print("Computing features...")

    comp_featurizers = [Stoichiometry(), ElementProperty.from_preset("magpie")]
    struct_featurizers = [
        DensityFeatures(),
        SiteStatsFingerprint(CrystalNNFingerprint.from_preset("ops"), stats=["mean", "std"])
    ]

    # Disable multiprocessing for each featurizer (critical on macOS)
    for f in comp_featurizers + struct_featurizers:
        f.set_n_jobs(1)

    df["composition"] = df.structure.apply(lambda s: s.composition)

    print("Featurizing composition...")
    for f in tqdm(comp_featurizers):
        df = f.featurize_dataframe(df, "composition", ignore_errors=True)

    print("Featurizing structure...")
    for f in tqdm(struct_featurizers):
        df = f.featurize_dataframe(df, "structure", ignore_errors=True)

    targets = df[["band_gap", "formation_energy_per_atom", "is_stable"]]
    feature_cols = [c for c in df.select_dtypes(include="number").columns if c not in targets.columns]
    X = df[feature_cols]

    data = {
        "X": X,
        "y": targets,
        "material_id": df.material_id.values,
        "formula_pretty": df.formula_pretty.values,
    }

    with open(FEATURE_CACHE, "wb") as f:
        pickle.dump(data, f)

print("Done!")
print(f"Final dataset: {data['X'].shape[0]} materials × {data['X'].shape[1]} features")
