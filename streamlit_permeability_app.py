
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path
from io import BytesIO
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score

st.set_page_config(page_title="Cyclic Peptide Permeability Predictor", page_icon="🧪", layout="wide")

DEFAULT_DATA = "cyclic_peptide_final_outputs_plus_validated100.csv"

DIRECT_FEATURES = [
    "tpsa_rdkit",
    "rotatable_bonds_rdkit",
    "hba_rdkit",
    "hbd_rdkit",
    "clogp_rdkit",
    "mw_rdkit",
    "ring_count_rdkit",
    "fraction_csp3_rdkit",
    "nhoh_count_rdkit",
    "no_count_rdkit",
    "n_methylation_count_model",
    "ring_size_model",
    "tpsa_over_rb1",
]

def calc_descriptors(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Could not parse SMILES.")
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    return {
        "mw_rdkit": Descriptors.MolWt(mol),
        "tpsa_rdkit": tpsa,
        "hba_rdkit": rdMolDescriptors.CalcNumHBA(mol),
        "hbd_rdkit": rdMolDescriptors.CalcNumHBD(mol),
        "rotatable_bonds_rdkit": rb,
        "clogp_rdkit": Crippen.MolLogP(mol),
        "heavy_atom_count_rdkit": mol.GetNumHeavyAtoms(),
        "fraction_csp3_rdkit": rdMolDescriptors.CalcFractionCSP3(mol),
        "ring_count_rdkit": rdMolDescriptors.CalcNumRings(mol),
        "formal_charge_rdkit": sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
        "nhoh_count_rdkit": Lipinski.NHOHCount(mol),
        "no_count_rdkit": Lipinski.NOCount(mol),
        "tpsa_over_rb1": tpsa / (rb + 1.0),
    }

def scaffold_from_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "invalid"
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        return scaffold if scaffold else smiles
    except Exception:
        return smiles

def mol_from_smiles(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Could not parse SMILES.")
    return mol

def fp_from_mol(mol):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return gen.GetFingerprint(mol)

def permeability_category(logpapp: float) -> str:
    if logpapp > -5.7:
        return "High"
    if logpapp >= -6.3:
        return "Borderline"
    return "Poor"

def confidence_from_similarity(max_sim: float) -> str:
    if max_sim >= 0.60:
        return "In-domain"
    if max_sim >= 0.40:
        return "Moderate confidence"
    return "Low confidence: chemistry unlike training set"

@st.cache_data
def load_training_data(uploaded_file_bytes=None, uploaded_name=None):
    if uploaded_file_bytes is not None:
        df = pd.read_csv(BytesIO(uploaded_file_bytes))
        source = uploaded_name or "uploaded dataset"
    else:
        path = Path(DEFAULT_DATA)
        if not path.exists():
            raise FileNotFoundError(f"Could not find {DEFAULT_DATA}.")
        df = pd.read_csv(path)
        source = str(path)
    return df, source

@st.cache_resource
def train_models(df_hash_key, _df):
    df = _df.copy()
    df["PAMPA_numeric"] = pd.to_numeric(df["PAMPA_numeric"], errors="coerce")
    df = df.dropna(subset=["smiles", "PAMPA_numeric"]).copy()

    desc_df = pd.DataFrame([calc_descriptors(s) for s in df["smiles"]])
    model_df = pd.concat([df.reset_index(drop=True), desc_df.reset_index(drop=True)], axis=1)

    # Use provided peptide-aware features from the dataset when available.
    model_df["n_methylation_count_model"] = pd.to_numeric(
        model_df.get("n_methylation_count", 0), errors="coerce"
    ).fillna(0.0)
    model_df["ring_size_model"] = pd.to_numeric(
        model_df.get("ring_size", model_df["ring_count_rdkit"]), errors="coerce"
    )
    model_df["ring_size_model"] = model_df["ring_size_model"].fillna(model_df["ring_count_rdkit"])

    model_df = model_df.dropna(subset=DIRECT_FEATURES + ["PAMPA_numeric"]).copy()
    model_df["poor_perm"] = model_df["PAMPA_numeric"] < -6.5
    model_df["scaffold_group"] = model_df["smiles"].apply(scaffold_from_smiles)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(model_df, groups=model_df["scaffold_group"]))
    train = model_df.iloc[train_idx].copy()
    test = model_df.iloc[test_idx].copy()

    X_train = train[DIRECT_FEATURES].copy()
    X_test = test[DIRECT_FEATURES].copy()

    reg = RandomForestRegressor(
        n_estimators=220,
        random_state=42,
        min_samples_leaf=3,
        n_jobs=-1
    )
    reg.fit(X_train, train["PAMPA_numeric"])
    reg_pred = reg.predict(X_test)

    clf = RandomForestClassifier(
        n_estimators=220,
        random_state=42,
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=-1
    )
    clf.fit(X_train, train["poor_perm"])
    poor_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "reg_r2": r2_score(test["PAMPA_numeric"], reg_pred),
        "reg_mae": mean_absolute_error(test["PAMPA_numeric"], reg_pred),
        "poor_auc": roc_auc_score(test["poor_perm"], poor_prob) if test["poor_perm"].nunique() > 1 else float("nan"),
        "poor_rate": float(train["poor_perm"].mean()),
    }

    reg_feature_importance = pd.DataFrame({
        "feature": DIRECT_FEATURES,
        "importance": reg.feature_importances_,
    }).sort_values("importance", ascending=False)

    clf_feature_importance = pd.DataFrame({
        "feature": DIRECT_FEATURES,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False)

    train_mols = [mol_from_smiles(s) for s in train["smiles"]]
    train_fps = [fp_from_mol(m) for m in train_mols]

    return reg, clf, metrics, reg_feature_importance, clf_feature_importance, train_fps

def infer_peptide_specific_features_from_smiles(smiles: str):
    # Conservative fallback for inference when metadata like n_methylation_count/ring_size
    # are not directly available from the user input.
    mol = mol_from_smiles(smiles)
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    ring_size_guess = max((len(r) for r in atom_rings), default=0)

    n_methyl_count_guess = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 7:
            continue
        carbon_neighbors = [nbr for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() == 6]
        if len(carbon_neighbors) >= 2:
            has_methyl = False
            for nbr in carbon_neighbors:
                if nbr.GetTotalDegree() == 4:
                    hcount = nbr.GetTotalNumHs()
                    heavy_neighbors = sum(1 for x in nbr.GetNeighbors() if x.GetAtomicNum() > 1)
                    if hcount >= 3 or heavy_neighbors == 1:
                        has_methyl = True
            if has_methyl:
                n_methyl_count_guess += 1

    return float(n_methyl_count_guess), float(ring_size_guess)

def predict_smiles(smiles, reg, clf, train_fps):
    mol = mol_from_smiles(smiles)
    desc = calc_descriptors(smiles)
    n_methyl_guess, ring_size_guess = infer_peptide_specific_features_from_smiles(smiles)

    feature_row = {
        "tpsa_rdkit": desc["tpsa_rdkit"],
        "rotatable_bonds_rdkit": desc["rotatable_bonds_rdkit"],
        "hba_rdkit": desc["hba_rdkit"],
        "hbd_rdkit": desc["hbd_rdkit"],
        "clogp_rdkit": desc["clogp_rdkit"],
        "mw_rdkit": desc["mw_rdkit"],
        "ring_count_rdkit": desc["ring_count_rdkit"],
        "fraction_csp3_rdkit": desc["fraction_csp3_rdkit"],
        "nhoh_count_rdkit": desc["nhoh_count_rdkit"],
        "no_count_rdkit": desc["no_count_rdkit"],
        "n_methylation_count_model": n_methyl_guess,
        "ring_size_model": ring_size_guess,
        "tpsa_over_rb1": desc["tpsa_over_rb1"],
    }
    X = pd.DataFrame([feature_row])

    pred_logpapp = float(reg.predict(X)[0])
    poor_prob = float(clf.predict_proba(X)[0, 1])
    category = permeability_category(pred_logpapp)

    query_fp = fp_from_mol(mol)
    sims = DataStructs.BulkTanimotoSimilarity(query_fp, train_fps)
    max_sim = max(sims) if sims else 0.0
    confidence = confidence_from_similarity(max_sim)

    return {
        "pred_logpapp": pred_logpapp,
        "pred_papp_cm_s": 10 ** pred_logpapp,
        "category": category,
        "poor_prob": poor_prob,
        "confidence": confidence,
        "max_similarity": max_sim,
        "features": feature_row,
    }

st.title("🧪 Cyclic Peptide Permeability Predictor")
st.write(
    "Dual-model version: direct regression for log10(Papp, cm/s) plus a conservative "
    "poor-permeability classifier. Validation uses a scaffold-grouped split."
)

with st.sidebar:
    st.header("Training data")
    uploaded = st.file_uploader("Optional: upload corrected training CSV", type=["csv"])
    st.caption("If you do not upload a file, the app looks for the corrected CSV next to the app.")
    uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
    uploaded_name = uploaded.name if uploaded is not None else None

df, source = load_training_data(uploaded_bytes, uploaded_name)
df_hash_key = f"{len(df)}_{hash(tuple(df.columns))}_{source}"
reg, clf, metrics, reg_feature_importance, clf_feature_importance, train_fps = train_models(df_hash_key, df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Regression R²", f"{metrics['reg_r2']:.3f}")
c2.metric("Regression MAE", f"{metrics['reg_mae']:.3f}")
c3.metric("Poor-perm ROC AUC", "NA" if pd.isna(metrics["poor_auc"]) else f"{metrics['poor_auc']:.3f}")
c4.metric("Poor-perm rate (train)", f"{100*metrics['poor_rate']:.1f}%")

with st.expander("Model details", expanded=False):
    st.write(f"Training source: `{source}`")
    st.write("Regression feature importance:")
    st.dataframe(reg_feature_importance, hide_index=True, width="stretch")
    st.write("Poor-permeability classifier feature importance:")
    st.dataframe(clf_feature_importance, hide_index=True, width="stretch")
    st.caption(
        "Displayed category is derived from predicted log10(Papp, cm/s): "
        "High > -5.7, Borderline -6.3 to -5.7, Poor < -6.3. "
        "The separate poor-permeability probability uses a stricter classifier target: logPapp < -6.5."
    )

st.subheader("Predict from SMILES")
default_smiles = df["smiles"].dropna().iloc[0]
smiles = st.text_area("Paste cyclic peptide SMILES", value=default_smiles, height=140)

if st.button("Predict permeability", type="primary"):
    try:
        result = predict_smiles(smiles, reg, clf, train_fps)

        a, b, c = st.columns(3)
        a.metric("Predicted log10(Papp, cm/s)", f"{result['pred_logpapp']:.3f}")
        b.metric("Predicted Papp (cm/s)", f"{result['pred_papp_cm_s']:.2e}")
        c.metric("Predicted category", result["category"])

        d, e = st.columns(2)
        d.metric("Probability of poor permeability", f"{100*result['poor_prob']:.1f}%")
        e.metric("Confidence", result["confidence"])

        st.metric("Nearest-train similarity", f"{result['max_similarity']:.2f}")

        st.write("### Features used for prediction")
        feat_df = pd.DataFrame({"feature": list(result["features"].keys()), "value": list(result["features"].values())})
        st.dataframe(feat_df, hide_index=True, width="stretch")

        if result["confidence"].startswith("Low confidence"):
            st.warning("Low confidence: this chemistry appears unlike the training set.")
        if result["poor_prob"] >= 0.60:
            st.error("Elevated risk of poor permeability.")
        elif result["poor_prob"] >= 0.35:
            st.warning("Moderate risk of poor permeability.")
        else:
            st.success("Lower modeled risk of poor permeability.")

    except Exception as e:
        st.error(str(e))

st.markdown("---")
st.caption(
    "Use as a prioritization tool, not a definitive assay replacement. "
    "Predictions are more reliable for chemistry similar to the training set."
)
