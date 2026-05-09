"""Featurization for AHO cross-scaffold ML study."""
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

import warnings
warnings.filterwarnings('ignore')

DF_PATH = "AHO/extracted/AHO-Dataset/aho_dataset.csv"

def safe_mol(smi):
    if pd.isna(smi) or smi == '':
        return None
    try:
        m = Chem.MolFromSmiles(str(smi))
        return m
    except Exception:
        return None

def morgan_fp(smi, n_bits=512, radius=2):
    m = safe_mol(smi)
    if m is None:
        return np.zeros(n_bits, dtype=np.uint8)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    from rdkit.DataStructs import ConvertToNumpyArray
    ConvertToNumpyArray(fp, arr)
    return arr

# Compact, interpretable RDKit descriptor set (chemistry-meaningful, fast)
DESC_FUNCS = {
    'MolWt': Descriptors.MolWt,
    'LogP': Descriptors.MolLogP,
    'TPSA': Descriptors.TPSA,
    'NumHBA': Descriptors.NumHAcceptors,
    'NumHBD': Descriptors.NumHDonors,
    'NumRotBonds': Descriptors.NumRotatableBonds,
    'NumAromaticRings': Descriptors.NumAromaticRings,
    'NumAliphaticRings': Descriptors.NumAliphaticRings,
    'NumHeteroatoms': Descriptors.NumHeteroatoms,
    'FractionCSP3': Descriptors.FractionCSP3,
    'BalabanJ': Descriptors.BalabanJ,
    'BertzCT': Descriptors.BertzCT,
    'NumSaturatedRings': Descriptors.NumSaturatedRings,
    'HeavyAtomCount': Descriptors.HeavyAtomCount,
    'NumHeavyAtoms': lambda m: m.GetNumHeavyAtoms(),
}

def rdkit_descriptors(smi):
    m = safe_mol(smi)
    if m is None:
        return np.zeros(len(DESC_FUNCS), dtype=np.float32)
    out = []
    for name, f in DESC_FUNCS.items():
        try:
            v = f(m)
            if not np.isfinite(v):
                v = 0.0
        except Exception:
            v = 0.0
        out.append(v)
    return np.array(out, dtype=np.float32)

def featurize_row(row, n_bits=512):
    react_fp = morgan_fp(row['Reactant SMILES'], n_bits=n_bits)
    lig_fp = morgan_fp(row['Ligand SMILES'], n_bits=n_bits)
    react_desc = rdkit_descriptors(row['Reactant SMILES'])
    lig_desc = rdkit_descriptors(row['Ligand SMILES'])
    return react_fp, lig_fp, react_desc, lig_desc

def main():
    df = pd.read_csv(DF_PATH, index_col=0)
    print(f"Loaded {len(df)} reactions")
    
    # Numeric/categorical conditions
    df['Pressure/atm'] = pd.to_numeric(df['Pressure/atm'], errors='coerce').fillna(df['Pressure/atm'].median())
    df['Temperature/C'] = pd.to_numeric(df['Temperature/C'], errors='coerce').fillna(df['Temperature/C'].median())
    df['S/C'] = pd.to_numeric(df['S/C'], errors='coerce').fillna(df['S/C'].median())
    df['log_SC'] = np.log10(df['S/C'].clip(lower=1))
    
    # Featurize substrates and ligands
    print("Featurizing substrates and ligands...")
    n = len(df)
    react_fps = np.zeros((n, 512), dtype=np.uint8)
    lig_fps = np.zeros((n, 512), dtype=np.uint8)
    react_descs = np.zeros((n, len(DESC_FUNCS)), dtype=np.float32)
    lig_descs = np.zeros((n, len(DESC_FUNCS)), dtype=np.float32)
    sol_descs = np.zeros((n, len(DESC_FUNCS)), dtype=np.float32)
    
    for i, (_, row) in enumerate(df.iterrows()):
        if i % 2000 == 0:
            print(f"  {i}/{n}")
        react_fps[i], lig_fps[i], react_descs[i], lig_descs[i] = featurize_row(row)
        sol_descs[i] = rdkit_descriptors(row['Solvent SMILES'])
    
    # Save all
    np.save('react_fps.npy', react_fps)
    np.save('lig_fps.npy', lig_fps)
    np.save('react_descs.npy', react_descs)
    np.save('lig_descs.npy', lig_descs)
    np.save('sol_descs.npy', sol_descs)
    
    # Save metadata frame
    keep = ['Metal', 'Pressure/atm', 'Temperature/C', 'log_SC', 'ddG', 'ee', 
            'Scaffold type', 'Olefin Type', 'DOI']
    df[keep].to_parquet('meta.parquet')
    
    print(f"\nSaved features. Shapes:")
    print(f"  react_fps: {react_fps.shape}")
    print(f"  lig_fps: {lig_fps.shape}")
    print(f"  react_descs: {react_descs.shape}")
    print(f"  lig_descs: {lig_descs.shape}")
    print(f"  sol_descs: {sol_descs.shape}")

if __name__ == '__main__':
    main()
