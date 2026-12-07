"""Write the manifest as a readable CSV: PDB entry, chains, ligand, split, quality.

data/meta/manifest.parquet names every row by PLINDER ids that pack several
fields into one string, next to ~60 long-named columns. This unpacks the ids
into their own columns and keeps the PLINDER columns a person actually reads,
under short names, so the table opens cleanly in a spreadsheet:

    python src/manifest_csv.py                                # every row
    python src/manifest_csv.py --where strict_rep             # the strict set
    python src/manifest_csv.py --where pass_all --split val test
    python src/manifest_csv.py --pdb 1stp 3ert --out out/1stp_3ert.csv
    python src/manifest_csv.py --ccd HEM ATP --limit 200
    python src/manifest_csv.py --extra system_pocket_validation_average_occupancy
    python src/manifest_csv.py --all_columns --out out/manifest_full.tsv

One row per manifest row, i.e. per (system, ligand), sorted by system_id.
A .tsv output path writes tab separated; anything else is comma separated.

ID layout (ids.py has the parsing rules):
    system_id    pdb__biounit__receptorchains__ligandchains   1abc__1__1.A_1.B__1.C_1.D
    ligand_id    pdb__biounit__ligandchain                    1abc__1__1.C
    receptor_key the first three fields of system_id          1abc__1__1.A_1.B

Chains are PLINDER labels, <copy>.<label_asym_id>: "2.A" is the second copy of
mmCIF chain A in the biological assembly. label_asym_id is the mmCIF chain, NOT
the author chain that the RCSB page shows first (auth_asym_id). The two usually
agree for protein chains and usually differ for ligands, which mmCIF gives
chains of their own. When a cell holds several chains, they are space separated.

`ligand_chain` is THIS row's ligand, the one its CCD code and SMILES describe.
`other_ligand_chains` lists every other ligand chain PLINDER put in the same
system (cofactors, ions, a second copy of the ligand...).

pandas + pyarrow only (CPU venv). Reads the manifest and writes one file.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ids import ligand_chain, receptor_key  # noqa: E402

# (output name, manifest column, decimals or None), in output order, after the
# columns unpacked from the ids. Manifest columns that are absent are skipped
# with a note, as build_manifest.py does for PLINDER columns.
COLUMNS = [
    ("ligand_ccd", "ligand_ccd_code", None),
    ("ligand_smiles", "ligand_rdkit_canonical_smiles", None),
    ("ligand_mw", "ligand_molecular_weight", 1),
    ("ligand_heavy_atoms", "ligand_num_heavy_atoms", None),
    ("ligand_interactions", "ligand_num_interactions", None),
    ("ligand_is_cofactor", "ligand_is_cofactor", None),
    ("ligand_is_covalent", "ligand_is_covalent", None),
    ("ligand_is_oligo", "ligand_is_oligo", None),
    ("split", "split", None),
    ("resolution_A", "entry_resolution", 2),
    ("pocket_residues", "system_proper_num_pocket_residues", None),
    ("uniprot", "system_pocket_UniProt", None),
    ("pfam", "system_pocket_Pfam", None),
    ("pass_all", "pass_all", None),
    ("strict_rep", "strict_rep", None),
]

# Last, for joining back to the manifest and to everything keyed by them.
ID_COLUMNS = ["system_id", "ligand_id", "receptor_key"]


def _join(v):
    """A cell as text. Some PLINDER columns hold lists (several UniProt
    accessions or Pfam families for one pocket); those become space separated."""
    if isinstance(v, str) or v is None:
        return v
    if hasattr(v, "__len__"):                      # list, tuple, numpy array
        return " ".join(str(x) for x in v)
    return v


def select(df, split=None, where=(), pdb=None, ccd=None):
    """Rows passing every filter given. A null in a `where` column fails."""
    if split:
        df = df[df["split"].isin(split)]
    for c in where:
        df = df[df[c].fillna(False).astype(bool)]
    if pdb:
        want = {p.lower() for p in pdb}
        df = df[df["system_id"].str.split("__").str[0].str.lower().isin(want)]
    if ccd:
        want = {c.upper() for c in ccd}
        df = df[df["ligand_ccd_code"].astype(str).str.upper().isin(want)]
    return df


def readable(df, extra=()):
    """Manifest rows -> the readable table."""
    parts = df["system_id"].str.split("__")
    out = pd.DataFrame(index=df.index)
    out["pdb_id"] = parts.str[0]
    out["biounit"] = parts.str[1]
    rec = parts.str[2].fillna("").str.split("_")
    out["receptor_chains"] = rec.str.join(" ")
    out["n_receptor_chains"] = rec.map(lambda c: sum(1 for x in c if x))

    lig_all = parts.str[3].fillna("").str.split("_")
    if "ligand_id" in df.columns:
        this = df["ligand_id"].map(lambda s: next(iter(ligand_chain(s)), ""))
    else:
        # Without ligand_id a multi-ligand system cannot say which chain is
        # this row's; leave the column empty rather than guess.
        this = pd.Series("", index=df.index)
    out["ligand_chain"] = this
    out["other_ligand_chains"] = [
        " ".join(c for c in chains if c and c != mine)
        for chains, mine in zip(lig_all, this)
    ]

    for name, col, decimals in COLUMNS:
        if col not in df.columns:
            continue
        v = df[col]
        if decimals is not None:
            v = v.round(decimals)
        elif v.dtype == object:
            v = v.map(_join)
        out[name] = v

    for c in extra:
        if c in df.columns and c not in out.columns:
            v = df[c]
            out[c] = v.map(_join) if v.dtype == object else v

    for c in ID_COLUMNS:
        if c in df.columns:
            out[c] = df[c]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/meta/manifest.parquet")
    ap.add_argument("--out", default="data/meta/manifest_readable.csv",
                    help="output path; a .tsv suffix writes tab separated")
    ap.add_argument("--split", nargs="+", choices=["train", "val", "test"],
                    help="only these PLINDER splits")
    ap.add_argument("--where", nargs="+", default=[], metavar="COL",
                    help="only rows where all these boolean columns are true, "
                         "e.g. strict_rep, pass_all, pass_resolution")
    ap.add_argument("--pdb", nargs="+", metavar="ID", help="only these PDB entries")
    ap.add_argument("--ccd", nargs="+", metavar="CODE", help="only these ligand CCD codes")
    ap.add_argument("--limit", type=int, help="write at most this many rows")
    ap.add_argument("--extra", nargs="+", default=[], metavar="COL",
                    help="also write these manifest columns, under their own names")
    ap.add_argument("--all_columns", action="store_true",
                    help="also write every manifest column not already in the table")
    a = ap.parse_args()

    if not Path(a.manifest).exists():
        sys.exit(f"no manifest at {a.manifest} (pass --manifest)")

    import pyarrow.parquet as pq

    have = pq.read_schema(a.manifest).names
    unknown = [c for c in a.where + a.extra if c not in have]
    if unknown:
        flags = [c for c in have if c.startswith("pass_")] + ["strict_rep"]
        sys.exit(f"not in the manifest: {unknown}\nboolean columns: {' '.join(flags)}")

    extra = list(a.extra)
    if a.all_columns:
        shown = {col for _, col, _ in COLUMNS} | set(ID_COLUMNS)
        extra += [c for c in have if c not in shown and c not in extra]

    want = (["system_id", "split", "ligand_ccd_code"] + [c for _, c, _ in COLUMNS]
            + ID_COLUMNS + a.where + extra)
    df = pd.read_parquet(a.manifest, columns=[c for c in dict.fromkeys(want) if c in have])
    absent = [c for _, c, _ in COLUMNS if c not in df.columns]
    if absent:
        print(f"[note] not in this manifest, left out: {absent}")
    n_all = len(df)

    df = select(df, a.split, a.where, a.pdb, a.ccd)
    df = df.sort_values([c for c in ("system_id", "ligand_id") if c in df.columns])
    if a.limit is not None:
        df = df.head(a.limit)
    if df.empty:
        sys.exit(f"no rows left of {n_all} after the filters; nothing written")

    out = readable(df, extra)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, sep="\t" if path.suffix == ".tsv" else ",")

    print(f"{len(out)} of {n_all} rows -> {path}")
    print(f"  {out['pdb_id'].nunique()} PDB entries, "
          f"{df['system_id'].map(receptor_key).nunique()} receptors, "
          f"{out['ligand_ccd'].nunique() if 'ligand_ccd' in out else '?'} ligand CCD codes")
    if "split" in out:
        print(f"  splits: {out['split'].value_counts().to_dict()}")
    print(f"  {len(out.columns)} columns: {' '.join(out.columns)}")


if __name__ == "__main__":
    main()
