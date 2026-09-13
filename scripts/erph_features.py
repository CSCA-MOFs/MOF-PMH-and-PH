"""Generate the 6750-dimensional element-resolved persistent homology (ERPH) features from MOF CIF structures."""

from __future__ import annotations
import argparse, math, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import gudhi
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from tqdm import tqdm

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k,"1")

VERSION="ERPH_6750_V1"
TARGET_LENGTH=64.0
GRID=np.arange(0,25.0+0.1,0.1,dtype=float)[1:]
DIMS=(0,1,2)

C0=["Li","Na","K","Rb","Cs","Fr","Be","Mg","Ca","Sr","Ba","Ra","Al","Ga","In","Tl","Sn","Pb","Bi"]
C1=["Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Rf","Db","Sg","Bh","Hs","Mt","Ds","Rg","Cn","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr"]
C2=["B","Si","Ge","As","Sb","Te","Po"]
C3=["F","Cl","Br","I","At"]
C4=["O","S","Se"]
C5=["N","P"]
C6=["H"]
C7=["C"]
GROUPS=[("C0",C0),("C1",C1),("C2",C2),("C3",C3),("C4",C4),("C5",C5),("C6",C6),("C7",C7)]
CALL=[x for _,g in GROUPS for x in g]
CHANNELS=GROUPS+[("Call",CALL)]
N_FEATURES=len(CHANNELS)*len(DIMS)*len(GRID)

def norm_id(x):
    s=Path(str(x).strip()).stem
    sl=s.lower()
    for suf in ("_clean","-clean"):
        if sl.endswith(suf):
            s=s[:-len(suf)]
            break
    return s.upper()

def read_ids(path):
    path=Path(path)
    if path.suffix.lower() in {".txt",".list",".ids"}:
        vals=path.read_text(encoding="utf-8").splitlines()
    else:
        try:
            df=pd.read_csv(path)
            vals=df["MOFRefcodes"].tolist() if "MOFRefcodes" in df.columns else pd.read_csv(path,header=None).iloc[:,0].tolist()
        except Exception:
            vals=pd.read_csv(path,header=None).iloc[:,0].tolist()
    return list(dict.fromkeys(norm_id(x) for x in vals if str(x).strip()))

def cif_index(root):
    out={}
    for p in sorted(Path(root).rglob("*.cif")):
        k=norm_id(p.stem)
        if k in out and out[k]!=p:
            raise RuntimeError(f"Duplicate normalized CIF identifier: {k}")
        out[k]=p
    return out

def selected_cifs(root,ids_file=None):
    idx=cif_index(root)
    if ids_file is None:
        return sorted(idx.items())
    ids=read_ids(ids_file)
    missing=[x for x in ids if x not in idx]
    if missing:
        raise FileNotFoundError(f"{len(missing)} CIFs missing: {', '.join(missing[:20])}")
    return [(x,idx[x]) for x in ids]

def point_cloud(cif):
    s=Structure.from_file(str(cif),primitive=False)
    reps=[round(TARGET_LENGTH/s.lattice.a),round(TARGET_LENGTH/s.lattice.b),round(TARGET_LENGTH/s.lattice.c)]
    if any(n<=0 for n in reps):
        raise ValueError(f"Invalid supercell replication {reps} for {cif}")
    s.make_supercell(reps)
    return np.array([[site.species_string,site.x,site.y,site.z] for site in s],dtype=object)

def channel_points(data,elements):
    pieces=[data[data[:,0]==e] for e in elements]
    pieces=[x for x in pieces if len(x)]
    return np.concatenate(pieces,axis=0)[:,1:].astype(float) if pieces else np.empty((0,3),dtype=float)

def betti(points):
    out=np.zeros((3,len(GRID)),dtype=np.int32)
    if len(points)==0:
        return out
    if len(points)==1:
        out[0,:]=1
        return out
    ph=gudhi.AlphaComplex(points=points).create_simplex_tree().persistence()
    for dim,(b,d) in ph:
        if dim not in DIMS:
            continue
        birth=2.0*math.sqrt(max(float(b),0.0))
        death=2.0*math.sqrt(max(float(d),0.0)) if math.isfinite(float(d)) else math.inf
        start=np.searchsorted(GRID,birth,side="left")
        stop=len(GRID) if not math.isfinite(death) else np.searchsorted(GRID,death,side="left")
        if stop>start:
            out[dim,start:stop]+=1
    return out

def one(item):
    mof,cif=item
    data=point_cloud(cif)
    blocks=[betti(channel_points(data,elements)).reshape(-1) for _,elements in CHANNELS]
    feat=np.concatenate(blocks).astype(np.int32)
    if len(feat)!=6750:
        raise RuntimeError(f"{mof}: expected 6750 features, got {len(feat)}")
    return mof,feat

def columns():
    return [f"{c}_H{d}_a{a:.1f}" for c,_ in CHANNELS for d in DIMS for a in GRID]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cif-dir",type=Path,required=True)
    p.add_argument("--ids-file",type=Path)
    p.add_argument("--output",type=Path,default=Path("results/erph_features.csv.gz"))
    p.add_argument("--n-jobs",type=int,default=1)
    p.add_argument("--version",action="store_true")
    a=p.parse_args()

    if a.version:
        print(VERSION)
        return

    items=selected_cifs(a.cif_dir,a.ids_file)
    cols=columns()
    if len(cols)!=6750 or N_FEATURES!=6750:
        raise RuntimeError("ERPH feature dimension must be 6750")

    results={}
    errors=[]

    if a.n_jobs==1:
        for item in tqdm(items,desc="ERPH",unit="MOF"):
            try:
                k,v=one(item)
                results[k]=v
            except Exception as e:
                errors.append((item[0],f"{type(e).__name__}: {e}"))
    else:
        with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
            fut={ex.submit(one,item):item[0] for item in items}
            for f in tqdm(as_completed(fut),total=len(fut),desc="ERPH",unit="MOF"):
                try:
                    k,v=f.result()
                    results[k]=v
                except Exception as e:
                    errors.append((fut[f],f"{type(e).__name__}: {e}"))

    a.output.parent.mkdir(parents=True,exist_ok=True)

    if errors:
        ep=a.output.with_name(a.output.name+".errors.csv")
        pd.DataFrame(errors,columns=["MOFRefcodes","error"]).to_csv(ep,index=False)
        raise RuntimeError(f"{len(errors)} structures failed; see {ep}")

    ids=[x for x,_ in items]
    matrix=np.vstack([results[x] for x in ids])
    df=pd.DataFrame(matrix,columns=cols)
    df.insert(0,"MOFRefcodes",ids)
    df.to_csv(a.output,index=False)

    print(f"VERSION={VERSION}")
    print(f"ROWS={len(df)}")
    print(f"FEATURES={len(cols)}")
    print("GRID=0.1..25.0")
    print("ALPHA_CONVERSION=2*sqrt")
    print("DEDUPLICATION=NO")
    print("MAX_ALPHA_TRUNCATION=NO")
    print(f"OUTPUT={a.output}")
    print("STATUS=PASS")

if __name__=="__main__":
    main()