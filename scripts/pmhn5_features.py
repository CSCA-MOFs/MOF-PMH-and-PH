"""Generate 1920-dimensional PMHN5 features from periodic metal-centered MOF environments."""

from __future__ import annotations
import argparse, hashlib, itertools, json, math, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import gudhi
import networkx as nx
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from tqdm import tqdm

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k,"1")

VERSION="PMHN5_1920_V1"
C0={"Li","Na","K","Rb","Cs","Fr","Be","Mg","Ca","Sr","Ba","Ra","Al","Ga","In","Tl","Sn","Pb","Bi"}
C1={"Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Rf","Db","Sg","Bh","Hs","Mt","Ds","Rg","Cn","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr"}
METALS=tuple(sorted(C0|C1))
DONORS=frozenset({"N","O","S","Se","P","F","Cl","Br","I"})
CHANNELS=("LOCAL_C","LOCAL_DONOR","LOCAL_ALL_HEAVY")
AGGREGATIONS=("MAX","MEAN")
Q_VALUES=(1,2,3,4)
H_DIMS=(0,1)
MAYER_ORDER=5
OMEGA=np.exp(2j*np.pi/MAYER_ORDER)
OMEGA_POW=tuple(OMEGA**i for i in range(MAYER_ORDER))
PRODUCTION_MAPS=((1,1),(2,1),(2,2),(3,2),(3,3))
SELF_TEST_MAPS=tuple((s,p) for s in range(1,6) for p in range(1,min(4,s)+1))
AtomKey=tuple[int,tuple[int,int,int]]

class SparseComplexRankReducer:
    def __init__(self,tolerance):
        self.tolerance=float(tolerance)
        self.pivots={}
        self.rank=0
    def add(self,column):
        col={int(r):complex(v) for r,v in column.items() if abs(v)>self.tolerance}
        while col:
            pivot=max(col)
            coefficient=col[pivot]
            basis=self.pivots.get(pivot)
            if basis is None:
                inv=1.0/coefficient
                normalized={}
                for row,value in col.items():
                    value*=inv
                    if abs(value)>self.tolerance:
                        normalized[row]=value
                normalized[pivot]=1.0+0.0j
                self.pivots[pivot]=normalized
                self.rank+=1
                return
            for row,value in basis.items():
                updated=col.get(row,0.0+0.0j)-coefficient*value
                if abs(updated)<=self.tolerance:
                    col.pop(row,None)
                else:
                    col[row]=updated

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

def site_symbol(site):
    try:
        return site.specie.symbol
    except Exception as e:
        raise ValueError(f"Unsupported site: {site}") from e

def make_radii(scale_max,scale_step):
    ratio=scale_max/scale_step
    bins=int(round(ratio))
    if scale_max<=0 or scale_step<=0 or abs(ratio-bins)>1e-8:
        raise ValueError("Invalid filtration grid")
    return np.round(np.arange(bins,dtype=float)*scale_step,10)

def feature_columns(radii):
    return [
        f"{ch}_ALPHA_PMHN5{'_MEAN' if agg=='MEAN' else ''}:q{q}_H{h}_r{r:.1f}"
        for agg in AGGREGATIONS for ch in CHANNELS
        for q in Q_VALUES for h in H_DIMS for r in radii
    ]

def atom_coords(structure,key):
    i,image=key
    return np.asarray(structure[i].coords,float)+np.asarray(image,float)@np.asarray(structure.lattice.matrix,float)

def metal_anchors(symbols,core_elements):
    anchors=[(i,(0,0,0)) for i,s in enumerate(symbols) if s in core_elements]
    if not anchors:
        raise ValueError("No selected metal atoms found")
    return anchors

def accepts(channel,symbol):
    if channel=="LOCAL_C":
        return symbol=="C"
    if channel=="LOCAL_DONOR":
        return symbol in DONORS
    if channel=="LOCAL_ALL_HEAVY":
        return symbol!="H"
    raise KeyError(channel)

def local_environment(structure,anchor,symbols,channel,radius):
    center=atom_coords(structure,anchor)
    selected={anchor}
    neighbors=structure.get_sites_in_sphere(center,float(radius),include_index=True,include_image=True)
    for n in neighbors:
        if hasattr(n,"index"):
            index=int(n.index)
            image=tuple(int(round(float(x))) for x in n.image)
        else:
            _,_,index,image=n
            index=int(index)
            image=tuple(int(round(float(x))) for x in image)
        if accepts(channel,symbols[index]):
            selected.add((index,image))
    return selected

def centered_points(structure,keys,anchor,symbols,tolerance):
    center=atom_coords(structure,anchor)
    entries={}
    for key in keys:
        coord=atom_coords(structure,key)-center
        rounded=tuple(int(x) for x in np.rint(coord/tolerance).astype(np.int64))
        symbol=symbols[key[0]]
        role=f"ANCHOR:{symbol}" if key==anchor else f"PARTNER:{symbol}"
        previous=entries.get(rounded)
        if previous is None or role<previous[0]:
            entries[rounded]=(role,coord)
    ordered=sorted(entries.items(),key=lambda x:(x[1][0],x[0]))
    roles=tuple(x[1][0] for x in ordered)
    points=np.asarray([x[1][1] for x in ordered],float).reshape((-1,3))
    if sum(x.startswith("ANCHOR:") for x in roles)!=1:
        raise RuntimeError("Environment must contain one anchor")
    return roles,points

def distance_bins(points,tolerance):
    points=np.asarray(points,float).reshape((-1,3))
    n=len(points)
    m=np.empty((n,n),dtype=np.int64)
    for i in range(n):
        m[i,i]=-1
        for j in range(i+1,n):
            value=int(np.rint(np.linalg.norm(points[i]-points[j])/tolerance))
            m[i,j]=m[j,i]=value
    return m

def refine(partition,distances):
    current=partition
    while True:
        refined=[]
        changed=False
        for cell in current:
            groups={}
            for vertex in cell:
                signature=tuple(tuple(sorted(int(distances[vertex,o]) for o in target if o!=vertex)) for target in current)
                groups.setdefault(signature,[]).append(vertex)
            for signature in sorted(groups):
                refined.append(tuple(sorted(groups[signature])))
            if len(groups)>1:
                changed=True
        nxt=tuple(refined)
        if not changed:
            return nxt
        current=nxt

def partition_graph(partition,roles,distances,marked):
    g=nx.Graph()
    cell_of={}
    for ci,cell in enumerate(partition):
        for v in cell:
            cell_of[v]=ci
    for v in range(len(roles)):
        g.add_node(v,role=roles[v],cell=cell_of[v],mark=int(v==marked))
    for i in range(len(roles)):
        for j in range(i+1,len(roles)):
            g.add_edge(i,j,distance_bin=int(distances[i,j]))
    return g

def orbit_representatives(cell,partition,roles,distances):
    reps=[]
    graphs=[]
    node_match=nx.algorithms.isomorphism.categorical_node_match(["role","cell","mark"],["",-1,0])
    edge_match=nx.algorithms.isomorphism.categorical_edge_match("distance_bin",-2)
    for candidate in cell:
        graph=partition_graph(partition,roles,distances,candidate)
        if not any(nx.is_isomorphic(graph,g,node_match=node_match,edge_match=edge_match) for g in graphs):
            reps.append(candidate)
            graphs.append(graph)
    return reps

def canonical_code(order,roles,distances):
    ordered_roles=tuple(roles[i] for i in order)
    edges=tuple(int(distances[order[i],order[j]]) for i in range(len(order)) for j in range(i+1,len(order)))
    return ordered_roles,edges

def canonicalize(roles,points,tolerance,max_states):
    distances=distance_bins(points,tolerance)
    groups={}
    for vertex,role in enumerate(roles):
        groups.setdefault(role,[]).append(vertex)
    initial=tuple(tuple(groups[r]) for r in sorted(groups))
    best_code=None
    best_order=None
    states=0
    def search(partition):
        nonlocal best_code,best_order,states
        states+=1
        if states>max_states:
            raise RuntimeError(f"Canonical search exceeded {max_states} states")
        partition=refine(partition,distances)
        if all(len(cell)==1 for cell in partition):
            order=tuple(cell[0] for cell in partition)
            code=canonical_code(order,roles,distances)
            if best_code is None or code<best_code:
                best_code,best_order=code,order
            return
        _,ci,cell=min((len(cell),i,cell) for i,cell in enumerate(partition) if len(cell)>1)
        for vertex in orbit_representatives(cell,partition,roles,distances):
            remainder=tuple(x for x in cell if x!=vertex)
            search(partition[:ci]+((vertex,),remainder)+partition[ci+1:])
    search(initial)
    if best_order is None:
        raise RuntimeError("Canonicalization failed")
    order=np.asarray(best_order,dtype=np.int64)
    return tuple(roles[i] for i in best_order),points[order].copy(),distances[np.ix_(order,order)].copy()

def geometry_key(roles,distances):
    digest=hashlib.sha256()
    digest.update(json.dumps(list(roles),separators=(",",":")).encode())
    array=np.asarray(distances,dtype="<i8",order="C")
    digest.update(np.asarray(array.shape,dtype="<i4").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()

def active_bin(value,radii):
    radius=math.sqrt(max(float(value),0.0))
    index=int(np.searchsorted(radii,max(0.0,radius-1e-10),side="left"))
    return index if index<len(radii) else None

@lru_cache(maxsize=None)
def boundary_template(simplex_size,power):
    chain={tuple(range(simplex_size)):1.0+0.0j}
    for _ in range(power):
        nxt={}
        for cell,coefficient in chain.items():
            for deletion in range(len(cell)):
                face=cell[:deletion]+cell[deletion+1:]
                value=nxt.get(face,0.0+0.0j)+coefficient*OMEGA_POW[deletion%MAYER_ORDER]
                if abs(value)<=1e-12:
                    nxt.pop(face,None)
                else:
                    nxt[face]=value
        chain=nxt
    return tuple(sorted(chain.items()))

def boundary_column(simplex,power,row_index,tolerance):
    out={}
    for positions,coefficient in boundary_template(len(simplex),power):
        face=tuple(simplex[i] for i in positions)
        row=row_index[face]
        if abs(coefficient)>tolerance:
            out[row]=complex(coefficient)
    return out

def dense_boundary(lower,upper):
    rows={cell:i for i,cell in enumerate(lower)}
    matrix=np.zeros((len(lower),len(upper)),dtype=np.complex128)
    for column,simplex in enumerate(upper):
        for deletion in range(len(simplex)):
            face=simplex[:deletion]+simplex[deletion+1:]
            matrix[rows[face],column]+=OMEGA_POW[deletion%MAYER_ORDER]
    return matrix

def dense_power(boundaries,source,power):
    result=boundaries[source]
    for dimension in range(source-1,source-power,-1):
        result=boundaries[dimension]@result
    return result

def sparse_rank(columns,tolerance):
    reducer=SparseComplexRankReducer(tolerance)
    for column in columns:
        reducer.add(column)
    return reducer.rank

def self_test(tolerance):
    cells={d:list(itertools.combinations(range(6),d+1)) for d in range(6)}
    boundaries={d:dense_boundary(cells[d-1],cells[d]) for d in range(1,6)}
    residual=float(np.max(np.abs(boundaries[1]@boundaries[2]@boundaries[3]@boundaries[4]@boundaries[5])))
    for source,power in SELF_TEST_MAPS:
        target=source-power
        rows={cell:i for i,cell in enumerate(cells[target])}
        columns=[boundary_column(simplex,power,rows,tolerance) for simplex in cells[source]]
        if sparse_rank(columns,tolerance)!=int(np.linalg.matrix_rank(dense_power(boundaries,source,power),tol=tolerance)):
            raise RuntimeError("Mayer rank self-test failed")
    if residual>1e-7:
        raise RuntimeError("Mayer d^5 self-test failed")

def betti_values(n0,n1,ranks):
    return (
        n0,
        n1-ranks[(1,1)],
        n0-ranks[(3,3)],
        n1,
        n0-ranks[(2,2)],
        n1-ranks[(3,2)],
        n0-ranks[(1,1)],
        n1-ranks[(2,1)]
    )

def mayer_curves(points,radii,scale_max,tolerance):
    n0=len(points)
    curves=np.zeros((4,2,len(radii)),dtype=float)
    if n0==1:
        curves[:,0,:]=1.0
        return curves
    tree=gudhi.AlphaComplex(points=np.asarray(points,float)).create_simplex_tree(max_alpha_square=float(scale_max**2))
    records={1:[],2:[],3:[]}
    for simplex,value in tree.get_filtration():
        dimension=len(simplex)-1
        if dimension in records:
            index=active_bin(value,radii)
            if index is not None:
                records[dimension].append((index,tuple(sorted(int(v) for v in simplex))))
    cells={0:[(i,) for i in range(n0)]}
    for d in (1,2,3):
        cells[d]=[simplex for _,simplex in records[d]]
    rows={d:{simplex:i for i,simplex in enumerate(cells[d])} for d in range(4)}
    events={d:[[] for _ in radii] for d in (1,2,3)}
    for d in (1,2,3):
        for index,simplex in records[d]:
            events[d][index].append(simplex)
    tolerances=(float(tolerance),float(tolerance)*10.0)
    reducers={(ti,s,p):SparseComplexRankReducer(t) for ti,t in enumerate(tolerances) for s,p in PRODUCTION_MAPS}
    counts={0:n0,1:0,2:0,3:0}
    column_tolerance=max(min(tolerances)*1e-3,1e-13)
    for ri in range(len(radii)):
        for source in (1,2,3):
            for simplex in events[source][ri]:
                counts[source]+=1
                for map_source,power in PRODUCTION_MAPS:
                    if map_source==source:
                        column=boundary_column(simplex,power,rows[source-power],column_tolerance)
                        for ti in range(len(tolerances)):
                            reducers[(ti,source,power)].add(column)
        values=[]
        for ti in range(len(tolerances)):
            ranks={(s,p):reducers[(ti,s,p)].rank for s,p in PRODUCTION_MAPS}
            values.append(betti_values(n0,counts[1],ranks))
        if values[0]!=values[1] or min(values[0])<0:
            raise RuntimeError(f"Unstable Mayer ranks at radius {radii[ri]:.1f}")
        v=values[0]
        curves[0,0,ri],curves[0,1,ri]=v[0],v[1]
        curves[1,0,ri],curves[1,1,ri]=v[2],v[3]
        curves[2,0,ri],curves[2,1,ri]=v[4],v[5]
        curves[3,0,ri],curves[3,1,ri]=v[6],v[7]
    return curves

def mof_features(structure,radii,local_radius,scale_max,rank_tolerance,coordinate_tolerance,distance_tolerance,max_states,core_elements):
    symbols=[site_symbol(site) for site in structure]
    grouped={channel:{} for channel in CHANNELS}
    for anchor in metal_anchors(symbols,core_elements):
        for channel in CHANNELS:
            keys=local_environment(structure,anchor,symbols,channel,local_radius)
            roles,points=centered_points(structure,keys,anchor,symbols,coordinate_tolerance)
            roles,points,distances=canonicalize(roles,points,distance_tolerance,max_states)
            key=geometry_key(roles,distances)
            if key not in grouped[channel]:
                grouped[channel][key]=(roles,points,distances)
            else:
                old=grouped[channel][key]
                if old[0]!=roles or not np.array_equal(old[2],distances):
                    raise RuntimeError(f"Canonical-key collision in {channel}")
    max_blocks=[]
    mean_blocks=[]
    for channel in CHANNELS:
        curves=[mayer_curves(item[1],radii,scale_max,rank_tolerance) for item in grouped[channel].values()]
        if not curves:
            raise RuntimeError(f"No environments generated for {channel}")
        stacked=np.stack(curves,axis=0)
        max_blocks.append(np.max(stacked,axis=0))
        mean_blocks.append(np.mean(stacked,axis=0))
    return np.stack((np.stack(max_blocks),np.stack(mean_blocks))).reshape(-1).astype(np.float32)

def one(task):
    mof,cif,radii,local_radius,scale_max,rank_tolerance,coordinate_tolerance,distance_tolerance,max_states,core_elements=task
    structure=Structure.from_file(str(cif))
    if len(structure)==0:
        raise ValueError(f"No sites read from {cif}")
    values=mof_features(structure,radii,local_radius,scale_max,rank_tolerance,coordinate_tolerance,distance_tolerance,max_states,set(core_elements))
    if len(values)!=1920:
        raise RuntimeError(f"{mof}: expected 1920 features, got {len(values)}")
    return mof,values

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cif-dir",type=Path,required=True)
    p.add_argument("--ids-file",type=Path)
    p.add_argument("--output",type=Path,default=Path("results/pmhn5_features.csv.gz"))
    p.add_argument("--n-jobs",type=int,default=1)
    p.add_argument("--local-radius",type=float,default=10.0)
    p.add_argument("--scale-max",type=float,default=8.0)
    p.add_argument("--scale-step",type=float,default=0.2)
    p.add_argument("--rank-tolerance",type=float,default=1e-9)
    p.add_argument("--coordinate-tolerance",type=float,default=1e-8)
    p.add_argument("--distance-tolerance",type=float,default=1e-6)
    p.add_argument("--canonical-max-states",type=int,default=1000000)
    p.add_argument("--version",action="store_true")
    a=p.parse_args()

    if a.version:
        print(VERSION)
        return

    radii=make_radii(a.scale_max,a.scale_step)
    cols=feature_columns(radii)
    if len(cols)!=1920:
        raise RuntimeError(f"Expected 1920 features, got {len(cols)}")

    self_test(a.rank_tolerance)
    items=selected_cifs(a.cif_dir,a.ids_file)
    tasks=[(mof,cif,radii,a.local_radius,a.scale_max,a.rank_tolerance,a.coordinate_tolerance,a.distance_tolerance,a.canonical_max_states,METALS) for mof,cif in items]
    results={}
    errors=[]

    if a.n_jobs==1:
        for task in tqdm(tasks,desc="PMHN5",unit="MOF"):
            try:
                k,v=one(task)
                results[k]=v
            except Exception as e:
                errors.append((task[0],f"{type(e).__name__}: {e}"))
    else:
        with ProcessPoolExecutor(max_workers=a.n_jobs) as ex:
            futures={ex.submit(one,task):task[0] for task in tasks}
            for f in tqdm(as_completed(futures),total=len(futures),desc="PMHN5",unit="MOF"):
                try:
                    k,v=f.result()
                    results[k]=v
                except Exception as e:
                    errors.append((futures[f],f"{type(e).__name__}: {e}"))

    a.output.parent.mkdir(parents=True,exist_ok=True)

    if errors:
        ep=a.output.with_name(a.output.name+".errors.csv")
        pd.DataFrame(errors,columns=["MOFRefcodes","error"]).to_csv(ep,index=False)
        raise RuntimeError(f"{len(errors)} structures failed; see {ep}")

    ids=[x for x,_ in items]
    df=pd.DataFrame(np.vstack([results[x] for x in ids]),columns=cols)
    df.insert(0,"MOFRefcodes",ids)
    df.to_csv(a.output,index=False)

    print(f"VERSION={VERSION}")
    print(f"ROWS={len(df)}")
    print(f"FEATURES={len(cols)}")
    print(f"CHANNELS={CHANNELS}")
    print("Q=1,2,3,4")
    print("H=0,1")
    print("RADII=0.0..7.8 STEP=0.2")
    print("AGGREGATION=MAX,MEAN")
    print(f"OUTPUT={a.output}")
    print("STATUS=PASS")

if __name__=="__main__":
    main()