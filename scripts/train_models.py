"""Train and evaluate GBDT models using ERPH, PMHN3, PMHN5, concatenation, and prediction consensus across eight MOF properties."""

from __future__ import annotations
import argparse, gc, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k,"1")

VERSION="MOF_ERPH_PMH_GBDT_10X10_V1"
ID="MOFRefcodes"
SPLIT_SEEDS=tuple(range(23,33))
MODEL_SEEDS=tuple(range(13,23))
ERPH_N=6750
N3_N=960
N5_N=1920

DATASETS=(
    ("HenrysconstantN2","HenrysconstantN2.csv","HenrysconstantN2"),
    ("HenrysconstantO2","HenrysconstantO2.csv","HenrysconstantO2"),
    ("N2uptakemolkg","N2uptakemolkg.csv","N2uptakemolkg"),
    ("O2uptakemolkg","O2uptakemolkg.csv","O2uptakemolkg"),
    ("SelfdiffusionofN2cm2s","SelfdiffusionofN2cm2s.csv","SelfdiffusionofN2cm2s"),
    ("SelfdiffusionofN2cm2sinfDilute","SelfdiffusionofN2cm2sinfDilute.csv","SelfdiffusionofN2cm2sinfDilute"),
    ("SelfdiffusionofO2cm2s","SelfdiffusionofO2cm2s.csv","SelfdiffusionofO2cm2s"),
    ("SelfdiffusionofO2cm2sinfDilute","SelfdiffusionofO2cm2sinfDilute.csv","SelfdiffusionofO2cm2sinfDilute"),
)

GBDT=dict(
    loss="squared_error",
    learning_rate=0.005,
    n_estimators=10000,
    subsample=0.5,
    criterion="friedman_mse",
    min_samples_split=2,
    min_samples_leaf=1,
    max_depth=7,
    max_features="sqrt",
    n_iter_no_change=None,
)

def norm_id(x):
    s=Path(str(x).strip()).stem
    sl=s.lower()
    for suf in ("_clean","-clean"):
        if sl.endswith(suf):
            s=s[:-len(suf)]
            break
    return s.upper()

def read_features(path,n):
    df=pd.read_csv(path)
    id_col=ID if ID in df.columns else df.columns[0]
    cols=[c for c in df.columns if c!=id_col]
    if len(cols)!=n:
        raise ValueError(f"{path}: expected {n} features, found {len(cols)}")
    ids=df[id_col].map(norm_id).tolist()
    if len(ids)!=len(set(ids)):
        raise ValueError(f"{path}: duplicate MOF identifiers")
    x=df[cols].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: nonfinite feature values")
    return {m:i for i,m in enumerate(ids)},x

def read_labels(path,target_name):
    try:
        df=pd.read_csv(path)
        if ID in df.columns and target_name in df.columns:
            ids=df[ID].map(norm_id).tolist()
            y=pd.to_numeric(df[target_name],errors="coerce").to_numpy(float)
        else:
            raise ValueError
    except Exception:
        df=pd.read_csv(path,header=None)
        ids=df.iloc[:,0].map(norm_id).tolist()
        y=pd.to_numeric(df.iloc[:,1],errors="coerce").to_numpy(float)
    if len(ids)!=len(set(ids)):
        raise ValueError(f"{path}: duplicate MOF identifiers")
    if not np.isfinite(y).all():
        raise ValueError(f"{path}: nonfinite target values")
    return ids,y

def align(ids,sources):
    blocks=[]
    for name,index,matrix in sources:
        missing=[m for m in ids if m not in index]
        if missing:
            raise ValueError(f"{name}: {len(missing)} feature rows missing")
        rows=np.fromiter((index[m] for m in ids),dtype=np.int64,count=len(ids))
        blocks.append(matrix[rows])
    return np.concatenate(blocks,axis=1)

def split_indices(n,seed):
    order=np.random.RandomState(seed).permutation(n)
    n_train=int(0.8*n)
    n_val=int(0.1*n)
    return order[:n_train],order[n_train:n_train+n_val],order[n_train+n_val:]

def metrics(y,p):
    return (
        float(r2_score(y,p)),
        float(mean_absolute_error(y,p)),
        float(np.sqrt(mean_squared_error(y,p))),
    )

def fit_predict(x_train,x_val,x_test,y_train,seed):
    ys=StandardScaler()
    y_scaled=ys.fit_transform(y_train.reshape(-1,1)).ravel()
    model=GradientBoostingRegressor(random_state=seed,**GBDT)
    model.fit(x_train,y_scaled)
    val=ys.inverse_transform(model.predict(x_val).reshape(-1,1)).ravel()
    test=ys.inverse_transform(model.predict(x_test).reshape(-1,1)).ravel()
    return val,test

def evaluate(dataset,x,y):
    rows=[]
    run=0
    erph=slice(0,ERPH_N)
    n3=slice(ERPH_N,ERPH_N+N3_N)
    n5=slice(ERPH_N+N3_N,ERPH_N+N3_N+N5_N)

    for split_seed in SPLIT_SEEDS:
        train_idx,val_idx,test_idx=split_indices(len(y),split_seed)

        x_train=x[train_idx].copy()
        x_val=x[val_idx].copy()
        x_test=x[test_idx].copy()

        scaler=StandardScaler(copy=False)
        x_train=scaler.fit_transform(x_train)
        x_val=scaler.transform(x_val)
        x_test=scaler.transform(x_test)

        y_train=y[train_idx]
        y_val=y[val_idx]
        y_test=y[test_idx]

        selectors={
            "ERPH":lambda z:z[:,erph],
            "ERPH+PMHN3":lambda z:np.concatenate((z[:,erph],z[:,n3]),axis=1),
            "ERPH+PMHN5":lambda z:np.concatenate((z[:,erph],z[:,n5]),axis=1),
            "Concatenation":lambda z:z,
        }

        for model_seed in MODEL_SEEDS:
            run+=1
            predictions={}

            for name,select in selectors.items():
                val_pred,test_pred=fit_predict(
                    select(x_train),
                    select(x_val),
                    select(x_test),
                    y_train,
                    model_seed,
                )

                predictions[name]=(val_pred,test_pred)
                r2,mae,rmse=metrics(y_test,test_pred)
                hold_y=np.concatenate((y_val,y_test))
                hold_p=np.concatenate((val_pred,test_pred))
                hr2,hmae,hrmse=metrics(hold_y,hold_p)

                rows.append({
                    "Dataset":dataset,
                    "Run":run,
                    "Split_seed":split_seed,
                    "Model_seed":model_seed,
                    "Representation":name,
                    "Rows":len(y),
                    "Train_rows":len(train_idx),
                    "Validation_rows":len(val_idx),
                    "Test_rows":len(test_idx),
                    "Features":{
                        "ERPH":ERPH_N,
                        "ERPH+PMHN3":ERPH_N+N3_N,
                        "ERPH+PMHN5":ERPH_N+N5_N,
                        "Concatenation":ERPH_N+N3_N+N5_N,
                    }[name],
                    "Test_R2":r2,
                    "Test_MAE":mae,
                    "Test_RMSE":rmse,
                    "Holdout20_R2":hr2,
                    "Holdout20_MAE":hmae,
                    "Holdout20_RMSE":hrmse,
                })

            val_pred=0.5*(predictions["ERPH+PMHN3"][0]+predictions["ERPH+PMHN5"][0])
            test_pred=0.5*(predictions["ERPH+PMHN3"][1]+predictions["ERPH+PMHN5"][1])
            r2,mae,rmse=metrics(y_test,test_pred)
            hold_y=np.concatenate((y_val,y_test))
            hold_p=np.concatenate((val_pred,test_pred))
            hr2,hmae,hrmse=metrics(hold_y,hold_p)

            rows.append({
                "Dataset":dataset,
                "Run":run,
                "Split_seed":split_seed,
                "Model_seed":model_seed,
                "Representation":"Consensus",
                "Rows":len(y),
                "Train_rows":len(train_idx),
                "Validation_rows":len(val_idx),
                "Test_rows":len(test_idx),
                "Features":ERPH_N+N3_N+N5_N,
                "Test_R2":r2,
                "Test_MAE":mae,
                "Test_RMSE":rmse,
                "Holdout20_R2":hr2,
                "Holdout20_MAE":hmae,
                "Holdout20_RMSE":hrmse,
            })

        del x_train,x_val,x_test,scaler
        gc.collect()

    return pd.DataFrame(rows)

def summarize(df):
    return df.groupby("Representation",sort=False).agg(
        Runs=("Test_R2","size"),
        Test_R2_mean=("Test_R2","mean"),
        Test_R2_std=("Test_R2","std"),
        Test_MAE_mean=("Test_MAE","mean"),
        Test_MAE_std=("Test_MAE","std"),
        Test_RMSE_mean=("Test_RMSE","mean"),
        Test_RMSE_std=("Test_RMSE","std"),
        Holdout20_R2_mean=("Holdout20_R2","mean"),
        Holdout20_R2_std=("Holdout20_R2","std"),
    ).reset_index()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--erph",type=Path,default=Path("results/erph_features.csv.gz"))
    p.add_argument("--pmhn3",type=Path,default=Path("results/pmhn3_features.csv.gz"))
    p.add_argument("--pmhn5",type=Path,default=Path("results/pmhn5_features.csv.gz"))
    p.add_argument("--labels-dir",type=Path,default=Path("data/properties"))
    p.add_argument("--output-dir",type=Path,default=Path("results/modeling"))
    p.add_argument("--property")
    p.add_argument("--version",action="store_true")
    a=p.parse_args()

    if a.version:
        print(VERSION)
        return

    erph_i,erph_x=read_features(a.erph,ERPH_N)
    n3_i,n3_x=read_features(a.pmhn3,N3_N)
    n5_i,n5_x=read_features(a.pmhn5,N5_N)

    selected=[d for d in DATASETS if a.property is None or d[0].lower()==a.property.lower()]
    if not selected:
        raise ValueError(f"Unknown property: {a.property}")

    a.output_dir.mkdir(parents=True,exist_ok=True)
    all_summaries=[]

    for dataset,filename,target in selected:
        label_path=a.labels_dir/filename
        ids,y=read_labels(label_path,target)
        x=align(ids,[("ERPH",erph_i,erph_x),("PMHN3",n3_i,n3_x),("PMHN5",n5_i,n5_x)])

        print(f"START | {dataset} | rows={len(y)} | features={x.shape[1]}")

        results=evaluate(dataset,x,y)
        summary=summarize(results)

        dataset_dir=a.output_dir/dataset
        dataset_dir.mkdir(parents=True,exist_ok=True)
        results.to_csv(dataset_dir/"results.csv",index=False)
        summary.to_csv(dataset_dir/"summary.csv",index=False)

        summary.insert(0,"Dataset",dataset)
        all_summaries.append(summary)

        best=summary.loc[summary["Test_R2_mean"].idxmax()]
        print(f"PASS | {dataset} | best={best['Representation']} | R2={best['Test_R2_mean']:.4f}")

        del ids,y,x,results,summary
        gc.collect()

    final=pd.concat(all_summaries,ignore_index=True)
    final.to_csv(a.output_dir/"summary_all_properties.csv",index=False)

    print(f"OUTPUT={a.output_dir/'summary_all_properties.csv'}")
    print("STATUS=PASS")

if __name__=="__main__":
    main()