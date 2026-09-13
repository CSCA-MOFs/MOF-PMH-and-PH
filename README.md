# Persistent Homology and Persistent Mayer Homology for Metal–Organic Frameworks

Code and data accompanying the manuscript:

**Capturing Coordination Core Topology in Metal–Organic Frameworks Using Persistent Mayer Homology**

**Caleb Simiyu Khaemba, Chun-Long Chen, and Guo-Wei Wei**

This repository contains the feature-generation and machine-learning workflow used to combine element-resolved persistent homology (ERPH) with metal-centered persistent Mayer homology (PMH) for predicting adsorption and self-diffusion properties of metal–organic frameworks (MOFs).

---

## Workflow

<p align="center">
  <img src="Figure/flowchat.jpeg" width="900">
</p>

The workflow begins with crystallographic MOF structures and constructs two complementary mathematical representations:

- **ERPH** describes the chemically resolved topology of the periodically expanded MOF structure.
- **PMHN3** describes third-order persistent Mayer homology of local metal-centered coordination environments.
- **PMHN5** describes fifth-order persistent Mayer homology of the same coordination environments.
- The representations are evaluated separately and in combination using gradient-boosted decision trees.

---

## Repository structure

```text
MOF-PMH-and-PH/
├── README.md
├── Figure/
│   └── flowchat.jpeg
├── data/
│   └── O2N2selectivity8tasks/
│       ├── O2N2_HenrysconstantN2.csv
│       ├── O2N2_HenrysconstantO2.csv
│       ├── O2N2_N2uptakemolkg.csv
│       ├── O2N2_O2uptakemolkg.csv
│       ├── O2N2_SelfdiffusionofN2cm2s.csv
│       ├── O2N2_SelfdiffusionofN2cm2sinfDilute.csv
│       ├── O2N2_SelfdiffusionofO2cm2s.csv
│       └── O2N2_SelfdiffusionofO2cm2sinfDilute.csv
└── scripts/
    ├── erph_features.py
    ├── pmhn3_features.py
    ├── pmhn5_features.py
    └── train_models.py
```

---

## Datasets

The crystal structures are derived from the **all-solvent-removed (ASR) CoRE MOF 2019 database**.

The nitrogen and oxygen adsorption and self-diffusion targets are from the O₂/N₂ MOF datasets reported by Orhan *et al.*

The eight prediction tasks contain:

| Property | Number of MOFs |
|---|---:|
| Henry constant, N₂ | 4,744 |
| Henry constant, O₂ | 5,036 |
| N₂ uptake | 5,132 |
| O₂ uptake | 5,241 |
| N₂ self-diffusion, 1 bar | 5,056 |
| N₂ self-diffusion, infinite dilution | 5,192 |
| O₂ self-diffusion, 1 bar | 5,223 |
| O₂ self-diffusion, infinite dilution | 5,097 |

Across the eight tasks, the union contains approximately 5,595 distinct MOF structures used by the feature-generation workflow.

### CoRE MOF 2019

Crystal structures:

https://doi.org/10.5281/zenodo.3370144

Reference:

Y. G. Chung *et al.*,  
**Advances, Updates, and Analytics for the Computation-Ready, Experimental Metal–Organic Framework Database: CoRE MOF 2019**,  
*Journal of Chemical & Engineering Data*, 2019, **64**, 5985–5998.

https://doi.org/10.1021/acs.jced.9b00835

### O₂/N₂ property datasets

Original data repository:

https://github.com/ibarisorhan/MOF-O2N2

Reference:

I. B. Orhan, H. Daglar, S. Keskin, T. C. Le, and R. Babarao,  
**Prediction of O₂/N₂ Selectivity in Metal–Organic Frameworks via High-Throughput Computational Screening and Machine Learning**,  
*ACS Applied Materials & Interfaces*, 2022, **14**, 736–749.

https://doi.org/10.1021/acsami.1c18521

The original third-party structural database is not duplicated in this repository. Users should download the CoRE MOF 2019 ASR structures from the source above and provide the CIF directory to the feature-generation scripts.

---

## Feature representations

| Representation | Number of features |
|---|---:|
| ERPH | 6,750 |
| PMHN3 | 960 |
| PMHN5 | 1,920 |
| ERPH + PMHN3 | 7,710 |
| ERPH + PMHN5 | 8,670 |
| ERPH + PMHN3 + PMHN5 | 9,630 |

---

## ERPH

The ERPH representation describes the periodically expanded MOF using nine chemically defined point clouds.

Persistent homology is evaluated in dimensions:

```text
H0, H1, H2
```

The filtration contains 250 sampled values.

The total ERPH dimension is:

```text
9 chemical channels × 3 homology dimensions × 250 filtration values
= 6750 features
```

Generate ERPH features with:

```bash
python scripts/erph_features.py --cif-dir PATH_TO_CIFS --ids-file PATH_TO_IDS --output results/erph_features.csv.gz --n-jobs 8
```

---

## PMHN3

PMHN3 constructs periodic local environments around each metal center using three coordination channels:

- carbon atoms,
- potential donor atoms,
- all non-hydrogen atoms.

The metal anchor is retained in every channel.

Persistent Mayer homology is evaluated using:

```text
Mayer order: N = 3
q values: 1, 2
homology dimensions: H0, H1
filtration values: 40
aggregation: pointwise maximum and arithmetic mean
```

The feature dimension is:

```text
2 aggregations × 3 channels × 2 q values × 2 homology dimensions × 40 filtration values
= 960 features
```

Generate PMHN3 features with:

```bash
python scripts/pmhn3_features.py --cif-dir PATH_TO_CIFS --ids-file PATH_TO_IDS --output results/pmhn3_features.csv.gz --n-jobs 8
```

---

## PMHN5

PMHN5 uses the same periodic metal-centered coordination environments but evaluates fifth-order persistent Mayer homology.

```text
Mayer order: N = 5
q values: 1, 2, 3, 4
homology dimensions: H0, H1
filtration values: 40
aggregation: pointwise maximum and arithmetic mean
```

The feature dimension is:

```text
2 aggregations × 3 channels × 4 q values × 2 homology dimensions × 40 filtration values
= 1920 features
```

Generate PMHN5 features with:

```bash
python scripts/pmhn5_features.py --cif-dir PATH_TO_CIFS --ids-file PATH_TO_IDS --output results/pmhn5_features.csv.gz --n-jobs 8
```

---

## Machine-learning evaluation

The final learner is a gradient-boosted decision tree regressor.

Five representations are evaluated:

```text
ERPH
ERPH + PMHN3
ERPH + PMHN5
ERPH + PMHN3 + PMHN5
Consensus
```

The consensus prediction is the equal-weight average of the predictions from:

```text
ERPH + PMHN3
ERPH + PMHN5
```

### Evaluation protocol

Each property is evaluated using:

```text
10 data-split seeds × 10 model seeds = 100 evaluations
```

Data partition:

```text
80% training
10% validation
10% test
```

Split seeds:

```text
23, 24, 25, 26, 27, 28, 29, 30, 31, 32
```

Model seeds:

```text
13, 14, 15, 16, 17, 18, 19, 20, 21, 22
```

Feature and target standardization parameters are fitted using the training data only.

No feature selection or constant-column removal is performed.

### GBDT parameters

```text
loss = squared_error
learning_rate = 0.005
n_estimators = 10000
subsample = 0.5
criterion = friedman_mse
min_samples_split = 2
min_samples_leaf = 1
max_depth = 7
max_features = sqrt
```

---

## Training

The property tables are stored in:

```text
data/O2N2selectivity8tasks/
```

The training script uses the ERPH, PMHN3, and PMHN5 feature matrices generated by the scripts above.

Run all eight properties with:

```bash
python scripts/train_models.py
```

Run one property with:

```bash
python scripts/train_models.py --property HenrysconstantN2
```

Model results are written to the results directory.

---

## Requirements

Python 3.10 or newer is recommended.

Required packages:

```text
numpy
pandas
scikit-learn
pymatgen
gudhi
networkx
tqdm
```

Install them with:

```bash
pip install numpy pandas scikit-learn pymatgen gudhi networkx tqdm
```

---

## Data and code availability

The following materials are provided in this repository:

- O₂/N₂ property tables used for model evaluation,
- ERPH feature-generation code,
- PMHN3 feature-generation code,
- PMHN5 feature-generation code,
- GBDT training and evaluation code,
- workflow figure and supporting source material used to reproduce the computational analysis.

The original CoRE MOF 2019 crystal structures are maintained by their original authors and should be downloaded from the public CoRE MOF data source.

The original O₂/N₂ property dataset is also available from the repository of Orhan *et al.*

---

## Reproducing the workflow

The complete workflow is:

```text
CoRE MOF CIF structures
        |
        +----> ERPH ------ 6750 features
        |
        +----> PMHN3 ----- 960 features
        |
        +----> PMHN5 ---- 1920 features
                     |
                     v
              Feature assembly
                     |
                     v
                    GBDT
                     |
                     v
       Adsorption and diffusion prediction
```

The three feature matrices can be generated independently and subsequently supplied to the training script.

---

## Citation

If you use this repository, please cite the accompanying manuscript:

C. S. Khaemba, C.-L. Chen, and G.-W. Wei,  
**Capturing Coordination Core Topology in Metal–Organic Frameworks Using Persistent Mayer Homology**,  
2026.

The final journal citation and DOI will be added after publication.

Please also cite the original structural and property datasets.

### CoRE MOF 2019

Y. G. Chung *et al.*,  
**Advances, Updates, and Analytics for the Computation-Ready, Experimental Metal–Organic Framework Database: CoRE MOF 2019**,  
*Journal of Chemical & Engineering Data*, 2019, **64**, 5985–5998.

https://doi.org/10.1021/acs.jced.9b00835

### O₂/N₂ dataset

I. B. Orhan, H. Daglar, S. Keskin, T. C. Le, and R. Babarao,  
**Prediction of O₂/N₂ Selectivity in Metal–Organic Frameworks via High-Throughput Computational Screening and Machine Learning**,  
*ACS Applied Materials & Interfaces*, 2022, **14**, 736–749.

https://doi.org/10.1021/acsami.1c18521

---

## Repository

https://github.com/CSCA-MOFs/MOF-PMH-and-PH

The repository is maintained as the reproducibility archive for the associated manuscript.

---

## License

License information will be added before the public release.