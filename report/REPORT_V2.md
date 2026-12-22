# CMS Open Payments 2024: Version 2 Analysis Report

**From a 9/10 Baseline to a Cleaner, Multi-View Network and Embedding Study**

*Dataset:* CMS Open Payments — General Payments, Program Year 2024 (official CMS portal)  
*Lineage:* Version 1 (graded 9/10, steps 1–5) → Version 2 (refined pipeline, feature selection, `node2vec`, characterization)

> **Mandatory CMS Disclaimer:** CMS explicitly states that reported financial relationships do not necessarily indicate improper conduct. Every concentration metric, outlier score, repeated link, and flag in this report describes **statistical patterns, concentration, and potential red flags**—never proven irregularities or wrongdoing.

---

## Quick Refresher: What Version 1 Did (9/10 Baseline)

Since some time has passed since Version 1 was presented, here is a compact recap of the **five original graded steps** on CMS Open Payments 2024 General Payments (`15,498,687` rows, including teaching hospitals as synthetic `"Teaching Hospital"` / `TH_` entries):

- **1. Preprocessing (`preprocess.py`):** Filtered to General Payments 2024, checked missing values/duplicates (`0` duplicates), normalized company spellings (`61` variant groups), extracted 1-level NUCC specialties (`122` incl. `"Teaching Hospital"`), added `log(1 + amount)`, and built `company_specialty`, `company_physician`, and `specialty_year` tables.
- **2. Distributions & Concentration (`stats.py`):** Graphed raw and log payment histograms, Q-Q plot, Lorenz curve, and top-specialty bar charts. Found extreme skew and concentration: **Gini `0.9421`**, top `1%` received **`72.6%`** of dollars, top `10%` received **`92.2%`**.
- **3. Network Analysis (`network.py`):** Built the weighted bipartite company–specialty graph (`1,961` nodes, `26,809` edges) and a filtered *Independent Medical Examiner* company–physician example (`60` nodes). Computed degree/weighted degree (*AbbVie* #1 by money, *AstraZeneca* #1 by breadth, *Internal Medicine* top specialty) and ran **Louvain** (`6` communities, modularity **`0.169`**).
- **4. Clustering (`clustering.py`):** Standardized `10` specialty features (`4` size/breadth metrics + `6` payment-form shares) and ran **K-means (`k = 5`, silhouette `0.352`)**, producing a tiny in-kind group, a big-specialty group, a mid group, *Internal Medicine* alone (`1`), and a rare-form trio (`3`).
- **5. Red-Flag Indicators (`anomaly.py`):** Built five interpretable, within-specialty rules—high-recipient `z > 3` (`9,939` flags), frequent payer→recipient pairs `≥71` (`4,705`), large company–specialty pairs `z > 3` (`65`), top-10% Gini specialties (`8/75`), and `≥50%` dominant company (`19`)—finding extreme outliers (e.g., *Dentist* `1013205` at `$91.1M`, *KLS-Martin* hospital links, *AbbVie* in *Chronic Care*/*Neuroscience*, *CSL Plasma* in *IME*).

**Version 2's goal** is to upgrade from 9/10 to 10/10 by removing institutional distortion (teaching hospitals), testing clustering feature sensitivity, adding the optional **`node2vec`** network-embedding extension, and systematically characterizing all clusters.

---

## 1. Executive Summary & Scope

This report presents **Version 2 (V2)** of our analysis of the **CMS Open Payments 2024 General Payments** dataset, investigating whether company payments to medical specialties and practitioners show **concentration, network structure, and atypical patterns**.

Version 1 (V1) was graded **9/10** on five steps (`preprocess.py`, `stats.py`, `network.py`, `clustering.py`, `anomaly.py`). While building V2, two new scripts—`embedding.py` (the optional `node2vec` extension) and `characterize.py`—were also run on V1's data strictly as **post-grading baselines** to isolate the effect of removing teaching hospitals from methodological changes.

Three headline findings define V2:

1. **Isolating teaching hospitals cleaned the analysis without overturning the main story.** Teaching hospitals represent **0.24%** of raw rows (`37,388` of `15,498,687`) yet **19.84%** of total payment dollars. Removing them lowers concentration (Gini `0.9421 → 0.9287`; top 1% share `72.6% → 66.8%`) and removes hospital-only outliers, while leaving network modularity, community themes, and non-hospital red flags intact.
2. **Rare payment-form shares drove V1's "odd" clusters.** Removing the four sparse equity/stock columns eliminates fragile one- and two-specialty clusters. The real payment-profile structure reflects **scale, recipient type, and payer mix**.
3. **Payment profiles and payer networks capture different views.** `node2vec` embeddings agree moderately with Louvain communities (ARI `0.213`, matching V1's post-grading baseline `0.212`), but weakly with payment-profile clustering (ARI `0.050–0.074` at `k = 5`). `node2vec` isolates tight small families sharing niche payers (dental support, psychiatric nursing), whereas giant broad payers merge large specialties into one core. Their **only shared boundary** is the high-volume front-line group.

### Table 1. V1 → V2 Scoreboard

| Metric | V1 (with hospitals) | V2 (clean data) | Takeaway |
|---|---:|---:|---|
| Analyzed rows | `15,498,687` | `15,461,299` | `-37,388` hospital rows isolated |
| Specialties / Companies | `122` / `1,839` | `121` / `1,806` | Fake label + `33` hospital-only firms gone |
| Network edges | `26,809` | `26,263` | `-546` Teaching Hospital edges |
| Recipient Gini | `0.9421` | `0.9287` | Still extremely concentrated |
| Top 1% / Top 10% share | `72.6%` / `92.2%` | `66.8%` / `90.3%` | Core concentration persists |
| Louvain communities, modularity | `6`, `0.169` | `6`, `0.168` | Structurally invariant |
| Set A silhouette (`k = 5`, min size) | `0.352` (`1`) | `0.420` (`2`) | Internal Medicine no longer alone |
| Set A sizes (`k = 5`) | `32, 51, 1, 3, 35` | `57, 52, 4, 6, 2` | Fragile to removing 1 row |
| Anomaly flags (indicators 1–5) | `9,939; 4,705; 65; 8/75; 19` | `9,934; 4,672; 64; 8/74; 19` | Hospital flags exit cleanly |
| `node2vec` vs. Set A (ARI)* | `0.174` (NMI `0.293`) | `0.061` (NMI `0.177`) | Views drifted further apart |
| `node2vec` vs. Louvain (ARI)* | `0.212` (NMI `0.441`) | `0.213` (NMI `0.449`) | Nearly unchanged |
| `node2vec` stability (spec./all)* | `0.687` / `0.904` | `0.803` / `0.787` | Higher specialty stability |

*\*Post-grading baseline runs of `embedding.py` on V1 data, separate from V1's graded scope (steps 1–5).*

---

## 2. Why and How the Pipeline Evolved (V1 → V2)

V2 retains the full five-step core and adds four focused improvements:

1. **Separating institutions from individuals (`preprocess.py`).** Teaching hospitals lack profile IDs and taxonomy specialties; V1 assigned synthetic `TH_` IDs and a `"Teaching Hospital"` label that propagated into every chart, network, cluster, and anomaly table. V2 splits those `37,388` rows (`1,272` hospitals, `546` companies) into `data/teaching_hospitals_2024.parquet` immediately after missing-value checks, while standardizing company names jointly across both datasets so future hospital analyses remain compatible.
2. **Clustering feature-selection ablation (`clustering.py`).** V1 used 10 features where 6 were payment-form shares from one raw column (`Form_of_Payment_or_Transfer_of_Value`), giving that single column 60% of distance weight while 4 equity/stock columns are nearly always zero. V2 tests **Set A** (original 10 features), **Set B** (4 numeric features), and **Set C** (4 numeric + cash share) at both fixed `k = 5` and each set's silhouette-optimal `k`.
3. **Bipartite network embeddings (`embedding.py`).** Following Grover & Leskovec (KDD 2016), V2 trains `node2vec` on the weighted company–specialty graph, compares embeddings against Sets A/B/C and Louvain, sweeps `k = 3–8`, checks seed stability (`42` vs. `7`), and validates payer overlap and 2D trustworthiness.
4. **Systematic characterization (`characterize.py`).** V2 profiles every clustering using **medians** (avoiding distortion from giant specialties) across size, recipient type, payment nature, concentration, Louvain membership, and top paying companies.

Run order: `preprocess.py → stats.py → network.py → clustering.py → anomaly.py → embedding.py → characterize.py`. We also added text summaries to `stats.py` so every claim matches exact printed numbers.

---

## 3. Data Preparation & Distributions (Steps 1–2)

### 3.1 Clean Dataset Scope

The cached 2024 CMS General Payments file holds `15,498,687` rows (Research and Ownership/Investment excluded) with `0` exact duplicates and no missing amounts or company names. Splitting off teaching hospitals (`37,388` rows, `0.241%` of rows, **19.84%** of dollars) leaves **`15,461,299`** clean records totaling **`$2,745,100,006`**:

- **Physicians:** `9,965,643` rows (`64.46%` of clean rows) receiving **91.2%** of clean dollars.
- **Non-Physician Practitioners:** `5,495,656` rows (`35.54%`) receiving **8.8%** of clean dollars.
- **Missing values:** `Recipient_State` (`468`) and product name (`1,369,209`); zero missing IDs or specialties.

Company names are normalized to their most common spelling (`60` spelling variants flagged vs. `61` in V1—one lived solely in hospitals). NUCC specialties use segment 2 for physicians and the final segment for non-physicians, producing **`121` specialties**. Aggregates shrink cleanly: `company_specialty` (`26,809 → 26,263`), `company_physician` (`4,616,279 → 4,605,649`), and `specialty_year` (`122 → 121`).

### 3.2 Extreme Concentration Persists

Across **`988,992` distinct recipients**, inequality declines slightly after removing hospitals but remains severe: **Gini = `0.9287`** (V1: `0.9421`), with the **top 1% / 5% / 10%** receiving **`66.8%` / `85.6%` / `90.3%`** (V1: `72.6%` / `88.3%` / `92.2%`). The **bottom 50%** receive just **`1.15%`** of total dollars; the bottom 90% hold `9.7%`. This extreme gap—and how closely V2 still hugs the bottom-right corner—is clearly visible in the **Lorenz curve** below, which plots each cumulative share of recipients against the cumulative share of dollars they receive (the diagonal line represents perfect equality).

<p align="center">
  <img src="../visualizations/bars_and_histogram/lorenz_curve.png" alt="Lorenz curve of recipient payment totals" width="480" />
  <br /><em>Figure 1. Lorenz curve of total 2024 payments per recipient (V2, no hospitals; Gini = 0.9287).</em>
</p>

### 3.3 Non-Lognormal, Multimodal Payments

Raw payments are heavily skewed (median **`$20.36`**, mean **`$177.55`**, `88.1%` below `$100`, `97.6%` below `$1,000`, max **`$91,082,706.03`**). Even after `log(1 + amount)`, distributions are **not lognormal**: `skewness = 1.933` and `excess kurtosis = 6.302` (both `0` for normal). Q-Q quantiles confirm a pile-up in the middle (`p75` is `-0.676` below normal) and a heavy upper tail (`p99` `+2.013`, `p99.9` `+2.479`).

The log histogram shows distinct regimes: a dominant peak at **`$19–$32`** (`34.4%` of rows; `$11–$19` adds `31.8%`), a second peak at **`$89–$147`** (`6.2%` of rows; within `$90–$244`, `83.0%` are Food & Beverage and `11.8%` Travel & Lodging, led by exact values `$125`, `$122`, `$100`—consistent with larger meals), and a small bump near **`$1,807–$2,980`** (speaking/consulting fees). Both the raw-vs-log skew and those multiple peaks are shown in **Figure 2** (raw and log-transformed payment histograms, with a fitted normal curve for comparison), while **Figure 3** shows the **Q-Q plot** comparing actual `log(1 + amount)` quantiles directly against a normal distribution so both the middle pile-up and the heavy upper tail stand out clearly.

<p align="center">
  <img src="../visualizations/bars_and_histogram/amount_histograms.png" alt="Raw and log-transformed payment amount histograms" width="560" />
  <br /><em>Figure 2. Side-by-side histograms of raw USD amounts and log-transformed amounts (showing multimodal peaks).</em>
</p>

<p align="center">
  <img src="../visualizations/bars_and_histogram/log_amount_qq_plot.png" alt="Q-Q plot of log payment amounts" width="460" />
  <br /><em>Figure 3. Q-Q plot of log payment amounts vs. a normal curve, highlighting deviations in the middle and extreme upper tail.</em>
</p>

### 3.4 Rows vs. Dollars

- **Nature:** *Food and Beverage* is **`91.7%`** of rows but **`15.1%`** of dollars (median `$19.64`). *Non-CE speaking/services* (`21.9%`), *Consulting Fee* (`20.5%`), and *Royalty/License* (`18.1%`) are only **`2.8%` of rows yet `60.5%` of dollars**.
- **Form:** *In-kind* holds **`86.8%`** of rows / **`20.5%`** of dollars; *Cash* holds **`13.2%`** / **`78.2%`**. The four rare equity forms (*dividend/profit* `255`, *stock/ownership* `207`, *stock option* `104` at median **`$15,300`**, *stock* `27`) total just **`593` rows** (`0.004%`) yet `1.3%` of dollars—explaining their outsized clustering leverage.
- **Top specialties:** The top 5 capture **`61.7%`** of clean dollars. **Orthopaedic Surgery** ranks #1 at **`$628.1M` (`22.9%`)** from `2.3%` of payments (`360,544` payments; median row `$56`, `p99 = $16,800`), ahead of **Internal Medicine** at **`$606.5M` (`22.1%`)** from `24.6%` of payments (`3,883,434` payments; median row `$20.58`).* Front-line groups (*Family, PA, Family Medicine, NP*) carry `7.3%–9.8%` of payments but only `1.8%–2.2%` of dollars each. The contrast between *who gets the most money* and *who gets the most individual payments* is immediately clear in the two bar charts below: **Figure 4** ranks the top 15 specialties by total USD received, and **Figure 5** ranks the top 15 by number of payments.

<p align="center">
  <img src="../visualizations/bars_and_histogram/top_specialties_by_total_amount.png" alt="Top 15 specialties by total payment amount" width="540" />
  <br /><em>Figure 4. Top 15 specialties ranked by total payment dollars (Orthopaedic Surgery and Internal Medicine lead).</em>
</p>

<p align="center">
  <img src="../visualizations/bars_and_histogram/top_specialties_by_payment_count.png" alt="Top 15 specialties by number of payments" width="540" />
  <br /><em>Figure 5. Top 15 specialties ranked by total payment count (front-line specialties dominate volume).</em>
</p>

*\*`stats.py` prints record counts (`rows`) in violin/ECDF tables and summed `n_payments` in bar-chart aggregates.*

---

## 4. Company–Specialty Network & Louvain Communities (Step 3)

### 4.1 Structural Robustness

The bipartite graph contains **`1,927` nodes** (`1,806` companies, `121` specialties) and **`26,263` edges** weighted by `log(1 + total_amount)`. The `546` dropped edges match V1's exact `"Teaching Hospital"` degree (`weighted_degree = 6,092.5`). Everything else barely moved:

- **Modularity:** `6` Louvain communities, modularity **`0.168`** (V1: `0.169`).
- **Degrees:** Company median `7`, max `89` (V1: `7`, `90`), `18.1%` single-specialty payers. Specialty median `79`, max `1,123` (V1: `84`, `1,123`).
- **Hubs unchanged:** Top companies each lost one edge (e.g., *AstraZeneca* `90 → 89`, *Merck* `86 → 85`, *AbbVie* `79 → 78`). **AbbVie** leads by weighted degree (`838.2`), **AstraZeneca** by breadth (`89`), and **Internal Medicine** leads specialties (`degree 1,123`, `weighted_degree 10,504.5`). **Figure 6** shows this top-company hierarchy as a bar chart of weighted degree (total log-weighted payment strength across specialties).

<p align="center">
  <img src="../visualizations/network/network_top_companies.png" alt="Top companies by weighted degree" width="520" />
  <br /><em>Figure 6. Top companies ranked by weighted degree in the V2 company–specialty bipartite network.</em>
</p>

### 4.2 Six Recurring Communities & Low Modularity

Aligning communities by member overlap (since Louvain IDs vary per run):

| Domain Theme (V2 ID) | V1 (comp./spec.) | V2 (comp./spec.) | Key V2 Members |
|---|---:|---:|---|
| Big pharma & primary care (`3`) | `344 / 77` | `281 / 77` | AbbVie, AstraZeneca, Abbott, Lilly, Merck; *Family, NP* |
| Major medical & neuro (`2`) | `545 / 8` | `432 / 10` | Genzyme, Squibb, Eli Lilly; *Internal Med, Pediatrics* |
| Surgical devices & ortho/PA (`4`) | `471 / 13` | `468 / 10` | Zimmer Biomet, Globus; *PA, Ortho, Neurosurgery* |
| Dental ecosystem (`1`) | `131 / 10` | `131 / 9` | Stryker*, Pacira, Philips; *Dentist, Dental Hygienist* |
| Surgery, imaging & pelvic (`0`) | `206 / 8` | `316 / 8` | Pfizer, Vertex, Ethicon; *Surgery, Radiology, OB-GYN* |
| Eye, skin, ENT & general (`5`) | `142 / 6` | `178 / 7` | Amgen, Integra, Novartis; *Ophthalmology, Dermatology* |

*\*Stryker bridges into V2's dental-labeled community `1`, showing how multi-sector payers blur partitions.*

Modularity stays low (`0.168`) because **all 15 broadest companies**—and **14 of the top 15 by weighted degree** (all except *Stryker*)—sit in community `3`, connecting broadly across the specialty side.

### 4.3 Repeated Links & *Independent Medical Examiner*

After hospital links exited the top-15 *payments per recipient* list (*Micro-tech Endoscopy* `69.8`, *KLS-Martin* `27.0`), **CSL Plasma Inc.** holds **10 of the top 15** edges (min `5` recipients), led by *OB-GYN* (`138.1`/rec., `8` rec.) and *Hospitalist* (`84.4`/rec., `5` rec.); *Kedplasma* appears in *Pathology* (`26.3`/rec.). These high-frequency plasma-company patterns merit contextual follow-up rather than conclusions.

The **Independent Medical Examiner (IME)** company–physician graph is identical to V1 (`60` nodes, `50` edges, `12` communities; *AbbVie* hub with `20` physicians). One physician `1792354` linked solely to **CSL Plasma** (`weighted_degree = 12.093`)—drives **96.1%** of IME's dollars. **Figure 7** visualizes this compact 60-node filtered network, making both the central *AbbVie* star and the isolated *CSL Plasma* pair easy to spot.

<p align="center">
  <img src="../visualizations/network/network_independent_medical_examiner.png" alt="Independent Medical Examiner company–physician network" width="520" />
  <br /><em>Figure 7. Filtered company–physician network for Independent Medical Examiner (60 nodes, 50 edges; unchanged from V1).</em>
</p>

---

## 5. Clustering Feature-Selection Experiment (Step 4)

### 5.1 Why Test Payment-Form Features?

For the average specialty, *cash* + *in-kind* already sum to **`99.48%`** (median **`100.0%`**). Only three specialties fall below `95%`: **Medical Genetics** (`84.24%`), **Ophthalmology** (`85.65%`), and **Hospitalist** (`90.39%`)—precisely V1's "odd trio." V1's own numeric check (`k = 9`) even paired **Teaching Hospital** with **Orthopaedic Surgery** (`log_mean_amount = 8.61`).

V2 compares three standardized feature sets (silhouettes are comparable *within* a feature space, never across spaces):
- **Set A (10 features):** original V1 features (control).
- **Set B (4 features):** `n_payments`, `log_total_amount`, `log_mean_amount`, `n_companies`.
- **Set C (5 features):** Set B + `share_Cash or cash equivalent`.

For the original **Set A** baseline, **Figure 8** shows the elbow plot (inertia across `k = 2` to `15`) used alongside silhouette scores to inspect cluster compactness, and **Figure 9** shows the heatmap of standardized feature averages per cluster at `k = 5`—making it immediately obvious how rare stock-option and dividend spikes isolate Clusters `2` and `4`.

<p align="center">
  <img src="../visualizations/clustering/elbow_plot.png" alt="Elbow plot for Set A" width="460" />
  <br /><em>Figure 8. Elbow plot of K-means inertia for Set A (original 10 features, V2 clean data).</em>
</p>

<p align="center">
  <img src="../visualizations/clustering/cluster_profile_heatmap.png" alt="Set A standardized cluster profile heatmap" width="620" />
  <br /><em>Figure 9. Heatmap of standardized feature averages for Set A at k = 5 (note rare equity-form spikes driving Clusters 2 and 4).</em>
</p>

### 5.2 Old vs. New Set A: Fragility Confirmed

Removing just the synthetic `"Teaching Hospital"` row changed **Set A (`k = 5`)** sharply: silhouette rose `0.352 → 0.420` (min size `1 → 2`), sizes shifted **`32, 51, 1, 3, 35 → 57, 52, 4, 6, 2`**, and *Internal Medicine* joined the 6-member front-line group. Yet **Cluster `0` (`57`)** became a catch-all, while **Clusters `2` (`4`)** and **`4` (`2`)** remained rare-form artifacts (*stock-option* z = `5.28` for *Neurosurgery, Otolaryngology, Pediatrics, Urology*; *dividend/profit* z = `7.63`, `13.3%` share for *Medical Genetics, Ophthalmology*).

### 5.3 Sets A, B, and C at `k = 5` and Optimal `k = 3`

| Feature Set | Best `k` (`3–8`) | Best Sil. | `k = 5` Sil. (min) | `k = 5` Structure |
|---|---:|---:|---:|---|
| **Set A** (`10`) | `5` | `0.420` | `0.420` (`2`) | Catch-all (`57`), tiny (`52`), stock-opt (`4`), front-line (`6`), dividend (`2`) |
| **Set B** (`4`) | `3` | `0.533` | `0.449` (`1`) | Size ladder: tiny (`62`), mid (`29`), big (`24`), high-vol (`5`), *IM* (`1`) |
| **Set C** (`5`) | `3` | `0.463` | `0.363` (`1`) | Tiny in-kind (`43`), tiny cash (`30`), big-ticket (`23`), high-vol (`24`), *IM* (`1`) |

- **Set B exposes size as the hidden driver:** Without seeing payment form, cash share climbs with size (`29.5% → 65.4% → 72.6% → 73.7%`), except in the meal-heavy high-volume group (`51.3%`). Much of V1's cash/in-kind split was simply a proxy for specialty scale.
- **Set C (`k = 5`) gives the sharpest domain story:** Adding *only* cash share avoids rare-form oddballs while splitting tiny specialties into **in-kind/meals** (`43`, median `6.1%` cash) vs. **cash-leaning** (`30`, `66.7%` cash), and splitting large specialties into **big-ticket surgical/procedural** (`23`, median `$351`/payment, `80.0%` cash) vs. **high-volume smaller-ticket** (`24`, median `$71`/payment, `51.7%` cash).
- **Optimal `k = 3` is a clean scale cut:** Both **B** (`0.533`) and **C** (`0.463`) maximize silhouette at `k = 3` with nearly identical partitions (**ARI = `0.818`**, only `6` specialties differ): **tiny** (`71`/`67`), **big & mid-size** (`45`/`49`), and the identical **`5` front-line specialties** (*IM, PA, Family, Family Medicine, NP*). At `k = 5`, A/B/C agree moderately (A–B `0.424`, A–C `0.432`, B–C `0.402`). Presenting **both `k = 3` and `k = 5`** balances statistical separation against practical detail.

---

## 6. `node2vec` Embeddings & Cross-View Comparison (Step 6)

### 6.1 Setup & Validation

On the same weighted graph (`1,927` nodes, `26,263` edges), `embedding.py` trains `node2vec` (`64` dims, walk length `30`, `100` walks/node, `p = q = 1`, `window = 10`, seeds `42` and `7`). Sanity checks confirm meaningful geometry:
- **Payer overlap (Jaccard):** Top-5 embedding neighbors share **`32.6%`** of paying companies vs. **`11.0%`** for random pairs (~**3×** higher).
- **Seed stability:** `k = 5` specialties **ARI = `0.803`** (up from V1 baseline `0.687`); all-node `k = 6` **ARI = `0.787`** (V1: `0.904`).
- **2D t-SNE trustworthiness:** **`0.804`** (specialties) and **`0.952`** (all nodes).

### 6.2 Specialty Families vs. Disagreement with Payment Profiles

Clustering the `121` specialties in 64-D space (`k = 5`) gives a low silhouette (`0.140`) and uneven sizes (`6, 1, 31, 6, 77`). Cosine similarity (within cluster vs. outside) explains why:
- **Cluster `0` (`6`, `0.703` vs. `0.122`, gap `0.581`):** Tight **dental support** family (excludes *Dentist* itself).
- **Cluster `3` (`6`, `0.721` vs. `0.151`, gap `0.570`):** Tight **psychiatric nursing** family (+ *School*).
- **Cluster `2` (`31`, `0.468` vs. `0.138`, gap `0.330`):** Nursing, inpatient, and allied care.
- **Cluster `1` (`1`):** *Clinical Pharmacology* alone.
- **Cluster `4` (`77`, `0.207` vs. `0.144`, gap `0.063`):** Diffuse core holding *IM, Dentist, Ortho*, and **every big-money/high-volume specialty**.

**Figure 10** shows the exact same 2D t-SNE projection of all `121` specialties four times, colored by **Set A, Set B, Set C, and `node2vec` (`k = 5`)**—visually proving that payment-profile labels scatter across the embedding (2D silhouettes `-0.173`, `-0.156`, `-0.195`) while `node2vec`'s own clusters form cohesive blobs (`0.224`).

<p align="center">
  <img src="../visualizations/embedding/embedding_specialties_map.png" alt="2D t-SNE specialty map colored by Sets A, B, C, and node2vec" width="620" />
  <br /><em>Figure 10. Four-panel 2D t-SNE map of the 121 specialties (trustworthiness = 0.804), colored by Sets A, B, C, and node2vec (k = 5).</em>
</p>

| Comparison | ARI | NMI | Takeaway |
|---|---:|---:|---|
| `node2vec` vs. Set A (`k = 5`) | **`0.061`** | `0.177` | Dropped from V1 baseline `0.174` |
| `node2vec` vs. Set B (`k = 5`) | **`0.050`** | `0.273` | Removing forms did not align views |
| `node2vec` vs. Set C (`k = 5`) | **`0.074`** | `0.258` | Rises modestly at `k = 3` (`0.155`) |
| `node2vec` vs. Louvain (`k = 6`, all) | **`0.213`** | `0.449` | Matches V1 baseline `0.212` |

Cross-tabs reveal why ARI is near zero: **all major specialties collapse into `node2vec` Cluster `4`** (including `100%` of Set A `2/3/4`, Set B `1/2/3`, Set C `2/4`, and `22/23` of Set C `1`). Sets A, B, and C have near-zero silhouettes inside the embedding (`-0.007`, `0.003`, `0.021`). Because giant pharma/device firms pay almost every major specialty, `node2vec` only cleanly separates **small specialties with narrow payer sets**.

**The one agreement:** The **high-volume front-line group** stays tight in `node2vec` space—Set A Cluster `3` (gap **`0.336`**), Set B Cluster `3` (**`0.367`**), and Set C Cluster `2` (**`0.227`**), versus `0.012–0.113` for all other clusters.

### 6.3 Sweep Across `k = 3–8`

| `k` | Silhouette | Min Size | Stability (ARI) | ARI vs. A | ARI vs. B | ARI vs. C |
|---:|---:|---:|---:|---:|---:|---:|
| `3` | `0.112` | `27` | `0.412` | **`0.256`** | `0.139` | `0.173` |
| `4` | `0.139` | `6` | `0.653` | `0.139` | `0.132` | `0.154` |
| `5` | `0.140` | `1` | **`0.803`** | `0.061` | `0.050` | `0.074` |
| `6` | `0.109` | `6` | `0.552` | `0.155` | **`0.199`** | **`0.240`** |
| `7` | `0.116` | `6` | `0.518` | `0.128` | `0.089` | `0.161` |
| `8` | **`0.159`** | `1` | `0.601` | `0.086` | `0.039` | `0.095` |

Agreement never exceeds **`0.256`** and silhouettes stay low (`0.109–0.159`), confirming the disagreement is structural—not an artifact of choosing `k = 5`.

### 6.4 Focus Specialties & All-Node Louvain Alignment

Nearest cosine neighbors clarify individual positions:
- **Internal Medicine** sits beside primary care (*Family* `0.473`, *Pediatrics* `0.455`, *Family Med* `0.429`, *NP* `0.419`), contradicting its volume-based isolation in Sets B/C.
- **Dentist** sits purely inside dentistry (*Dental Lab Tech* `0.506`, *Oral Surgery* `0.489`, *Denturist* `0.485`, *Hygienist* `0.479`, *Assistant* `0.465`).
- **IME** neighbors unrelated small specialties (*Reprod. Endo.* `0.577`, *Phlebology* `0.449`, *NICU* `0.440`), likely reflecting sparse payer degree.

Across all `1,927` nodes, specialties cluster closer to other specialties than chance (`45%` of top-5 neighbors are companies vs. `94%` baseline). Louvain achieves nearly the same embedding silhouette (**`0.135`**) as `node2vec` `k = 6` (**`0.142`**), led by **Dental community `1`** (**`0.476`**) and **Surgical devices `4`** (`0.238`), while big pharma `3` stays diffuse (`0.052`). **Figure 11** shows this full all-node 2D t-SNE map (companies as dots, specialties as outlined squares), colored by Louvain community—highlighting the separated dental island alongside the intermixed central core.

<p align="center">
  <img src="../visualizations/embedding/embedding_all_nodes_map.png" alt="2D t-SNE map of all nodes colored by Louvain community" width="540" />
  <br /><em>Figure 11. 2D t-SNE map of all 1,927 nodes (trustworthiness = 0.952), colored by Louvain community (dots = companies, squares = specialties).</em>
</p>

Compared with V1's post-grading all-node baseline—where **Teaching Hospital** occupied one full cluster (`134` companies + `1` specialty)—removing it **freed a slot** in V2 for **`OB-GYN / Urology / College Health`** (`115` companies, `3` spec.) alongside Dental (`126` comp., `8` spec.—now including *Dentist*!), Ophthalmology/Optometrist (`77`, `2`), *IM* (`218`, `1`), Ortho/Neurosurgery/Podiatrist (`310`, `3`), and the big-pharma core (`960` comp., `104` spec., median company degree **`21`** vs. **`2–3`** elsewhere).

---

## 7. Cross-Method Characterization (Step 7)

Using **medians**, `characterize.py` shows that **three forces** organize *every* clustering:

1. **Scale:** Tiny specialties (`34–65` payments, `8–12` companies, `$2k–$3k`) up to *Internal Medicine* (`3.9M` payments, `1,123` companies, `$606.5M`).
2. **Recipient type:** Clean splits between physician-side clusters (top-10% share **`82%–89%`**, near the global `90.3%`) and lower-dollar practitioner-side clusters.
3. **Payer identity:**
   - In **Sets A/B/C**, tiny practitioner clusters are dominated by **AbbVie** (`28.1%` A1, `42.8%` B0, `31.6%` C3; `18.4%–21.0%` at `k = 3`), whereas big physician clusters are led by **device firms** (*Stryker, Arthrex, DePuy Synthes*: `9.2%`, `8.5%`, `8.3%` in Set C1, `30.4%` consulting). Set A's isolated Cluster `4` is essentially an **eye-care group** (*RxSight* `14.0%`, *Alcon Vision* `11.8%`, *Alcon Research* `8.7%`).
   - In **`node2vec` (`k = 5`)**, small clusters are defined by **niche shared payers**: *Ultradent* (`59.0%`) in dental support; *Otsuka* (`40.2%`) in psychiatric nursing; *Alkermes* (`38.5%`) + *Eli Lilly* (`33.5%`) in Clinical Pharmacology (`80.6%` consulting); and *AstraZeneca* (`13.1%`) / *Merck* (`11.0%`) in nursing/allied care. In the 77-specialty core, no company exceeds **`5.5%`**.

**Small-sample lesson:** Tiny practitioner clusters show **lower Gini (`0.556–0.645`)** yet **higher top-1 share (`33%–41%`)** simply because their median specialty has only `8–14` recipients—validating the `≥30`-recipient cutoff in Step 5.

---

## 8. Anomaly Indicators (Step 5) & Evaluation

All five transparent indicators remained highly stable after removing hospitals:

| # | Indicator & Rule | V1 Flags (Eligible) | V2 Flags (Eligible) | Key V1 → V2 Change |
|---|---|---:|---:|---|
| 1 | High recipient (`z > 3`, ≥30 rec.) | `9,939` (`1,188,888`) | `9,934` (`1,187,616`) | Top 10 identical. #1: *Dentist* `1013205` (`$91.08M`, `z=9.64`) |
| 2 | Frequent pair (`≥71` pay., top `0.1%`) | `4,705` (`4,616,279`) | `4,672` (`4,605,649`) | *KLS-Martin → TH* (`862`, `597`) gone; new #1 *AbbVie* (`507`) |
| 3 | Large pair (`z > 3`, ≥20 comp.) | `65` (`26,506`) | `64` (`25,960`) | Top 10 identical. #1: *AbbVie → Neuroscience* (`$289.4k`, `z=4.72`) |
| 4 | High-Gini specialty (top 10%, ≥30 rec.) | `8/75` (`≥0.932`) | `8/74` (`≥0.931`) | *Teaching Hospital* gone; *Pediatrics* (`0.9316`) enters #8 |
| 5 | Dominant company (≥50%, ≥5 payers) | `19` (`26,752`) | `19` (`26,206`) | Top 10 identical. *AbbVie → Chronic Care* (`96.5%`), *CSL → IME* (`96.1%`) |

*Indicator 1 evaluates recipients separately within each specialty, so eligible pairs (`1,187,616`) exceed unique IDs (`988,992`).*

Cross-step links are coherent: *Chronic Care* and *Neuroscience* sit inside AbbVie-led tiny clusters, while *Dentist* (`Gini 0.959`) and *IME* (`0.958`) flag the **same underlying payouts** across multiple indicators (so flags must never be double-counted).

The bar charts below summarize the two specialty-level red-flag views: **Figure 12** shows the eight highest-Gini specialties flagged by Indicator 4 (noting how *Teaching Hospital* exited and *Pediatrics* entered at the cutoff), and **Figure 13** shows the top company–specialty pairs where a single firm supplies over 50% of specialty dollars (Indicator 5).

<p align="center">
  <img src="../visualizations/anomaly/anomaly_4_concentration.png" alt="Top concentrated specialties by Gini (Indicator 4)" width="520" />
  <br /><em>Figure 12. Indicator 4: highest-concentration specialties (Gini ≥ 0.931, min 30 recipients).</em>
</p>

<p align="center">
  <img src="../visualizations/anomaly/anomaly_5_dominant_companies.png" alt="Top dominant company–specialty pairs (Indicator 5)" width="520" />
  <br /><em>Figure 13. Indicator 5: top company–specialty pairs where one payer accounts for ≥ 50% of specialty dollars (min 5 payers).</em>
</p>

**Evaluation without accuracy:** Per the specification, V2 is judged on **interpretability** (clear one-sentence rules; scale, type, and payer stories), **domain meaningfulness** (3× payer-overlap validation; recognizable dental/eye-care/ortho ecosystems), and **stability** (unchanged network, red flags, and `node2vec` seed ARI `0.803`, with Set A's fragility diagnosed and resolved).

---

## 9. Limitations & Future Work

- **Unexamined extreme payouts:** Product/nature details behind *CSL Plasma*'s repeated links and *Dentist* `1013205` (`$91.1M`) were not drilled into and should not be over-interpreted.
- **Pending clustering visuals/tests:** Heatmaps exist only for Set A (not Sets B/C), and `k = 4` remains untested.
- **Biased walks:** Neutral `node2vec` (`p = q = 1`) could be contrasted with biased BFS/DFS walks to test structural-role separation among major specialties.
- **Parked hospital dataset:** `teaching_hospitals_2024.parquet` (`37,388` rows, `19.84%` of dollars) merits a standalone institutional study, starting with *KLS-Martin*.
- **Single-year data:** Program Year 2024 alone cannot separate one-off licensing/royalty spikes from recurring ties.

---

## Appendix: Glossary of Shorthands & Abbreviations

To ensure full transparency, every shortened label, column shorthand, specialty abbreviation, and technical acronym used in this report (and the accompanying English and Macedonian slide decks) is defined below.

### A. Shortened Official CMS Payment / Column Names

| Shorthand Used | Exact CMS / Output Term |
|---|---|
| `Non-CE speaking/services` (MK: `Говори и други услуги`) | `Compensation for services other than consulting, including serving as faculty or as a speaker at a venue other than a continuing education program` |
| `Cash` (MK: `Кеш`) | `Cash or cash equivalent` |
| `In-kind` (MK: `Во стока/услуга`) | `In-kind items and services` |
| `Dividend/profit` (MK: `дивиденда или профит`) | `Dividend, profit or other return on investment` |
| `Stock/ownership` (MK: `удел`) | `Stock, stock option, or any other ownership interest` |
| `Rare equity forms` | Combined total of the 4 payment forms above (`Dividend/profit`, `Stock/ownership`, `Stock option`, `Stock`) |
| `Royalty/License` (MK: `Авторски права`) | `Royalty or License` |

### B. Shortened Specialty Names

| Shorthand Used | Exact NUCC Specialty Name |
|---|---|
| `IM` | `Internal Medicine` |
| `PA` | `Physician Assistant` |
| `NP` | `Nurse Practitioner` |
| `CRNA` | `Nurse Anesthetist, Certified Registered` |
| `Ortho` / `Ortho Surgery` | `Orthopaedic Surgery` |
| `Neurosurg.` / `Neurosurgery` | `Neurological Surgery` |
| `OB-GYN` | `Obstetrics & Gynecology` |
| `IME` | `Independent Medical Examiner` |
| `Ophth.` | `Ophthalmology` |
| `Derm.` | `Dermatology` |
| `Peds` | `Pediatrics` |
| `Pod.` | `Podiatrist` |
| `Psych/Neuro` | `Psychiatry & Neurology` |
| `Family Med` | `Family Medicine` |
| `Reprod. Endo.` | `Reproductive Endocrinology/Infertility` |
| `NICU` | `Neonatal Intensive Care` |
| `Dental Lab Tech` | `Dental Laboratory Technician` |

### C. Shortened Dataset / Company / Table Labels

| Shorthand Used | Meaning |
|---|---|
| `TH` / `TH_` | `Teaching Hospital` (V1's synthetic ID prefix and label) |
| `V1` / `V2` | Version 1 / Version 2 |
| `rec.` | Recipients (distinct recipients) |
| `comp.` / `c/s` (MK: `к/с`) | Companies / Specialties |
| `elig.` | Eligible rows/pairs meeting a rule's minimum cutoff |
| `deg.` / `med. deg.` | Graph degree / median degree |
| `sil.` (MK: `сил.`) | Silhouette score |
| `stab.` (MK: `стаб.`) | Seed stability (ARI between random seeds 42 and 7) |
| `high-vol` (MK: `густи`) | High-volume front-line specialty cluster |
| `big-ticket` (MK: `скапи`) | Larger mean-amount, cash-heavy specialties |
| `stock-opt` | `share_Stock option` |
| `div.` (MK: `див.`) | `share_Dividend, profit or other return on investment` |
| `pay.` | Payments (`n_payments`) |
| `Squibb` | `E.R. Squibb & Sons, L.L.C.` |
| `Globus` | `Globus Medical, Inc.` |
| `Lilly` | `Lilly USA, LLC` / `Eli Lilly and Company` (two separate strings in CMS; kept as exact strings in the scripts) |
| `CSL` | `CSL Plasma Inc.` |
| `AbbVie` | `ABBVIE INC.` |
| `p ≠ q` | Biased `node2vec` walk parameters (`p`, return parameter; `q`, in-out parameter) |

### D. Technical & Metric Abbreviations

| Abbreviation | Full Term / Meaning |
|---|---|
| `ARI` | Adjusted Rand Index (`0` = random agreement, `1` = identical clustering) |
| `NMI` | Normalized Mutual Information |
| `NUCC` | National Uniform Claim Committee (provider taxonomy standard) |
| `CMS` | Centers for Medicare & Medicaid Services |
| `t-SNE` | t-distributed Stochastic Neighbor Embedding |
| `Q-Q` | Quantile-Quantile plot |
| `CE` | Continuing Education (accredited medical education program) |
| `p75`, `p95`, `p99`, `p99.9` | 75th, 95th, 99th, and 99.9th percentiles |
