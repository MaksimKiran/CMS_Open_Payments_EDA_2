# CMS Open Payments 2024, Version 2: the story of what changed

This is the working diary of the second version of the project. The first version (steps 1 to 5: preprocessing, stats, network, clustering, anomaly) was graded 9/10. Version 2 is the extra work for the 10: we remove teaching hospitals, poke at the clustering step to see how much it depends on the payment-form columns, add node2vec, and finally write a report on what changed and what did not.

The document was written iteratively, one script output at a time. All script sections are now filled in, so this file is basically the skeleton of the final report.

> Old project = the graded version. New project = this one (`DATA_MINING_CMS_PROJECT_VERSION2`). "Old" and "new" values below always mean those two.

## How to read the references

Every claim points to a number in a script output, written like this: *(script → "printed heading of the section")*. The headings are the ones the scripts print, for example *(stats.py → "Lorenz curve as numbers")*. Old values come from the old project's outputs, new values from the new project's outputs.

## The plan

1. Remove teaching hospitals from the main analysis and keep them as a small separate dataset.
2. Experiment with the clustering step, mainly by removing or reducing the six payment-form features.
3. Use node2vec on the company-specialty network, compare its clustering with the original clustering, try different values of k, and see what changes and what stays constant.
4. Write a report on how the results changed and how they did not.

Run order: `preprocess.py`, `stats.py`, `network.py`, `clustering.py`, `anomaly.py`, `embedding.py`, `characterize.py`.

## What is in the `data/` folder

A short map of the tables, so the files can be understood without opening them. "Company" is always the column `Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name` and "specialty" is `Covered_Recipient_Specialty_1`. Amounts are in US dollars, `n_payments` is the number of individual payments behind a total, and every `log_` column is log(1 + value). Cluster numbers are arbitrary labels (cluster 0 of one table has nothing to do with cluster 0 of another).

| File (created by) | Rows | One row is | Main columns |
|---|---|---|---|
| `raw_data.csv`, `raw_data_cache.parquet` (download, `preprocess.py`) | 15,498,687 | one payment record from CMS General Payments 2024, hospitals included | the 14 loaded CMS columns (company, recipient ID, hospital ID, recipient type, state, specialty, amount, date, nature, form, number of payments, product indicator, product name, record ID) |
| `general_payments_2024_clean.parquet` (`preprocess.py`) | 15,461,299 | one payment to a physician or non-physician practitioner (no hospitals) | the raw columns without the hospital ID, with standardized company names and a one-level specialty, plus `Log_Amount` |
| `teaching_hospitals_2024.parquet` (`preprocess.py`) | 37,388 | one payment to a teaching hospital | like the clean table, but with `Teaching_Hospital_ID` instead of the profile ID and no specialty; has `Log_Amount` |
| `aggregates/company_specialty.csv` (`preprocess.py`) | about 26,263 | one company paying one specialty | company, specialty, `total_amount`, `n_payments`, `n_recipients` (distinct recipients), `mean_amount` (total per payment). Builds the network |
| `aggregates/company_physician.csv` (`preprocess.py`) | 4,605,649 | one company paying one recipient (physician or practitioner) | company, `Covered_Recipient_Profile_ID`, `total_amount`, `n_payments` |
| `aggregates/specialty_year.csv` (`preprocess.py`) | 121 | one specialty (the year is always 2024) | specialty, `total_amount`, `n_payments` |
| `network/nodes.csv` (`network.py`) | 1,927 | one node of the company-specialty network | `node`, `kind` (company or specialty), `degree`, `weighted_degree`, `degree_centrality`, `community` (Louvain) |
| `network/edges.csv` (`network.py`) | about 26,263 | one company-specialty link | `company`, `specialty`, `total_amount`, `n_payments`, `n_recipients`, `payments_per_recipient` |
| `network/communities.csv` (`network.py`) | 6 | one Louvain community | `community`, `n_companies`, `n_specialties`, `top_companies`, `top_specialties` |
| `network/independent_medical_examiner_nodes.csv` (`network.py`) | 60 | one node of the company-physician network of Independent Medical Examiner | like `nodes.csv`, with `kind` = company or physician |
| `clustering/specialty_clusters.csv` (`clustering.py`) | 121 | one specialty and its profile | specialty, `n_payments`, `total_amount`, `n_companies`, `mean_amount`, `log_total_amount`, `log_mean_amount`, six `share_` columns (share of the specialty's money paid as in-kind, cash, dividend/profit, stock/ownership interest, stock option, stock), `cluster` (set A at k=5) |
| `clustering/specialty_clusters_all_versions.csv` (`clustering.py`) | 121 | one specialty | specialty and the cluster labels `cluster_A`, `cluster_B`, `cluster_C` (k=5) and `cluster_A_best`, `cluster_B_best`, `cluster_C_best` (best k of each set) |
| `embedding/embeddings.csv` (`embedding.py`) | 1,927 | one node of the network | `node`, `kind` (company or specialty), `dim_0` to `dim_63` (the node2vec vector), `specialty_cluster` (K-means k=5, only filled for specialties), `all_nodes_cluster` (K-means k=6 on all nodes) |
| `anomaly/flagged_cases.csv` (`anomaly.py`) | 14,697 | one flagged case of one indicator | `indicator` (1 to 5), `entity` (what is flagged, parts separated by " \| ": specialty and recipient ID for indicator 1, company and recipient ID for 2, company and specialty for 3 and 5, the specialty for 4), `key_value` (z-score for 1 and 3, number of payments for 2, Gini for 4, share of the specialty total for 5), `cutoff` (the rule in words) |

Set A is the original 10 features, set B the 4 numeric ones, and set C the 4 numeric ones plus the cash share (section 4).

---

## Scoreboard: old vs new

| Metric | Old | New | Source |
|---|---|---|---|
| Rows in the analyzed dataset | 15,498,687 (incl. hospitals) | 15,461,299 | preprocess.py (old) "Loaded ... rows"; stats.py (new) "Amount summary" |
| Specialties | 122 (incl. fake "Teaching Hospital") | 121 | stats.py (new) "Bar charts as numbers" |
| Gini of recipient totals | 0.9421 | 0.9287 | stats.py first printed lines |
| Top 1% of recipients get | 72.6% | 66.8% | stats.py first printed lines |
| Top 10% of recipients get | 92.2% | 90.3% | stats.py first printed lines |
| Network nodes (companies, specialties) | 1,961 (1,839, 122) | 1,927 (1,806, 121) | network.py first printed lines |
| Network edges | 26,809 | 26,263 | network.py first printed lines |
| Louvain communities, modularity | 6, 0.169 | 6, 0.168 | network.py "Louvain found ..." |
| K-means (original 10 features) silhouette at k=5 | 0.352 | 0.420 | clustering.py "Choosing number of clusters" |
| K-means cluster sizes at k=5 | 32, 51, 1, 3, 35 | 57, 52, 4, 6, 2 | clustering.py "Number of specialties per cluster" |
| Anomaly flags (indicators 1 to 5) | 9,939; 4,705; 65; 8 of 75; 19 | 9,934; 4,672; 64; 8 of 74; 19 | anomaly.py "Possible red flags" lines |
| node2vec vs K-means agreement at k=5 (ARI, sets A / B / C) | A: 0.174 (B and C did not exist yet) | 0.061 / 0.050 / 0.074 | old: old clustering.py "ARI with node2vec clusters"; new: embedding.py "Agreement" |
| node2vec vs Louvain, all nodes (ARI) | **TODO** baseline run on the old data (node2vec was added after grading and its old output was not saved) | 0.213 | embedding.py "Agreement" |

---

## 1. `preprocess.py`

### Why we removed the teaching hospitals

In the old version, teaching hospitals were kept in the main table. Because they have no profile ID and no specialty, we gave them a made-up specialty ("Teaching Hospital") and an ID with the prefix `TH_`. It worked technically, but it was conceptually messy: a hospital is an institution, a physician is a person, and a payment of \$1,000 to one is not the same thing as \$1,000 to the other. The made-up specialty then travelled through every later step as if it were a real medical specialty, showing up as a node in the network, as a member of a cluster and as a flagged "specialty" in the anomaly step.

The thing that made this a real problem and not just a tidy-up: hospitals are only 0.24% of the rows (37,388 of 15,498,687, *old preprocess.py → value counts of `Covered_Recipient_Type`*) but their share of all payment dollars is about 20% (give or take 0.1 percentage points; this is the figure printed by the new `preprocess.py` diagnostics when we first ran it, we did not rerun the script just to copy the decimals). So a tiny group of rows was carrying a fifth of all money.

### What the script does now

Hospitals are split off right after the missing-value step and saved as their own small dataset, `data/teaching_hospitals_2024.parquet`. The main dataset (`general_payments_2024_clean.parquet`) and all aggregate tables are built without them. The fake "Teaching Hospital" specialty and the `TH_` IDs are gone, and company names are standardized on both datasets together so a company has the same spelling in each.

* Rows in the main dataset: 15,498,687 → 15,461,299 (the difference is exactly the 37,388 hospital rows)
* Specialties: 122 → 121 (stats.py, "Bar charts as numbers")
* Companies in the network: 1,839 → 1,806, so 33 companies paid only hospitals and left the main analysis completely (network.py first printed lines)

* Aggregate tables (old → new): `company_specialty` 26,809 → 26,263 rows (the edge count of the network, *network.py first printed lines*), `company_physician` 4,616,279 → 4,605,649 rows (the "eligible" count of indicator 2, *anomaly.py → "2. Very frequent payments"*), `specialty_year` 122 → 121 rows (*stats.py → "Bar charts as numbers"*)
* The number of company-name variants found by the diagnostic (old: 61) was not recorded in the new run

### How to read this

The hospital dataset is not thrown away, it is parked. It is interesting by itself: in the old anomaly output, the two most frequent company-to-recipient payment pairs were both hospitals (KLS-Martin to `TH_14335` with 862 payments and to `TH_15017` with 597, *old anomaly.py → indicator 2 top 10*). Those cases no longer appear in the main analysis. A small hospital-only analysis is a later idea.

---

## 2. `stats.py`

### What we changed in the script

Almost nothing in the logic. We only added a text block at the end that prints, as numbers, everything the figures show. The reason is practical: images cannot be pasted into the chat, so every claim we make about a figure now has a number behind it.

### Concentration got a bit lower, but is still extreme

| | Old | New |
|---|---|---|
| Gini | 0.9421 | 0.9287 |
| Top 1% of recipients | 72.6% | 66.8% |
| Top 5% | 88.3% | 85.6% |
| Top 10% | 92.2% | 90.3% |

(*stats.py → first printed lines*). This is what we expected: hospitals had very large totals, so removing them lowers the concentration a little. The lowest 50% of recipients hold 1.15% of all money, the lowest 90% hold 9.7%, and the lowest 99% hold 33.2% out of 988,992 recipients (*stats.py → "Lorenz curve as numbers"*). The take-away for the report is that the main finding of the first version survives the cleanup: the money is concentrated in a very small group of recipients.

![Lorenz curve of recipient totals](visualizations/bars_and_histogram/lorenz_curve.png)

### The amounts are not lognormal, and now we can say why

The log amounts have a skewness of 1.93 and an excess kurtosis of 6.30 (both would be 0 for a normal curve, *stats.py → "Log amount"*). The Q-Q numbers show two separate problems: a very heavy upper tail (at the 99% mark the actual log amount is 2.01 above what a normal curve predicts, at 99.9% it is 2.48 above) and a pile-up in the middle (the 75% quantile is 0.68 below the normal prediction) (*stats.py → "Q-Q plot as numbers"*).

The histogram has a few separate peaks (*stats.py → "Log amount" table, rows marked `<-- peak`*):

* a main peak at roughly \$19 to \$32, with 34.4% of all rows in that single bin; the median payment is \$20.36 (*"Amount summary"*)
* a second peak around \$89 to \$147 (6.2% of rows). 83% of the rows between \$90 and \$244 are Food and Beverage, and the most common exact amounts are \$125 (110,452 rows), \$122 and \$100 (*"Rows with log amount 4.5 to 5.5"*). Our reading is that these are larger meals, but that is an interpretation, not something the data states
* a smaller third bump near \$1,800 to \$3,000

So there is no single lognormal shape. It is closer to a mix: a huge crowd of small meals and a thin tail of big fees.

![Raw and log amount histograms](visualizations/bars_and_histogram/amount_histograms.png)
![Q-Q plot of the log amount](visualizations/bars_and_histogram/log_amount_qq_plot.png)

### What drives the money

Rows and money tell completely different stories (*stats.py → "By nature of payment", "Violin / ECDF by form of payment", "By recipient type"*):

* Food and Beverage is 91.7% of rows but only 15.1% of the money
* Compensation for services, consulting fees and royalties together are 2.8% of rows but 60.5% of the money (21.9%, 20.5% and 18.1%)
* In-kind payments are 86.8% of rows and 20.5% of money, cash is 13.2% of rows and 78.2% of money
* Physicians receive 91.2% of the money, non-physician practitioners 8.8%

The two rare payment forms matter later for the clustering: dividend, stock, stock option and ownership interest together are only 593 rows (255 + 207 + 104 + 27), but their individual amounts are huge (the median of the stock option rows is \$15,300).

![Violin plot by payment form](visualizations/violin/log_amount_by_payment_type.png)
![Violin plot by specialty](visualizations/violin/log_amount_by_specialty.png)

### Specialties

Orthopaedic Surgery is now first by total amount with \$628.1M (22.9% of all money), just ahead of Internal Medicine with \$606.5M (22.1%). The top 5 specialties hold 61.7% of the money (*stats.py → "Bar charts as numbers"*). They are opposites in how they get there: Internal Medicine has 24.6% of all payments but a median of about \$21 and only a few large ones, while Orthopaedic Surgery has 2.3% of payments, a median of \$56 and a 99th percentile of \$16,800 (*"Violin / ECDF by specialty"*). The front-line specialties (Family, Physician Assistant, Family Medicine, Nurse Practitioner) each have 7% to 10% of all payments but only about 2% of the money each.

![Top specialties by total amount](visualizations/bars_and_histogram/top_specialties_by_total_amount.png)
![Top specialties by number of payments](visualizations/bars_and_histogram/top_specialties_by_payment_count.png)

---

## 3. `network.py`

### What changed

The script is unchanged. We just fed it the data without hospitals.

| | Old | New |
|---|---|---|
| Nodes | 1,961 (1,839 companies, 122 specialties) | 1,927 (1,806 companies, 121 specialties) |
| Edges | 26,809 | 26,263 |
| Louvain communities, modularity | 6, 0.169 | 6, 0.168 |
| Company degree: median, max | 7, 90 | 7, 89 |
| Companies paying only one specialty | 17.9% | 18.1% |
| Specialty degree: median, max | 84, 1,123 | 79, 1,123 |

(*network.py → first printed lines, "Louvain found ...", "Company degree ...", "Specialty degree ..."*). The 546 edges that disappeared are the links from companies to the old "Teaching Hospital" node, which had exactly degree 546 and weighted degree 6,092.5 in the old network (*old network.py → "Top 15 specialties by weighted degree"*). Every top company lost exactly one connection (AstraZeneca 90 → 89, Merck 86 → 85, AbbVie 79 → 78) and their money strength dropped slightly (AbbVie 853.6 → 838.2), but the rankings did not move: AbbVie is still first by weighted degree and AstraZeneca is still the broadest company (*"Top 15 companies by degree" and "by weighted degree"*). All specialty rankings are identical, with Internal Medicine first (degree 1,123, weighted degree 10,504), followed by Physician Assistant, Surgery, Orthopaedic Surgery and Family.

![Top companies by weighted degree](visualizations/network/network_top_companies.png)

### Communities: same six stories

Louvain re-labels its communities every run, so we matched old and new by their top members (this matching is ours, done by eye):

| Theme | Old (companies / specialties) | New |
|---|---|---|
| Big pharma and primary care | 344 / 77 | 281 / 77 |
| Internal Medicine, Family Medicine, Pediatrics, Psychiatry & Neurology | 545 / 8 | 432 / 10 |
| Surgical devices with Physician Assistant, Orthopaedic and Neurological Surgery | 471 / 13 | 468 / 10 |
| Dental | 131 / 10 | 131 / 9 |
| Surgery, Radiology, OB-GYN, Urology | 206 / 8 | 316 / 8 |
| General Practice, Ophthalmology, Otolaryngology, Dermatology | 142 / 6 | 178 / 7 |

(*new: network.py → "Community summary"; old: first project's report, Table of Louvain communities*). The weakness we saw before is unchanged and even easier to see: all of the 15 broadest companies are in the same community (community 3, the big pharma one), and among the top 15 by money only Stryker is somewhere else (*"Top 15 companies by degree" and "by weighted degree"*). A handful of giants pay almost every specialty, which is why modularity stays at 0.168.

![Core network](visualizations/network/network_core_graph.png)

### Repeated links

The hospital-related rows left the "payments per recipient" ranking, and what is left is dominated by one company: CSL Plasma is 10 of the top 15 rows, led by Obstetrics & Gynecology (138 payments per recipient over 8 recipients) and Hospitalist (84 over 5). A second plasma company, Kedplasma, appears too, with Pathology (26 per recipient) (*network.py → "Top 15 edges by payments per recipient"*). We have not checked what these payments are, so for now this is a pattern worth looking at, not a conclusion.

### The Independent Medical Examiner example

Identical to the old run: 60 nodes (24 companies and 36 physicians), 50 edges, 12 communities, AbbVie as the hub with 20 physicians (weighted degree 87.41). One physician (1792354) is connected only to CSL Plasma with weighted degree 12.093 (*network.py → Independent Medical Examiner table*). That is the payment that later makes this specialty look extremely concentrated.

![Independent Medical Examiner network](visualizations/network/network_independent_medical_examiner.png)

**Interpretation for the report:** the network is very robust to removing the hospitals. Modularity moved by 0.001, the hubs are the same, and the same six themes come out. This is a clean "what did not change" result.

---

## 4. `clustering.py`

### Why we are experimenting with the payment form

In the original clustering, each specialty was described by 10 numbers: 4 numeric features (number of payments, log total amount, log mean amount, number of paying companies) and 6 shares, each saying what fraction of the specialty's money was paid in one payment form. All six shares come from one single raw column (`Form_of_Payment_or_Transfer_of_Value`), so that one column got 60% of the vote in the K-means distance. On top of that, four of the six forms are almost always zero, and a few specialties with a non-zero value look extremely far from everyone else. That is how the old clustering ended up with an "Internal Medicine alone" cluster and a three-specialty "odd" cluster. We wanted to know how much of the old result was about the payments and how much was about that column.

So `clustering.py` now runs three feature sets side by side (the original script is untouched above the new section):

* **A**: the original 10 features
* **B**: only the 4 numeric features
* **C**: the 4 numeric features plus the cash share. We skipped a set D with a combined "rare forms" share.

All three use k=5 for the comparison so they can be compared fairly. Silhouette scores of different sets cannot be compared with each other, because they are measured in different spaces.

### The check behind set C

Set C keeps only the cash share and drops the in-kind share, which is only fair if the two add up to about 100%. They do: the average is 99.48%, the median is exactly 100%, and only three specialties are below 95% (*clustering.py → "Cash share + in-kind share per specialty"*):

* Hospitalist: 90.39% (rare forms 9.61%)
* Medical Genetics: 84.24% (rare forms 15.76%)
* Ophthalmology: 85.65% (rare forms 14.35%)

These are exactly the three "odd" specialties from the old clustering, so we know the rare forms are what made them odd.

### Set A: the original features, now without hospitals

| | Old | New |
|---|---|---|
| Silhouette at k=2 | 0.348 | 0.353 |
| Silhouette at k=5 (smallest cluster) | 0.352 (1) | 0.420 (2) |
| Cluster sizes | 32, 51, 1, 3, 35 | 57, 52, 4, 6, 2 |
| Internal Medicine | alone | in a group of 6 |
| Odd trio | Hospitalist, Medical Genetics, Ophthalmology | Medical Genetics and Ophthalmology only |

(*clustering.py → "Choosing number of clusters" and "Number of specialties per cluster"*). Removing one row of data (the hospital pseudo-specialty) changed the shape of the clustering noticeably, and that is a result in itself: single-specialty clusters in set A are fragile.

![Elbow plot of the original 10 features](visualizations/clustering/elbow_plot.png)
![Cluster profile heatmap of set A](visualizations/clustering/cluster_profile_heatmap.png)

**Characterizing the clusters of A** (*clustering.py → "Cluster profile (raw values, not standardized)"*). Dollar values below are rough, converted from the log columns, so read them as "typical specialty in this cluster":

| Cluster | Specialties | Payments | Typical total | Companies | Cash / in-kind | What it is |
|---|---|---|---|---|---|---|
| 0 | 57 | 97,566 | about \$0.7M | 296 | 74% / 26% | A catch-all, from Dental Assistant to Orthopaedic Surgery and Dentist |
| 1 | 52 | 1,009 | about \$2.6k | 33 | 17% / 83% | Small, in-kind: nursing and allied roles, Home Health, School |
| 2 | 4 | 163,686 | about \$42M | 558 | 78% / 20% | Neurological Surgery, Otolaryngology, Pediatrics, Urology; stands out for stock-option payments |
| 3 | 6 | 1,547,977 | about \$51M | 811 | 46% / 53% | The high-volume group: Family, Family Medicine, Internal Medicine, Nurse Practitioner, Physician Assistant, Certified Registered Nurse Anesthetist |
| 4 | 2 | 118,436 | about \$17M | 288 | 71% / 14% | Medical Genetics, Ophthalmology; 13% of their money is dividend or profit payments |

The point to take from this: cluster 0 is far too mixed to be useful, and clusters 2 and 4 exist because of rare payment forms (the standardized stock option share of cluster 2 is 5.28 and the dividend share of cluster 4 is 7.63, *"Cluster profile (standardized feature averages)"*). The only really clean cluster is the small in-kind one.

### Set B: only the 4 numeric features

Silhouette is best at k=3 (0.533, smallest cluster 5), then k=2 (0.515) and k=4 (0.513); at k=5 it is 0.449 with a smallest cluster of 1. Inertia drops from 247.8 at k=2 to 158.5, 127.4, 95.9 and 72.1, with the clearest bend around k=3 to 4 (*clustering.py → "[Set B: 4 features] Choosing number of clusters"*). Sizes at k=5: 62, 24, 1, 5, 29.

**Characterizing the clusters of B** (*"[Set B] Using k=5" → raw profile and "Specialties per cluster"*). It comes out as a clean size ladder:

| Cluster | Specialties | Payments | Typical total | Companies | Typical payment | Cash share |
|---|---|---|---|---|---|---|
| 0 | 62 | 591 | about \$1.8k | 24 | about \$40 | 29% |
| 4 | 29 | 42,603 | about \$0.9M | 208 | about \$150 | 65% |
| 1 | 24 | 184,796 | about \$31M | 570 | about \$235 | 73% |
| 3 | 5 | 1,240,520 | about \$70M | 792 | about \$58 | 51% |
| 2 | 1 | 3,883,434 | about \$600M | 1,123 | about \$157 | 74% |

* Cluster 0 (tiny): Registered Nurse, School, Hospice, Home Health, Gastroenterology and 57 more
* Cluster 4 (middle): Independent Medical Examiner, Medical Genetics, Nuclear Medicine, Oncology, Optometrist, Primary Care
* Cluster 1 (big): Dentist, Dermatology, Orthopaedic Surgery, Radiology, Surgery, Pediatrics, Neurological Surgery, Ophthalmology
* Cluster 3 (high volume, small payments): Family, Family Medicine, Nurse Practitioner, Physician Assistant, Psychiatry & Neurology
* Cluster 2: Internal Medicine alone

Payment form was not used here, yet it lines up with size: the cash share rises from 29% in the tiny cluster to 65% in the middle one and 73% in the big one. The high-volume group is the exception (51% cash, 49% in-kind), which fits with what we saw in stats.py: many small payments are mostly meals. So a good part of the old "cash vs in-kind" split was really a size effect.

*Figure to add:* heatmap of the set B cluster profiles. `clustering.py` currently draws a heatmap only for set A.

### Set C: 4 numeric features plus the cash share

Silhouette is best at k=3 (0.463, smallest cluster 5) and is 0.363 at k=5. Sizes at k=5: 30, 23, 24, 43, 1 (*clustering.py → "[Set C: 5 features] Choosing number of clusters" and "[Set C] Using k=5"*).

**Characterizing the clusters of C** (*raw profile and "Specialties per cluster"*):

| Cluster | Specialties | Payments | Typical total | Companies | Typical payment | Cash share |
|---|---|---|---|---|---|---|
| 3 | 43 | 1,106 | about \$2.5k | 31 | about \$36 | 10% |
| 0 | 30 | 1,053 | about \$6.4k | 57 | about \$65 | 69% |
| 1 | 23 | 80,531 | about \$7.7M | 342 | about \$430 | 82% |
| 2 | 24 | 415,769 | about \$19M | 593 | about \$85 | 56% |
| 4 | 1 | 3,883,434 | about \$600M | 1,123 | about \$157 | 74% |

* Cluster 3: tiny and almost all in-kind (90%): nursing and allied roles, Home Health, School, Registered Nurse
* Cluster 0: tiny but cash-leaning: Dental Assistant, Dental Hygienist, Oncology, Nephrology, Pain Management
* Cluster 1, the big-ticket specialties: Orthopaedic Surgery, Neurological Surgery, Dentist, Ophthalmology, Radiology, Plastic Surgery, Transplant Surgery, Independent Medical Examiner
* Cluster 2, the high-volume front-line specialties: Family, Family Medicine, Pediatrics, Dermatology, Surgery, Nurse Practitioner, Physician Assistant, Psychiatry & Neurology
* Cluster 4: Internal Medicine alone

The cash share did two things: it split the tiny specialties into "in-kind only" and "cash-leaning", and it split the big ones into "few large cash payments" (about \$430 each, 23 specialties) and "many smaller payments" (about \$85 each, 24 specialties). Both splits are easy to explain, which is a point in favor of C.

*Figure to add:* heatmap of the set C cluster profiles.

### Sets B and C at their best silhouette (k=3)

After the fair comparison at k=5 we reran B and C at k=3, which has the best silhouette for both (B 0.533, C 0.463, smallest cluster 5 in both; *clustering.py → "[Set B: 4 features] Choosing number of clusters" and "[Set C: 5 features] ..."*). Set A stays at k=5 (0.420; k=11 is marginally higher at 0.422 but has a one-specialty cluster).

| Cluster | Specialties | Mean payments | Typical total | Companies | Typical payment | Cash share |
|---|---|---|---|---|---|---|
| B0 (big and mid-size) | 45 | 144,792 | about \$9M | 428 | about \$209 | 71% |
| B1 (front-line, high volume) | 5 | 1,841,800 | about \$90M | 885 | about \$56 | 49% |
| B2 (tiny) | 71 | 966 | about \$3.2k | 36 | about \$45 | 33% |
| C0 (front-line, high volume) | 5 | 1,841,800 | about \$90M | 885 | about \$56 | 49% |
| C1 (tiny) | 67 | 1,342 | about \$2.7k | 36 | about \$42 | 30% |
| C2 (big and mid-size) | 49 | 132,537 | about \$6.2M | 397 | about \$206 | 72% |

(*clustering.py → "[Set B] Using k=3" and "[Set C] Using k=3", raw profiles*). The high-volume cluster is the same five specialties in both sets: Family, Family Medicine, Internal Medicine, Nurse Practitioner and Physician Assistant.

What this shows:

* **At k=3 the structure is a plain size split:** tiny, big and mid-size, and a handful of very high-volume specialties. The silhouette is best here because this is the coarsest structure, not because it is the most informative one. The k=5 version of B (section above) had more detail (a middle level and Internal Medicine alone) at a lower silhouette (0.449)
* **Internal Medicine is not alone anymore.** It only gets its own cluster when k is at least 4 or 5 (set B has a one-specialty cluster from k=4, and at k=5 it is Internal Medicine)
* **B and C are almost the same partition at k=3** (ARI 0.818, *"Agreement between the versions"*). Only 6 specialties differ (*"Set B vs set C"*): five tiny ones in B (Community Health, Dental Hygienist, Neonatal, Neuromusculoskeletal Medicine & Sports Medicine, Oncology) are pulled into the larger group in C by their cash share, and Women's Health goes the other way. So the cash share barely matters once k is small
* **Agreement with A (k=5):** ARI 0.446 with B and 0.520 with C. A's cluster 1 (52 tiny specialties) lands entirely in the tiny cluster of both; A's clusters 2 and 4 (6 specialties) land in the big group; A's cluster 3 goes to the front-line cluster except for the Certified Registered Nurse Anesthetist; A's catch-all cluster 0 splits 38 big and 19 tiny in B, and 42 big and 15 tiny in C
* **Closer to node2vec:** the ARI with the node2vec clusters (k=5) rises to 0.103 for B and 0.155 for C (from 0.050 and 0.074 at k=5), against 0.061 for A (*clustering.py → "ARI with node2vec clusters"*). The front-line group is separated cleanly at k=3, and that is the one place where the payment-profile view and the payer view agree. Agreement is still low

**Which to present:** k=3 is the statistically best and k=5 is the more detailed one, so the report should show both and say that the best silhouette went to the simplest structure.

About the files: `clustering.py` now saves both versions of every set in `specialty_clusters_all_versions.csv`: `cluster_A`, `cluster_B` and `cluster_C` at k=5 (the fair comparison, used by sections 6 and 7) and `cluster_A_best`, `cluster_B_best` and `cluster_C_best` at the best k of each set (the highest silhouette between k=3 and k=8, which is k=5 for A and k=3 for B and C). `embedding.py` uses only the k=5 columns, and `characterize.py` also describes the best-k sets whenever they differ from the k=5 ones.

### What stayed the same and what changed across A, B and C

The agreement between the sets is moderate: ARI A–B 0.424, A–C 0.432, B–C 0.402 (*clustering.py → "Agreement between the versions"*).

Stable across all three:

* The small in-kind group. 50 of the 52 specialties of A's cluster 1 land in B's tiny cluster, and 43 of them land in C's tiny in-kind cluster (*"Set A vs set B" and "Set A vs set C" tables*)
* Internal Medicine is singled out, alone in both B and C (at k=5; at k=3 it joins the front-line group, see below)
* The front-line group (Family, Family Medicine, Nurse Practitioner, Physician Assistant) always stays together

What changed:

* A's catch-all cluster 0 (57 specialties) splits into three parts in B (12, 19 and 25 specialties) and three in C (21, 19 and 17)
* Medical Genetics and Ophthalmology only form their own cluster in A, where the rare payment forms are used. In B and C they join ordinary groups, which confirms that their cluster came from the rare forms

**Interpretation for the report:** the payment-form columns were responsible for the odd clusters (the isolated pair and the isolated trio), but the main structure, small versus middle versus big versus high-volume, survives without them. Dropping the rare forms gives a cleaner and more explainable picture, while using only the cash share (set C) adds one useful split without bringing the oddballs back. Section 7 adds recipient type, concentration and top companies to this reading, for k=5 and for k=3.

### Open questions

* k=5 was fixed for fairness. B and C both prefer k=3 by silhouette, and k=3 is covered above. k=4 is still untested (set B already has a one-specialty cluster at k=4).
* The agreement of A, B and C with node2vec is low (ARI 0.061, 0.050 and 0.074 at k=5), see section 6.

---

## 5. `anomaly.py`

The script is unchanged (anomaly detection is not the focus of this version), we only reran it on the data without hospitals. The result is very stable.

| Indicator | Old | New |
|---|---|---|
| 1. Recipient far above own specialty (z > 3) | 9,939 of 1,188,888 (0.84%) | 9,934 of 1,187,616 (0.84%) |
| 2. Very frequent payments (cutoff) | 4,705 of 4,616,279 (71 payments) | 4,672 of 4,605,649 (71 payments) |
| 3. Large company-specialty pair (z > 3) | 65 of 26,506 | 64 of 25,960 |
| 4. Concentrated specialty (Gini cutoff) | 8 of 75 (0.932) | 8 of 74 (0.931) |
| 5. Dominant company (at least 50%) | 19 of 26,752 | 19 of 26,206 |

(*anomaly.py → the "Possible red flags" and "Rule" lines of each indicator*). The top 10 lists of indicators 1, 3 and 5 are identical to the old ones: the Dentist recipient 1013205 with \$91.1M and z = 9.64 is still first, AbbVie and Neuroscience still first in indicator 3, and AbbVie and Chronic Care (96.5%) and CSL Plasma and Independent Medical Examiner (96.1%) still lead indicator 5.

The few differences are all hospital-related or borderline:

* Indicator 2: the two KLS-Martin payments to teaching hospitals (862 and 597 payments, old top 2) are gone. The top is now AbbVie (507 payments), Intuitive Surgical (464) and so on, and two cases enter the top 10: Sirtex Medical (383) and CSL Plasma (382).
* Indicator 4: "Teaching Hospital" (Gini 0.946, old flagged list) is gone, and Pediatrics enters at the bottom of the list (Gini 0.9316, just above the 0.931 cutoff, top recipient only 6.9%). Eligible specialties dropped from 75 to 74 (*"Specialty with high concentration"*).

**Reading for the report:** the red flags are not an artefact of the hospitals. Removing them only removes the hospital cases, and the concentrated specialties (Dentist 0.959, with one recipient holding 52.2%; Independent Medical Examiner 0.958, with one recipient holding 96.1%) stay exactly the same. Those two are still the same payment seen from two indicators (4 and 5).

## 6. `embedding.py`

### What it does and why

This is the new step. It takes the same company-specialty network as `network.py` (1,927 nodes, 26,263 edges, edges weighted by log amount) and runs node2vec on it: a walker wanders over the graph, and the walks are turned into 64 numbers per node so that nodes with similar neighbors get similar numbers. Settings: 64 dimensions, walks of 30 steps, 100 walks per node, neutral walks (p = q = 1), seed 42, and a second training with seed 7 to check stability.

The clustering step describes a specialty by what its payments look like (size, number of payments, form). node2vec describes it by who pays it. So it is a third view, and the interesting question is whether the two views agree.

### Do the views agree? Mostly no

K-means with k=5 on the node2vec numbers gives clusters of 6, 1, 31, 6 and 77 specialties with a silhouette of only 0.140 (*embedding.py → "node2vec K-means (k=5) on specialties"*). Agreement with our three clusterings is low:

| Compared with | ARI | NMI |
|---|---|---|
| Set A (original 10 features) | 0.061 | 0.177 |
| Set B (4 numeric features) | 0.050 | 0.273 |
| Set C (4 numeric + cash share) | 0.074 | 0.258 |
| Louvain communities (all nodes, k=6) | 0.213 | 0.449 |

(*embedding.py → "Agreement"*). The comparison with Louvain is clearly higher, which makes sense: both of those are built from the same network, while A, B and C are built from payment sizes and forms. Taking the payment form out (sets B and C) did not bring the clustering closer to node2vec. For set A we also have an old value: node2vec was added to the old project after grading, and the old clustering agreed with it at ARI 0.174 (*old clustering.py → "ARI with node2vec clusters", "old 10-feature"*), against 0.061 now. So removing the hospitals made the original clustering and node2vec drift apart.

The cross tables show why (*"Set A / B / C (rows) vs node2vec (columns)"*): every big or high-volume specialty ends up in the same node2vec cluster, the one with 77 specialties.

* Set B: all 24 big specialties, all 5 high-volume specialties and Internal Medicine are in that cluster
* Set C: all 24 high-volume specialties, Internal Medicine and 22 of the 23 big-ticket specialties
* Set A: all specialties of its clusters 2, 3 and 4

In other words, the specialties that get the most money are paid by almost the same large group of companies, so node2vec cannot tell them apart. It separates the small specialties, where the list of paying companies is short and specific.

### What the node2vec clusters are (k=5)

The tightness numbers come from *"For each cluster: mean cosine similarity inside the cluster vs to the other specialties"* (within / to others):

* Cluster 0 (6 specialties, 0.703 / 0.122): the dental support family: Advanced Practice Dental Therapist, Dental Assistant, Dental Hygienist, Dental Laboratory Technician, Dental Therapist, Denturist. The Dentist itself is not in it
* Cluster 3 (6 specialties, 0.721 / 0.151): the psychiatric nursing family: Psychiatric/Mental Health Adult, Child & Adolescent, Child & Family, Community, Geropsychiatric, plus School
* Cluster 2 (31 specialties, 0.468 / 0.138): nursing and inpatient or allied care, for example Registered Nurse, Hospice, Home Health, Infusion Therapy, Case Management, Obstetric Inpatient, Nephrology, Gastroenterology, Wound Care
* Cluster 1 (1 specialty): Clinical Pharmacology alone
* Cluster 4 (77 specialties, 0.207 / 0.144): everything else, including Internal Medicine, Dentist, Orthopaedic Surgery and all the large physician specialties. It is loose (gap 0.063), so it is a catch-all

So node2vec finds families of related specialties (dental support, psychiatric nursing, nursing and inpatient care) that the payment-profile clustering only sees through size. The same size-based clusters, on the other hand, are not groups in the embedding: the silhouette of the sets A, B and C labels inside the embedding is -0.007, 0.003 and 0.021, compared with 0.137 for node2vec's own clusters (*"How well the colors form separate groups"*).

### The one place where the views agree

The high-volume front-line group is tight in the embedding too: Set A cluster 3 (Family, Family Medicine, Internal Medicine, Nurse Practitioner, Physician Assistant and Certified Registered Nurse Anesthetist) has within-similarity 0.544 against 0.208 to the rest, Set B cluster 3 (without Internal Medicine) 0.577 against 0.210, and Set C cluster 2 (24 specialties) 0.397 against 0.169. Both views see this group as one. In every other cluster of A, B and C the gap is small (0.012 to 0.113).

### The three focus specialties

(*embedding.py → "Closest specialties to ..."*; cosine similarity in brackets)

* **Internal Medicine:** Family (0.473), Pediatrics (0.455), Family Medicine (0.429), Nurse Practitioner (0.419), Hospitalist (0.411). Sets B and C isolate Internal Medicine because of its size (3.9M payments), but node2vec places it right next to the front-line group, which suggests it is paid by much the same companies
* **Dentist:** Dental Laboratory Technician (0.506), Oral & Maxillofacial Surgery (0.489), Denturist (0.485), Dental Hygienist (0.479), Dental Assistant (0.465): the dental family
* **Independent Medical Examiner:** Reproductive Endocrinology/Infertility (0.577), Phlebology (0.449), Neonatal Intensive Care (0.440), Community Health/Public Health (0.426), Cardiac Rehabilitation (0.417). A set of small, unrelated specialties. Our reading is that it looks like them because it has only a few payers, but we have not checked this

### Is the embedding meaningful?

* Specialties that are close in the embedding share many more paying companies than random ones: 32.6% of paying companies on average for the 5 nearest neighbors against 11.0% for random pairs (*"Share of paying companies two specialties have in common"*)
* The 2D map is reasonably faithful (trustworthiness 0.804 for the specialties and 0.952 for all nodes)
* Two training runs with different seeds give similar clusters: ARI 0.803 for specialties at k=5 and 0.787 for all nodes at k=6 (*"Stability of the other clusterings"*)

### Experiment with k

(*embedding.py → "node2vec K-means on specialties for different k"*)

| k | Silhouette | Smallest cluster | Stability | ARI with A | with B | with C |
|---|---|---|---|---|---|---|
| 3 | 0.112 | 27 | 0.412 | 0.256 | 0.139 | 0.173 |
| 4 | 0.139 | 6 | 0.653 | 0.139 | 0.132 | 0.154 |
| 5 | 0.140 | 1 | 0.803 | 0.061 | 0.050 | 0.074 |
| 6 | 0.109 | 6 | 0.552 | 0.155 | 0.199 | 0.240 |
| 7 | 0.116 | 6 | 0.518 | 0.128 | 0.089 | 0.161 |
| 8 | 0.159 | 1 | 0.601 | 0.086 | 0.039 | 0.095 |

What changes: the agreement with A, B and C never goes above 0.26 for any k, and it does not rise steadily with k. The best values are at k=3 for A (0.256) and at k=6 for B (0.199) and C (0.240). The most stable k (5, stability 0.803) is also the one with the lowest agreement and a one-specialty cluster. What stays constant: all silhouettes are low (0.109 to 0.159), so no k gives clearly separate groups in the embedding. We read this as the node2vec space having a few tight small families (dental, psychiatric nursing, nursing) around a big diffuse core.

### All nodes and the Louvain communities

The embedding of companies and specialties together agrees with Louvain more than the specialties agree with K-means (ARI 0.213, NMI 0.449). The silhouette inside the embedding is 0.135 for Louvain communities and 0.142 for node2vec's own k=6 clusters, so Louvain is almost as separable as the embedding's own clusters. Specialties sit next to other specialties more than chance: only 45% of a specialty's 5 nearest nodes are companies, while companies are 94% of all other nodes (*"Share of a specialty's 5 nearest nodes that are companies"*).

The per-community silhouette (*"Per Louvain community"*), matched to the communities of section 3 by their sizes:

| Community (theme) | Nodes | Specialties | Mean silhouette |
|---|---|---|---|
| 1 (dental) | 140 | 9 | **0.476** |
| 4 (surgical devices, Physician Assistant, Orthopaedic and Neurological Surgery) | 478 | 10 | 0.238 |
| 5 (General Practice, Ophthalmology, Otolaryngology, Dermatology) | 185 | 7 | 0.100 |
| 2 (Internal Medicine, Family Medicine, Pediatrics, Psychiatry & Neurology) | 442 | 10 | 0.060 |
| 3 (big pharma and primary care) | 358 | 77 | 0.052 |
| 0 (Surgery, Radiology, OB-GYN, Urology) | 324 | 8 | 0.047 |

The dental community is the one clean island in both network views: Louvain finds it, and node2vec's cluster 0 contains the dental support specialties. The community with 77 specialties (big pharma and primary care) is the diffuse one, as it was in the modularity analysis (0.168). Node2vec's big cluster also has 77 specialties, but it is not the same set: only 42 of its specialties are in that Louvain community, the other 35 are spread over the other five (*characterize.py → "node2vec K-means", cluster 4*).

### Figures

![node2vec map of the specialties, colored by sets A, B, C and node2vec](visualizations/embedding/embedding_specialties_map.png)

The four panels are the same points, colored by A, B, C and node2vec. Their silhouettes in the 2D map are -0.173, -0.156, -0.195 and 0.224 (*"How well the colors form separate groups"*): the colors of A, B and C are mixed, while node2vec's colors form blobs, as expected since it clusters in that space.

![node2vec map of all nodes, colored by Louvain community](visualizations/embedding/embedding_all_nodes_map.png)

Louvain communities have a silhouette of 0.149 in this 2D map, so there is some visible grouping, but it is weak.

### Interpretation for the report

The payment profile and the payer network describe different things. Specialties with similar sizes and payment forms are not paid by the same companies, and specialties paid by the same companies (dental, psychiatric nursing) do not have the same size. The only point where they meet is the high-volume front-line group. This also explains why removing the payment-form columns in section 4 did not move the clustering toward node2vec.

## 7. `characterize.py`

### What it does

For each clustering (set A, set B, set C and the node2vec clusters) the script prints the **median** of many metrics per cluster, taken from the earlier steps: size and number of payments, number of paying companies, Gini and top-recipient shares (like `stats.py`), recipient type, payment nature and form, network degree (like `network.py`), the Louvain communities of the cluster's specialties, and the companies that pay the cluster most. It also describes the node2vec clusters of all nodes. Medians are used because a few huge specialties would drag the means; this is why the numbers here are smaller than the cluster means in section 4 (for example A's cluster 0 has a mean of 97,566 payments in `clustering.py` but a median of 14,988 here).

### Three things explain the clusters, in every version

**1. Size.** This is what section 4 already showed: the clusters run from tiny specialties (median 34 to 65 payments, 8 to 12 paying companies, about \$2k to \$3k) up to Internal Medicine (3.9M payments, 1,123 companies, \$606.5M). (*characterize.py → every "Median of each metric" table*)

**2. Recipient type.** This is new. The clusters of every version split into a physician side and a practitioner side, judged by the median specialty's share of money from each type:

| Version | Physician side | Practitioner side |
|---|---|---|
| Set A | 0 (57), 2 (4), 4 (2) | 1 (52), 3 (6) |
| Set B | 1 (24), 2 (1), 4 (29) | 0 (62), 3 (5) |
| Set C | 1 (23), 4 (1) | 0 (30), 3 (43); cluster 2 (24) is mixed, 52% practitioner and 48% physician |
| node2vec | 0 (6), 1 (1), 4 (77) | 2 (31), 3 (6) |

(Cluster sizes in brackets; *characterize.py → rows "type: Physician" and "type: Non-Physician Practitioner"*. The type is a median, so a few specialties in a cluster can be on the other side.) This ties back to the statistics: physicians receive 91.2% of all money and practitioners only 8.8% (*stats.py → "By recipient type"*), so the practitioner-side clusters are also the low-money ones.

**3. Who pays.** The top companies of a cluster say a lot. The tiny practitioner-side clusters are dominated by one pharma company: AbbVie holds 28.1% of the money in A's cluster 1, 42.8% in B's cluster 0 and 31.6% in C's cluster 3. The big physician-side clusters are led by device companies (Stryker, Arthrex, DePuy Synthes: 6.7%, 6.3% and 6.2% in A's cluster 0; 7.4%, 6.4% and 6.3% in B's cluster 1; 9.2%, 8.5% and 8.3% in C's cluster 1). (*characterize.py → "top companies (share of the cluster's money)"*)

### Set A, the original 10 features

| Cluster | Specialties | Payments | Companies | Total (\$M) | Side | Gini | Top 10% of recipients get | Top company (share of cluster money) |
|---|---|---|---|---|---|---|---|---|
| 0 | 57 | 14,988 | 281 | 2.18 | physician | 0.874 | 83.2% | Stryker (6.7%) |
| 1 | 52 | 58 | 10 | 0.002 | practitioner | 0.576 | 54.2% | AbbVie (28.1%) |
| 2 | 4 | 153,316 | 520 | 47.0 | physician | 0.903 | 87.2% | Medtronic (17.7%) |
| 3 | 6 | 1,316,839 | 827 | 57.4 | practitioner | 0.799 | 70.9% | AbbVie (7.1%) |
| 4 | 2 | 118,436 | 288 | 38.1 | physician | 0.916 | 88.2% | RxSight (14.0%) |

(medians; *characterize.py → "SET A"*)

* **Cluster 0, the catch-all (57):** physician-side mid-size to large specialties, paid in a mix of meals (22% of money) and fees (16% consulting, 16% compensation for services), 78% cash. Largest: Orthopaedic Surgery, Psychiatry & Neurology, Dentist, Dermatology, Surgery. Its specialties are spread over all six Louvain communities (28 of 57 in community 3), which fits with it being a mixed bag
* **Cluster 1, tiny and fed by big pharma (52):** a median specialty has 11 recipients and 10 paying companies, its money is 100% food and beverage and 91% in kind, and 46 of the 52 specialties are in Louvain community 3 (big pharma and primary care). Largest: Advanced Practice Midwife, Neuroscience, Chronic Care, Anesthesiologist Assistant, Registered Nurse
* **Cluster 2 (4: Neurological Surgery, Pediatrics, Urology, Otolaryngology):** physician-side, \$47M, money mostly from fees (30% consulting, 24% compensation), device-company led (Medtronic 17.7%, Globus Medical 5.5%, Stryker 5.0%)
* **Cluster 3, the high-volume group (6):** 1.3M payments, 827 companies, 91,161 recipients, and the least concentrated of the big clusters (Gini 0.799, top recipient holds 1.4%). Pharma-led (AbbVie 7.1%, AstraZeneca 5.0%, Amgen 4.0%). Largest: Internal Medicine, Physician Assistant, Family, Family Medicine, Nurse Practitioner
* **Cluster 4 (2: Ophthalmology, Medical Genetics):** the highest mean payment of set A (\$802), fees (38% consulting, 34% compensation), 15% of the money in rare payment forms, and led by eye-care companies (RxSight 14.0%, Alcon Vision 11.8%, Alcon Research 8.7%). Really an ophthalmology cluster

![Cluster profile heatmap of set A](visualizations/clustering/cluster_profile_heatmap.png)

### Set B, the 4 numeric features

| Cluster | Specialties | Payments | Companies | Total (\$M) | Side | Gini | Top 10% of recipients get | Top company (share of cluster money) |
|---|---|---|---|---|---|---|---|---|
| 0 | 62 | 34 | 8 | 0.002 | practitioner | 0.556 | 54.7% | AbbVie (42.8%) |
| 4 | 29 | 4,827 | 182 | 0.79 | physician | 0.869 | 82.4% | AbbVie (8.7%) |
| 1 | 24 | 159,673 | 581 | 33.1 | physician | 0.895 | 86.7% | Stryker (7.4%) |
| 3 | 5 | 1,215,496 | 822 | 59.0 | practitioner | 0.802 | 72.5% | AbbVie (12.1%) |
| 2 | 1 | 3,883,434 | 1,123 | 606.5 | physician | 0.913 | 88.6% | AstraZeneca (5.2%) |

(medians; *characterize.py → "SET B"*)

* **Cluster 0, tiny (62):** 8.5 recipients and 8 companies for a median specialty, 99.6% food and beverage, 50 of the 62 in Louvain community 3. Largest: Neuroscience, Chronic Care, Anesthesiologist Assistant, Registered Nurse, Family Health
* **Cluster 4, middle (29):** \$0.79M, 967 recipients, 71% cash, pharma-led (AbbVie 8.7%, AstraZeneca 7.4%, Bausch & Lomb 6.1%), 21 of 29 in Louvain community 3. Largest: Optometrist, Allergy & Immunology, Psychiatric/Mental Health, Pain Medicine, Colon & Rectal Surgery
* **Cluster 1, big (24):** \$33.1M, 13,536 recipients, fees are 47% of the money (25% consulting, 22% compensation), device-led, and the specialties are spread over all six Louvain communities. Largest: Orthopaedic Surgery, Dentist, Dermatology, Surgery, Neurological Surgery
* **Cluster 3, high-volume (5):** 78,691 recipients, top recipient holds only 2.7%, 55% of the money is meals. Largest: Psychiatry & Neurology, Physician Assistant, Family, Family Medicine, Nurse Practitioner
* **Cluster 2 (Internal Medicine):** 181,582 recipients, the most payments per recipient (21.4), a third of its money is compensation for services (35.6%) plus 27% consulting, and the top company holds only 5.2%

### Set C, the 4 numeric features plus the cash share

| Cluster | Specialties | Payments | Companies | Total (\$M) | Side | Gini | Top 10% of recipients get | Top company (share of cluster money) |
|---|---|---|---|---|---|---|---|---|
| 3 | 43 | 65 | 10 | 0.002 | practitioner | 0.580 | 54.7% | AbbVie (31.6%) |
| 0 | 30 | 53 | 12 | 0.003 | practitioner | 0.645 | 66.7% | AbbVie (5.2%) |
| 1 | 23 | 42,854 | 352 | 14.0 | physician | 0.904 | 88.7% | Stryker (9.2%) |
| 2 | 24 | 251,982 | 609 | 26.1 | mixed | 0.824 | 75.4% | AbbVie (10.0%) |
| 4 | 1 | 3,883,434 | 1,123 | 606.5 | physician | 0.913 | 88.6% | AstraZeneca (5.2%) |

(medians; *characterize.py → "SET C"*)

* **Cluster 3, tiny and in kind (43):** cash is only 6% and meals are 100% of the money, 39 of the 43 in Louvain community 3
* **Cluster 0, tiny and cash-leaning (30):** 67% cash, no company stands out (AbbVie 5.2%), 21 in Louvain community 3 and 7 in the dental community 1 (the dental support specialties)
* **Cluster 1, big-ticket (23):** \$351 per payment (the highest in set C), 80% cash, 30% of the money from consulting, physician-side, led by device companies (Stryker 9.2%, Arthrex 8.5%, DePuy Synthes 8.3%)
* **Cluster 2, high-volume (24):** \$70.5 per payment, 22,020 recipients, half practitioners and half physicians, 41% meals, led by AbbVie (10.0%), Intuitive Surgical (4.7%) and Medtronic (3.4%)

So set C's extra split has a meaning beyond size: the big specialties separate into a device-company world (cluster 1: few, large, cash payments) and a pharma-and-meals world (cluster 2: many, smaller payments).

### Sets B and C at their best k (k=3)

The script also describes the k=3 versions (*characterize.py → "SET B at its best k" and "SET C at its best k"*). Set A is not repeated, because its best k is 5 as well.

| Cluster | Specialties | Payments | Companies | Total (\$M) | Side | Gini | Top 10% of recipients get | Top company (share of cluster money) |
|---|---|---|---|---|---|---|---|---|
| B0, big and mid-size | 45 | 70,166 | 439 | 14.0 | physician | 0.891 | 84.8% | Stryker (6.3%) |
| B1, front-line high volume | 5 | 1,418,181 | 831 | 59.0 | practitioner | 0.802 | 72.5% | AbbVie (7.1%) |
| B2, tiny | 71 | 51 | 10 | 0.002 | practitioner | 0.584 | 56.8% | AbbVie (18.4%) |
| C0, front-line high volume | 5 | 1,418,181 | 831 | 59.0 | practitioner | 0.802 | 72.5% | AbbVie (7.1%) |
| C1, tiny | 67 | 37 | 8 | 0.002 | practitioner | 0.572 | 55.3% | AbbVie (21.0%) |
| C2, big and mid-size | 49 | 67,906 | 434 | 8.6 | physician | 0.891 | 85.4% | Stryker (6.3%) |

(medians). The three-way split lines up with the three things above: size, recipient type and payers.

* **Big and mid-size (B0 and C2):** the physician side, a median of 7,631 recipients in B0, mean payment of about \$195 (B0) and \$171 (C2), 73% to 74% cash, and the money comes from fees (24.7% consulting and 22.5% compensation for services in B0). Led by device companies (Stryker 6.3%, Arthrex 5.4%, DePuy Synthes 5.3%), and the specialties are spread over all six Louvain communities (17, 7, 7, 7, 5 and 2 in B0)
* **Front-line high volume (B1 and C0, the same 5 specialties):** Internal Medicine, Physician Assistant, Family, Family Medicine and Nurse Practitioner. 831 companies, 103,631 recipients, the cluster where the top recipient holds the least (0.7% of the money), 18.0 payments per recipient, and 55% of the money is meals. Pharma-led (AbbVie 7.1%, AstraZeneca 5.0%, Amgen 4.0%)
* **Tiny (B2 and C1):** a median of 10 recipients and 8 to 10 paying companies, 96% to 98% of the money is meals, 17% to 22% cash, and the top recipient holds 38% of the money. AbbVie pays 18.4% (B2) and 21.0% (C1) of the cluster's money, and 58 of the 71 (B2) and 55 of the 67 (C1) specialties are in Louvain community 3. The AbbVie share is lower than in the k=5 tiny clusters (28.1%, 42.8% and 31.6%) because the k=3 tiny cluster is bigger and more mixed

The Gini falls step by step from the big cluster to the tiny one (0.891, 0.802, 0.584 in B), which is the same ladder as in the k=5 version. So the main message of the characterization does not depend on k: the clusters are size, recipient type and payers, and the k=3 version simply gives the coarsest cut of it.

### The node2vec clusters (k=5)

| Cluster | Specialties | Payments | Companies | Total (\$M) | Side | Gini | Top company (share of cluster money) |
|---|---|---|---|---|---|---|---|
| 0 | 6 | 15 | 4.5 | 0.001 | physician | 0.420 | Ultradent Products (59.0%) |
| 1 | 1 | 31 | 15 | 0.055 | physician | 0.819 | Alkermes (38.5%) |
| 2 | 31 | 20 | 6 | 0.001 | practitioner | 0.506 | AstraZeneca (13.1%) |
| 3 | 6 | 425.5 | 31 | 0.013 | practitioner | 0.669 | Otsuka America (40.2%) |
| 4 | 77 | 16,258 | 291 | 2.81 | physician | 0.854 | AbbVie (5.5%) |

(medians; *characterize.py → "node2vec K-means (embedding.py, k=5)"*)

The thing that sets these clusters apart from A, B and C is that the small ones are **defined by their payers**:

* **Cluster 0, dental support (6):** Ultradent Products pays 59.0% of the cluster's money, Air Techniques 15.4%, Zest Holdings 8.7%; all six specialties are in Louvain community 1 (dental)
* **Cluster 3, psychiatric nursing (6):** Otsuka America pays 40.2%, AbbVie 11.8%, Axsome Therapeutics 11.5%; all six are in Louvain community 3
* **Cluster 1, Clinical Pharmacology (1):** Alkermes (38.5%) and Eli Lilly and Company (33.5%) pay 72% of it, and 80.6% of its money is consulting fees
* **Cluster 2, nursing and allied care (31):** meals are 100% of the median specialty's money, 90% in kind, 29 of the 31 in Louvain community 3; led by AstraZeneca (13.1%), Merck (11.0%), Tandem Diabetes Care (7.3%)
* **Cluster 4, the big blob (77):** no company above 5.5% (AbbVie 5.5%, Stryker 4.4%, Medtronic 4.2%), and the specialties come from all over the network: 42 in Louvain community 3, 9 in community 2, 9 in community 4, 7 in community 0, 7 in community 5 and 3 in community 1

This is the same finding as in section 6, now in terms of companies: node2vec groups specialties that share their few payers, and cannot separate the large specialties, which are paid by a broad crowd of companies.

### node2vec clusters of all nodes (k=6)

When companies and specialties are clustered together, the embedding picks out the small neighborhoods of the network and leaves the big core in one piece (*characterize.py → "node2vec clusters of ALL nodes"*):

| Cluster | Companies | Specialties | Median company degree | Louvain home | Top specialties | Example companies |
|---|---|---|---|---|---|---|
| 0 | 126 | 8 | 2 | community 1 (128 of 134 nodes), dental | Dentist, Oral & Maxillofacial Surgery, Dental Hygienist, Denturist | Envista, Straumann, Zest Holdings |
| 1 | 77 | 2 | 2 | community 5 (70 of 79) | Ophthalmology, Optometrist | RxSight, Sight Sciences, Tarsus |
| 2 | 115 | 3 | 3 | community 0 (101 of 118) | Obstetrics & Gynecology, Urology, College Health | LSI Solutions, Bluewind Medical, Olympus |
| 4 | 218 | 1 | 2 | community 2 (191 of 219) | Internal Medicine | Instrumentation Laboratory, Kaneka Medical, Roche Diagnostics |
| 5 | 310 | 3 | 3 | community 4 (303 of 313) | Orthopaedic Surgery, Neurological Surgery, Podiatrist | Pinnacle, 4WEB, Centinel Spine, DePuy Synthes |
| 3 | 960 | 104 | 21 | spread: 3 (351), 2 (232), 0 (191), 4 (173), 5 (106), 1 (11) | Physician Assistant, Surgery, Family, Nurse Practitioner, Family Medicine | AbbVie, AstraZeneca, Abbott, Lilly, Merck |

Five of the six clusters sit almost entirely inside one Louvain community (the small ones), while cluster 3 swallows most of the big pharma core: 960 companies and 104 specialties, with a median company degree of 21 against 2 to 3 elsewhere. This is why the ARI with Louvain is only 0.213 (section 6): the two methods agree on the small neighborhoods and disagree on how to cut the core. In this view the Dentist sits with the dental cluster, which the specialty-only clustering did not do. Internal Medicine forms its own cluster together with 218 companies that pay a median of only 2 specialties, which fits it being the largest hub (degree 1,123).

### What the characterization says in one place

* The clusters are about **size, recipient type and who pays**. Payment form comes second, and it mostly follows size
* The money sits in the physician-side clusters, where the top 10% of recipients get 82% to 89% of the cluster's money (A, B and C), very close to the overall figure of 90.3% in `stats.py`
* The tiny practitioner-side specialties have a much lower Gini (0.556 to 0.645) but a top recipient with 33% to 41% of the money. That is not a sign of concentration, it is because a median tiny specialty has only 8 to 14 recipients. It is also the reason behind the minimum of 30 recipients per specialty in the anomaly indicators
* The same three things explain the k=3 versions of B and C, so the conclusions do not depend on the choice of k
* **Consistent with the anomaly step:** Chronic Care and Neuroscience, which are among the largest specialties of the tiny clusters (A's cluster 1, B's cluster 0, C's cluster 3), are the pairs where AbbVie holds 96.5% and 82.0% of the specialty total in indicator 5
* **Consistent with the network step:** AbbVie and the big pharma community are all over the tiny specialties (46 of 52, 50 of 62 and 39 of 43 specialties in Louvain community 3), and the hub structure explains why the big specialties look alike to node2vec

---

## What changed and what did not

**Changed:**

* The concentration numbers (Gini 0.9421 → 0.9287, top 1% share 72.6% → 66.8%), and with them the whole picture of what happens with the 20% of the money that went to hospitals
* The size and shape of the original K-means clusters (silhouette at k=5 0.352 → 0.420, sizes 32, 51, 1, 3, 35 → 57, 52, 4, 6, 2, Internal Medicine no longer alone)
* The hospital cases disappear from the anomaly lists (KLS-Martin, "Teaching Hospital" as a concentrated specialty)

**Did not change:**

* The network: modularity 0.169 → 0.168, the same hubs, the same six community themes, identical specialty rankings
* The anomaly flags: same counts within a few cases and the same top cases (the \$91.1M Dentist recipient, AbbVie in Neuroscience and Chronic Care, one CSL Plasma payment making up 96.1% of Independent Medical Examiner)
* The main structure of the clustering when the payment-form columns are dropped: tiny, middle, big, high-volume and Internal Medicine, with the tiny in-kind group present in all versions
* The big picture: the money sits in very few hands, in the physician-side specialties

**New in this version:**

* The payment-form columns created the odd clusters and only that (Medical Genetics and Ophthalmology, and the Internal Medicine singleton in the old version)
* node2vec agrees only weakly with the payment-profile clusterings (ARI 0.05 to 0.07 at k=5) and better with Louvain (0.213). It finds tight families of related specialties (dental support, psychiatric nursing) that are defined by a few shared payers, and it cannot separate the specialties with the most money
* The clusters are explained by size, recipient type and who pays, more than by payment form

**Left for later:**

* Heatmaps for the cluster profiles of sets B and C (`clustering.py` draws one only for set A, they are marked in section 4)
* Clusterings with k=4 for sets B and C (k=3 is done)
* A small analysis of the separate teaching hospital dataset (the KLS-Martin pattern is a good first question)