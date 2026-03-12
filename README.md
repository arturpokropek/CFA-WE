# Confirmatory Factor Analysis with Word Embeddings (CFA-WE)

Replication materials for:

**Pokropek, A. (2026). From Keyword-Based Text Measures to Latent Variables: Confirmatory Factor Analysis with Word Embeddings.** *EPJ Data Science*.

## Method in Brief

CFA-WE applies classical Confirmatory Factor Analysis to text data via word embeddings. The key idea: instead of survey items, **words serve as indicators** of latent constructs, and the input correlation matrix comes from embedding similarities rather than respondent scores.

### Pipeline

```
 Text Corpus          Word Embeddings         Similarity Matrix           CFA Model
┌─────────────┐      ┌───────────────┐       ┌─────────────────┐      ┌──────────────┐
│ "war threat │      │ war   → [.12  │       │     w1  w2  w3  │      │              │
│  nuclear..."│─────>│         -.34  │──────>│ w1  1  .68 .54  │─────>│  F1 ──> w1   │
│ "economy    │ W2V  │          .07] │ mean- │ w2 .68  1  .47  │ CFA  │  F1 ──> w2   │
│  inflation" │      │ threat→ [.08  │ center│ w3 .54 .47  1   │      │  F1 ──> w3   │
│  ...        │      │         -.29  │ cosine│                 │      │              │
└─────────────┘      │          .11] │       └─────────────────┘      └──────────────┘
                     └───────────────┘
```

**Step 1. Train Word2Vec** on the text corpus to obtain dense vector representations of words.

**Step 2. Mean-center** each word vector (subtract its mean across dimensions), then compute **cosine similarities** between all pairs of target words. This produces a correlation-like matrix that can serve as input to CFA.

**Step 3. Fit CFA** using the similarity matrix as the sample covariance matrix, with theoretically motivated words as indicators of latent factors. Standard fit indices (CFI, TLI, RMSEA, SRMR) and reliability measures (alpha, omega) apply.

### Why mean-centering?

Raw cosine similarity between word embeddings tends to be uniformly positive. Mean-centering the vectors removes this positive bias, producing a matrix with properties closer to a correlation matrix -- including negative values and a wider range -- making it suitable for factor analysis.

## Repository Structure

```
CFA-WE/
├── code/
│   ├── 01_train_embeddings.m        # MATLAB: Train Word2Vec embeddings
│   ├── 02_compute_similarities.m    # MATLAB: Compute mean-centered cosine similarities
│   ├── 03_cfa_analysis.R            # R: All CFA analyses (Tables 2-5, Figures)
│   ├── 04_verify_embeddings.R       # R: Verify embeddings reproduce correlations
│   ├── 05_full_pipeline.R           # R: Full CFA-WE pipeline (text -> CFA)
│   └── 06_generate_example_data.R   # R: Generate synthetic test data
├── data/
│   ├── correlation_matrices/        # Cosine similarity matrices (20x20) per week
│   ├── means_and_sd/                # Word frequency means and SDs per week
│   ├── survey/df_reduced.rds        # Survey data (war anxiety, 5 waves)
│   ├── embeddings/                  # Word2Vec vectors for 20 target words (~230 KB)
│   ├── best_fits/                   # Best-fitting 4-indicator combinations
│   └── polish.stopwords.txt
├── figures/                         # Figures from the paper
├── results/                         # Pre-computed simulation results (.RData)
└── README.md
```

## Data Description

### Correlation Matrices (`data/correlation_matrices/`)

Mean-centered cosine similarity matrices (20 x 20) computed from Word2Vec embeddings. Each matrix contains pairwise similarities between 20 Polish words:

| # | Polish | English | Domain |
|---|--------|---------|--------|
| 1 | wojna | war | Military |
| 2 | nato | NATO | Military |
| 3 | sojusz | alliance | Military |
| 4 | nuklearny | nuclear | Military |
| 5 | konflikt | conflict | Military |
| 6 | agresja | aggression | Military |
| 7 | zagrożenie | threat | Military |
| 8 | militarny | military | Military |
| 9 | interwencja | intervention | Military |
| 10 | gospodarczy | economic (adj.) | Economic |
| 11 | kryzys | crisis | Economic |
| 12 | konsekwencja | consequence | Economic |
| 13 | gospodarka | economy | Economic |
| 14 | ekonomiczny | economic | Economic |
| 15 | rozwój | development | Economic |
| 16 | inflacja | inflation | Economic |
| 17 | finansowy | financial | Economic |
| 18 | społeczny | social | Social |
| 19 | społeczeństwo | society | Social |
| 20 | cena | price | Economic |

- `cor_weekC.csv`: Combined corpus (~3.1M tweets)
- `cor_week1.csv` to `cor_week11.csv`: Weekly corpora

### Survey Data (`data/survey/`)

`df_reduced.rds`: War anxiety survey (N=5,367, 5 waves, March-April 2022).

- `Anxiety1-4`: Likert items (1-5) measuring perceived war threat
- `Week`: Survey wave date

### Word Embeddings (`data/embeddings/`)

Word2Vec vectors (100 dimensions) for the 20 target words, extracted from full models (~58,000+ words, ~1.2 GB total). Only target words are included here (~230 KB). Run `code/04_verify_embeddings.R` to confirm they reproduce all correlation matrices (max diff < 10^-8).

### Weekly Sample Sizes

| Week | Period | N documents |
|------|--------|-------------|
| 1 | Feb 24 - Mar 2 | 495,110 |
| 2 | Mar 3 - Mar 9 | 537,189 |
| 3 | Mar 10 - Mar 16 | 765,959 |
| 4 | Mar 17 - Mar 23 | 611,109 |
| 5 | Mar 24 - Mar 30 | 671,749 |
| 6 | Mar 31 - Apr 6 | 591,989 |
| 7 | Apr 7 - Apr 13 | 423,445 |
| 8 | Apr 14 - Apr 20 | 493,858 |
| 9 | Apr 21 - Apr 27 | 413,240 |
| 10 | Apr 28 - May 4 | 443,065 |
| 11 | May 5 - May 12 | 404,618 |

## Reproducing the Paper

### Prerequisites

```r
install.packages(c("lavaan", "semTools", "tidyverse", "ggplot2", "forcats"))
```

### Run

```r
setwd("path/to/CFA-WE")
source("code/03_cfa_analysis.R")
```

Reproduces Tables 2-5 and supplementary analyses. All results verified to match the published paper.

### Data Privacy

Raw tweets are not included (platform ToS). All CFA analyses are fully reproducible from the provided correlation matrices, means/SDs, and extracted embeddings.

## Citation

```bibtex
@article{pokropek2026cfa,
  title={From Keyword-Based Text Measures to Latent Variables: Confirmatory Factor Analysis with Word Embeddings},
  author={Pokropek, Artur},
  journal={EPJ Data Science},
  year={2026}
}
```

## Contact

Artur Pokropek -- [ORCID 0000-0002-5899-2917](https://orcid.org/0000-0002-5899-2917)
Computational Social Science Department, Institute of Philosophy and Sociology, Polish Academy of Sciences

## License

MIT License -- see [LICENSE](LICENSE).

---

## Appendix: Full Pipeline in R

Want to apply CFA-WE to your own data? The script `code/05_full_pipeline.R` implements the complete method in R (no MATLAB needed).

### Quick Start

```r
# Install dependencies (once)
install.packages(c("word2vec", "lavaan", "semTools"))

# Generate example data (10,000 synthetic documents)
source("code/06_generate_example_data.R")

# Run the full pipeline
source("code/05_full_pipeline.R")
```

### What the Pipeline Does

```r
# 1. Read your CSV with a "text" column
docs <- read.csv("your_data.csv")

# 2. Preprocess: lowercase, remove URLs/mentions, remove stopwords
texts <- preprocess(docs$text)

# 3. Train Word2Vec embeddings
model <- word2vec(texts, dim = 100, window = 5, iter = 5)

# 4. Extract vectors for your target words
vectors <- predict(model, c("war", "conflict", "economy", "inflation"), type = "embedding")

# 5. Mean-center and compute cosine similarity
mc_vectors <- vectors - rowMeans(vectors)
sim_matrix <- cosine_similarity(mc_vectors)

# 6. Fit CFA model using lavaan
fit <- cfa('F1 =~ war + conflict; F2 =~ economy + inflation',
           sample.cov = sim_matrix, sample.nobs = length(texts), std.lv = TRUE)
```

### Configuration

Edit the top of `code/05_full_pipeline.R` to set:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `INPUT_CSV` | Path to CSV with `text` column | `"example_data.csv"` |
| `TARGET_WORDS` | Words serving as CFA indicators | 8 conflict/economy words |
| `CFA_MODEL` | lavaan model syntax | Two-factor model |
| `EMBEDDING_DIM` | Word2Vec dimensions | 100 |
| `STOP_WORDS` | Words to remove before training | English stop words |

### Output

The pipeline prints all results and saves:
- `output_similarity_matrix.csv` -- the mean-centered cosine similarity matrix
- `output_target_embeddings.csv` -- word vectors for target words
- `output_cfa_results.txt` -- full CFA output (loadings, fit indices, reliability)
