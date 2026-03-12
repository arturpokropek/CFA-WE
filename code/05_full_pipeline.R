## =============================================================================
## 05_full_pipeline.R
##
## Full CFA-WE Pipeline: From Raw Text to Structural Model
##
## This script demonstrates the complete CFA with Word Embeddings method.
## It takes a CSV file with text documents as input and produces:
##   1. Word2Vec embeddings
##   2. Mean-centered cosine similarity matrix
##   3. CFA measurement model
##
## Usage:
##   1. Prepare a CSV with a column "text" containing documents
##   2. Define your target words and CFA model
##   3. Run the script
##
## Prerequisites:
##   install.packages(c("word2vec", "lavaan", "semTools"))
## =============================================================================

library(word2vec)
library(lavaan)

## =============================================================================
## STEP 0: CONFIGURATION - EDIT THIS SECTION
## =============================================================================

# --- Input data ---
# Path to CSV with text documents. Must have a column named "text".
# Example: social media posts, news articles, survey open-ends, etc.
INPUT_CSV <- "example_data.csv"

# --- Target words ---
# Words that serve as indicators in the CFA model.
# Choose words that theoretically represent your latent construct(s).
TARGET_WORDS <- c("war", "conflict", "military", "threat",
                  "economy", "inflation", "crisis", "growth")

# --- CFA model specification (lavaan syntax) ---
# Define your measurement model using the target words as indicators.
CFA_MODEL <- '
  F1 =~ war + conflict + military + threat
  F2 =~ economy + inflation + crisis + growth
  F1 ~~ F2
'

# --- Word2Vec parameters ---
EMBEDDING_DIM <- 100   # Number of dimensions
WINDOW_SIZE   <- 5     # Context window
MIN_COUNT     <- 5     # Minimum word frequency
EPOCHS        <- 5     # Training iterations

# --- Stop words (English example; replace for other languages) ---
STOP_WORDS <- c("the", "a", "an", "is", "are", "was", "were", "be", "been",
                "have", "has", "had", "do", "does", "did", "will", "would",
                "could", "should", "may", "might", "shall", "can",
                "i", "you", "he", "she", "it", "we", "they", "me", "him",
                "her", "us", "them", "my", "your", "his", "its", "our",
                "their", "this", "that", "these", "those",
                "and", "but", "or", "nor", "not", "no", "so", "if", "then",
                "than", "too", "very", "just", "also",
                "in", "on", "at", "to", "for", "of", "with", "by", "from",
                "up", "about", "into", "through", "during", "before", "after",
                "above", "below", "between", "out", "off", "over", "under",
                "rt", "http", "https", "amp")


## =============================================================================
## STEP 1: PREPROCESS TEXT
## =============================================================================

cat("============================================================\n")
cat("STEP 1: Preprocessing text\n")
cat("============================================================\n\n")

# Read input data
docs <- read.csv(INPUT_CSV, stringsAsFactors = FALSE)
cat(sprintf("Loaded %d documents from %s\n", nrow(docs), INPUT_CSV))

# Basic text cleaning
texts <- docs$text
texts <- tolower(texts)
texts <- gsub("http\\S+", "", texts)          # remove URLs
texts <- gsub("@\\w+", "", texts)             # remove mentions
texts <- gsub("#", "", texts)                 # remove hashtag symbol
texts <- gsub("[^a-ząćęłńóśźżА-яё\\s]", " ", texts)  # keep letters only
texts <- gsub("\\s+", " ", texts)             # collapse whitespace
texts <- trimws(texts)

# Remove stop words
remove_stops <- function(text, stops) {
  words <- strsplit(text, "\\s+")[[1]]
  words <- words[!words %in% stops]
  words <- words[nchar(words) > 2]  # remove very short words
  paste(words, collapse = " ")
}
texts <- sapply(texts, remove_stops, stops = STOP_WORDS, USE.NAMES = FALSE)

# Remove empty documents
keep <- nchar(texts) > 0 & sapply(strsplit(texts, "\\s+"), length) >= 2
texts <- texts[keep]
cat(sprintf("After cleaning: %d documents\n\n", length(texts)))


## =============================================================================
## STEP 2: TRAIN WORD EMBEDDINGS
## =============================================================================

cat("============================================================\n")
cat("STEP 2: Training Word2Vec embeddings\n")
cat("============================================================\n\n")

model <- word2vec(
  x = texts,
  type = "skip-gram",
  dim = EMBEDDING_DIM,
  window = WINDOW_SIZE,
  min_count = MIN_COUNT,
  iter = EPOCHS,
  threads = parallel::detectCores() - 1
)

vocab <- summary(model, type = "vocabulary")
cat(sprintf("Vocabulary size: %d words\n", length(vocab)))
cat(sprintf("Embedding dimensions: %d\n\n", EMBEDDING_DIM))

# Check which target words are in the vocabulary
found <- TARGET_WORDS[TARGET_WORDS %in% vocab]
missing <- TARGET_WORDS[!TARGET_WORDS %in% vocab]

cat(sprintf("Target words found: %d/%d\n", length(found), length(TARGET_WORDS)))
if (length(missing) > 0) {
  cat("MISSING words:", paste(missing, collapse = ", "), "\n")
  cat("These words are not frequent enough in the corpus.\n")
  cat("Consider: lowering MIN_COUNT, using synonyms, or adding more data.\n")
  stop("Cannot proceed without all target words in vocabulary.")
}
cat("\n")


## =============================================================================
## STEP 3: COMPUTE MEAN-CENTERED COSINE SIMILARITY MATRIX
## =============================================================================

cat("============================================================\n")
cat("STEP 3: Computing mean-centered cosine similarity\n")
cat("============================================================\n\n")

# Extract vectors for target words
vectors <- predict(model, TARGET_WORDS, type = "embedding")

cat("Raw word vectors (first 5 dimensions):\n")
print(round(vectors[, 1:5], 4))
cat("\n")

# Mean-center: subtract each word's mean across dimensions
row_means <- rowMeans(vectors)
mc_vectors <- vectors - row_means

cat("Mean-centered vectors (first 5 dimensions):\n")
print(round(mc_vectors[, 1:5], 4))
cat("\n")

# Cosine similarity on mean-centered vectors
n <- nrow(mc_vectors)
sim_matrix <- matrix(0, n, n)
rownames(sim_matrix) <- TARGET_WORDS
colnames(sim_matrix) <- TARGET_WORDS

for (i in 1:n) {
  for (j in 1:n) {
    if (i == j) {
      sim_matrix[i, j] <- 1
    } else {
      sim_matrix[i, j] <- sum(mc_vectors[i, ] * mc_vectors[j, ]) /
        (sqrt(sum(mc_vectors[i, ]^2)) * sqrt(sum(mc_vectors[j, ]^2)))
    }
  }
}

cat("Mean-centered cosine similarity matrix:\n")
print(round(sim_matrix, 3))
cat("\n")

# Verify: matrix must be positive definite for CFA
eigenvalues <- eigen(sim_matrix)$values
cat(sprintf("Smallest eigenvalue: %.4f\n", min(eigenvalues)))
if (min(eigenvalues) > 0) {
  cat("Matrix is positive definite - OK for CFA.\n\n")
} else {
  cat("WARNING: Matrix is not positive definite.\n")
  cat("CFA may not converge. Consider using nearPD() to fix.\n\n")
}


## =============================================================================
## STEP 4: FIT CFA MODEL
## =============================================================================

cat("============================================================\n")
cat("STEP 4: Fitting CFA model\n")
cat("============================================================\n\n")

# N for CFA: use number of documents (see paper for discussion of N choice)
N <- length(texts)
cat(sprintf("Using N = %d (number of documents)\n\n", N))

# Fit CFA using the similarity matrix as input
fit <- cfa(CFA_MODEL,
           sample.cov = sim_matrix,
           sample.nobs = N,
           std.lv = TRUE)

# Results
cat("--- Standardized Factor Loadings ---\n")
std_sol <- standardizedSolution(fit)
loadings <- std_sol[std_sol$op == "=~", c("lhs", "rhs", "est.std", "pvalue")]
print(loadings, row.names = FALSE)

cat("\n--- Factor Correlations ---\n")
covariances <- std_sol[std_sol$op == "~~" & std_sol$lhs != std_sol$rhs &
                         std_sol$lhs %in% unique(loadings$lhs), ]
if (nrow(covariances) > 0) {
  print(covariances[, c("lhs", "rhs", "est.std", "pvalue")], row.names = FALSE)
}

cat("\n--- Fit Indices ---\n")
fm <- fitMeasures(fit, c("chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr"))
for (name in names(fm)) {
  cat(sprintf("  %-8s = %.4f\n", name, fm[name]))
}

cat("\n--- Interpretation Guide ---\n")
cat("  CFI > 0.95 and TLI > 0.95: good fit\n")
cat("  RMSEA < 0.05: good fit; < 0.08: acceptable\n")
cat("  SRMR < 0.08: good fit\n")

# Reliability (if semTools is available)
if (requireNamespace("semTools", quietly = TRUE)) {
  cat("\n--- Reliability ---\n")
  rel <- suppressWarnings(semTools::reliability(fit))
  print(round(rel, 3))
}

cat("\n============================================================\n")
cat("Pipeline complete.\n")
cat("============================================================\n")


## =============================================================================
## STEP 5 (OPTIONAL): SAVE OUTPUTS
## =============================================================================

# Save similarity matrix
write.csv(sim_matrix, "output_similarity_matrix.csv")

# Save embedding vectors for target words
write.csv(vectors, "output_target_embeddings.csv")

# Save CFA results
sink("output_cfa_results.txt")
summary(fit, fit.measures = TRUE, standardized = TRUE)
sink()

cat("\nOutputs saved:\n")
cat("  output_similarity_matrix.csv\n")
cat("  output_target_embeddings.csv\n")
cat("  output_cfa_results.txt\n")
