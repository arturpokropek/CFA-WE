## =============================================================================
## 04_verify_embeddings.R
##
## Verify that the extracted word embeddings reproduce the correlation matrices
## used in the paper. This script:
##   1. Reads the .vec embedding files (20 target words x 100 dimensions)
##   2. Computes mean-centered cosine similarity matrices
##   3. Compares them to the pre-computed correlation matrices in data/
## =============================================================================

cat("============================================================\n")
cat("Verifying embeddings reproduce correlation matrices\n")
cat("============================================================\n\n")

# 20 target words (Polish) - must match order in correlation matrices
word_list <- c('wojna', 'nato', 'sojusz',
               'nuklearny', 'konflikt', 'agresja',
               'zagrożenie', 'militarny', 'interwencja',
               'gospodarczy', 'kryzys', 'konsekwencja',
               'gospodarka', 'ekonomiczny', 'rozwój', 'inflacja',
               'finansowy', 'społeczny', 'społeczeństwo', 'cena')

read_vec_file <- function(filepath) {
  lines <- readLines(filepath)
  # First line is header: "N_words N_dims"
  header <- as.integer(strsplit(lines[1], " ")[[1]])
  n_words <- header[1]
  n_dims <- header[2]

  words <- character(n_words)
  vectors <- matrix(0, nrow = n_words, ncol = n_dims)

  for (i in 2:(n_words + 1)) {
    parts <- strsplit(lines[i], " ")[[1]]
    words[i - 1] <- parts[1]
    vectors[i - 1, ] <- as.numeric(parts[2:(n_dims + 1)])
  }

  rownames(vectors) <- words
  return(vectors)
}

compute_mean_centered_cosine <- function(vectors, word_order) {
  # Reorder vectors to match word_order
  vecs <- vectors[word_order, ]
  n <- nrow(vecs)

  # Mean-center: subtract row mean from each element
  row_means <- rowMeans(vecs)
  mc_vecs <- vecs - row_means

  # Cosine similarity on mean-centered vectors
  sim_matrix <- matrix(0, n, n)
  for (i in 1:n) {
    for (j in 1:n) {
      if (i == j) {
        sim_matrix[i, j] <- 1
      } else {
        sim_matrix[i, j] <- sum(mc_vecs[i, ] * mc_vecs[j, ]) /
          (sqrt(sum(mc_vecs[i, ]^2)) * sqrt(sum(mc_vecs[j, ]^2)))
      }
    }
  }

  colnames(sim_matrix) <- word_order
  rownames(sim_matrix) <- word_order
  return(sim_matrix)
}

# Test combined corpus first
cat("--- Combined corpus (Embeddings_C.vec) ---\n")
vecs_C <- read_vec_file("data/embeddings/Embeddings_C.vec")
cat("Words found:", paste(rownames(vecs_C), collapse = ", "), "\n")

computed_cor_C <- compute_mean_centered_cosine(vecs_C, word_list)

# Load reference correlation matrix
ref_cor_C <- as.matrix(read.csv("data/correlation_matrices/cor_weekC.csv", header = FALSE))
colnames(ref_cor_C) <- word_list
rownames(ref_cor_C) <- word_list

# Compare
max_diff_C <- max(abs(computed_cor_C - ref_cor_C))
mean_diff_C <- mean(abs(computed_cor_C - ref_cor_C))
cat(sprintf("Max absolute difference:  %.6e\n", max_diff_C))
cat(sprintf("Mean absolute difference: %.6e\n", mean_diff_C))

if (max_diff_C < 1e-6) {
  cat("PASS: Combined corpus matches perfectly.\n\n")
} else if (max_diff_C < 0.01) {
  cat("PASS: Combined corpus matches within tolerance.\n\n")
} else {
  cat("WARNING: Differences detected - check embeddings.\n\n")
}

# Test all weekly corpora
cat("--- Weekly corpora ---\n\n")
all_pass <- TRUE

for (week in 1:11) {
  emb_file <- sprintf("data/embeddings/Embeddings_W%d.vec", week)
  cor_file <- sprintf("data/correlation_matrices/cor_week%d.csv", week)

  vecs <- read_vec_file(emb_file)
  computed_cor <- compute_mean_centered_cosine(vecs, word_list)

  ref_cor <- as.matrix(read.csv(cor_file, header = FALSE))
  colnames(ref_cor) <- word_list
  rownames(ref_cor) <- word_list

  max_diff <- max(abs(computed_cor - ref_cor))
  status <- ifelse(max_diff < 0.01, "PASS", "FAIL")

  if (status == "FAIL") all_pass <- FALSE

  cat(sprintf("Week %2d: max diff = %.6e  [%s]\n", week, max_diff, status))
}

cat(sprintf("\n============================================================\n"))
if (all_pass) {
  cat("ALL VERIFICATION TESTS PASSED\n")
  cat("Extracted embeddings reproduce all correlation matrices.\n")
} else {
  cat("SOME TESTS FAILED - check results above.\n")
}
cat("============================================================\n")
