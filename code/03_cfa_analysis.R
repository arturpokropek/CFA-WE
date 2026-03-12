## =============================================================================
## 03_cfa_analysis.R
##
## From Keyword-Based Text Measures to Latent Variables: CFA with Word Embeddings
## Pokropek, A. (2026). EPJ Data Science.
##
## This script reproduces all CFA analyses reported in the paper:
##   - Table 2: CFA comparison (survey vs word embeddings)
##   - Table 3: Monte Carlo simulation study (4, 6, 8 indicators)
##   - Table 4: Factor loadings for models with increasing indicators
##   - Figure 1: Unidimensional and multidimensional CFA models (10 indicators)
##   - Table 5: Measurement invariance testing across 11 weeks
##
## Prerequisites:
##   install.packages(c("lavaan", "semTools", "tidyverse", "ggplot2",
##                       "patchwork", "forcats"))
## =============================================================================

library(lavaan)
library(semTools)
library(tidyverse)
library(ggplot2)
library(forcats)

## Set working directory to repository root
## Adjust this path to where you cloned the repository
# setwd("path/to/CFA-WE")

cat("============================================================\n")
cat("CFA with Word Embeddings - Replication Script\n")
cat("============================================================\n\n")

## =============================================================================
## CONFIGURATION
## =============================================================================

# Variable names for the 20 target words (Polish)
name_vars <- c('wojna', 'nato', 'sojusz',
               'nuklearny', 'konflikt', 'agresja',
               'zagrożenie', 'militarny', 'interwencja',
               'gospodarczy', 'kryzys', 'konsekwencja',
               'gospodarka', 'ekonomiczny', 'rozwoj', 'inflacja',
               'finansowy', 'społeczny', 'społeczeństwo', "cena")

# English translations (for display)
name_vars_en <- c('war', 'NATO', 'alliance',
                   'nuclear', 'conflict', 'aggression',
                   'threat', 'military', 'intervention',
                   'economic_adj', 'crisis', 'consequence',
                   'economy', 'economic', 'development', 'inflation',
                   'financial', 'social', 'society', 'price')

# Sample sizes per week (number of documents/tweets after preprocessing)
sample_sizes <- c(495110, 537189, 765959, 611109, 671749,
                  591989, 423445, 493858, 413240, 443065, 404618)

# Total N for combined corpus
totalN <- 3117117

## =============================================================================
## TABLE 2: CFA COMPARISON - SURVEY vs WORD EMBEDDINGS
## =============================================================================

cat("\n============================================================\n")
cat("TABLE 2: CFA Survey vs CFA Word Embeddings\n")
cat("============================================================\n\n")

## --- Part A: CFA on Self-Report Survey Data ---

df <- readRDS("data/survey/df_reduced.rds")

# Subset to waves used in the paper (March-April 2022, 5 waves)
df <- subset(df, Week %in% c("2022-03-08", "2022-03-16", "2022-03-22",
                              "2022-03-29", "2022-04-05"))

# Convert factors to numeric
df$Anxiety1 <- as.numeric(df$Anxiety1)
df$Anxiety2 <- as.numeric(df$Anxiety2)
df$Anxiety3 <- as.numeric(df$Anxiety3)
df$Anxiety4 <- as.numeric(df$Anxiety4)

cat("Survey data loaded:", nrow(df), "observations\n")
cat("Waves:", paste(unique(df$Week), collapse=", "), "\n\n")

model_svy <- '
  F1 =~ Anxiety1 + Anxiety2 + Anxiety3 + Anxiety4
'

fit_svy <- cfa(model_svy, data = df, std.lv = TRUE)

cat("--- CFA Self-Reports (Survey Data) ---\n")
cat("Standardized Factor Loadings:\n")
std_svy <- standardizedSolution(fit_svy, se = TRUE)
print(std_svy[std_svy$op == "=~", c("rhs", "est.std", "se")])

cat("\nFit Measures:\n")
print(fitMeasures(fit_svy, c("chisq", "df", "pvalue", "ntotal",
                              "cfi", "tli", "rmsea", "srmr")))

cat("\nReliability:\n")
print(semTools::reliability(fit_svy))

## --- Part B: CFA on Word Embeddings (Twitter) ---

# Read combined corpus correlation matrix (20x20 mean-centered cosine similarities)
corsC <- as.matrix(read.csv("data/correlation_matrices/cor_weekC.csv", header = FALSE))
colnames(corsC) <- name_vars
rownames(corsC) <- name_vars

# 4-indicator model matching the survey construct
model_emb <- '
  F1 =~ sojusz + nuklearny + agresja + rozwoj
'

fit_emb <- cfa(model_emb, sample.cov = corsC, sample.nobs = totalN, std.lv = TRUE)

cat("\n--- CFA Word Embeddings (Twitter Data) ---\n")
cat("Indicators: alliance, nuclear, aggression, development\n")
cat("Standardized Factor Loadings:\n")
std_emb <- standardizedSolution(fit_emb, se = TRUE)
print(std_emb[std_emb$op == "=~", c("rhs", "est.std", "se")])

cat("\nFit Measures:\n")
print(fitMeasures(fit_emb, c("chisq", "df", "pvalue", "ntotal",
                              "cfi", "tli", "rmsea", "srmr")))

cat("\nReliability:\n")
print(semTools::reliability(fit_emb))


## =============================================================================
## TABLE 3: MONTE CARLO SIMULATION STUDY
## =============================================================================

cat("\n\n============================================================\n")
cat("TABLE 3: Simulation Study - Empirical Fit Index Distributions\n")
cat("============================================================\n\n")

cat("Loading pre-computed simulation results...\n")
cat("(To regenerate, see simulation code in 04_simulations.R)\n\n")

# Load pre-computed simulation results
load("results/results_sim_short_4.RData")
sim4 <- simr
load("results/results_sim_short_6.RData")
sim6 <- simr
load("results/results_sim_short_8.RData")
sim8 <- simr

# Function to compute summary statistics
compute_sim_stats <- function(sim_data, label) {
  sim_data$measure <- fct_relevel(sim_data$measure,
                                   c("cfi", "tli", "rmsea", "srmr", "alpha", "omega"))

  stats <- sim_data %>%
    group_by(measure) %>%
    summarize(
      mean = mean(value, na.rm = TRUE),
      sd = sd(value, na.rm = TRUE),
      p5 = quantile(value, 0.05, na.rm = TRUE),
      p95 = quantile(value, 0.95, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(items = label)

  return(stats)
}

stats4 <- compute_sim_stats(sim4, "4 items")
stats6 <- compute_sim_stats(sim6, "6 items")
stats8 <- compute_sim_stats(sim8, "8 items")

sim_results <- bind_rows(stats4, stats6, stats8)

cat("Simulation Results Summary (1000 random word sets per condition):\n\n")
print(as.data.frame(sim_results), digits = 3)

# Empirical fit thresholds (5th/95th percentile)
cat("\n\nEmpirical Fit Thresholds (for reference):\n")
cat("  For RMSEA and SRMR: 5th percentile (lower = better fit)\n")
cat("  For CFI, TLI, Alpha, Omega: 95th percentile (higher = better fit)\n\n")

for (n_items in c("4 items", "6 items", "8 items")) {
  cat(sprintf("--- %s ---\n", n_items))
  s <- sim_results %>% filter(items == n_items)
  for (m in c("cfi", "tli", "rmsea", "srmr", "alpha", "omega")) {
    row <- s %>% filter(measure == m)
    if (m %in% c("rmsea", "srmr")) {
      cat(sprintf("  %s: 5th pctile = %.3f\n", toupper(m), row$p5))
    } else {
      cat(sprintf("  %s: 95th pctile = %.3f\n", toupper(m), row$p95))
    }
  }
  cat("\n")
}


## =============================================================================
## TABLE 4: FACTOR LOADINGS WITH INCREASING INDICATORS
## =============================================================================

cat("\n============================================================\n")
cat("TABLE 4: Models with Increasing Number of Indicators\n")
cat("============================================================\n\n")

models_increasing <- list(
  "Model 1 (4 ind.)" = 'F1 =~ sojusz + nuklearny + agresja + rozwoj',
  "Model 2 (5 ind.)" = 'F1 =~ sojusz + nuklearny + agresja + rozwoj + konflikt',
  "Model 3 (6 ind.)" = 'F1 =~ sojusz + nuklearny + agresja + rozwoj + konflikt + militarny'
)

for (model_name in names(models_increasing)) {
  fit <- cfa(models_increasing[[model_name]], sample.cov = corsC,
             sample.nobs = totalN, std.lv = TRUE)

  cat(sprintf("--- %s ---\n", model_name))

  # Factor loadings
  std <- standardizedSolution(fit)
  loadings <- std[std$op == "=~", c("rhs", "est.std")]
  cat("Factor Loadings (standardized):\n")
  for (i in 1:nrow(loadings)) {
    cat(sprintf("  %s: %.3f\n", loadings$rhs[i], loadings$est.std[i]))
  }

  # Fit indices
  fm <- fitMeasures(fit, c("chisq", "df", "cfi", "tli", "rmsea", "srmr"))
  cat(sprintf("Fit: chi2=%.1f, df=%d, CFI=%.3f, TLI=%.3f, RMSEA=%.4f, SRMR=%.4f\n\n",
              fm["chisq"], fm["df"], fm["cfi"], fm["tli"], fm["rmsea"], fm["srmr"]))
}


## =============================================================================
## FIGURE 1: MULTI-DIMENSIONAL CFA MODELS (10 indicators)
## =============================================================================

cat("\n============================================================\n")
cat("FIGURE 1: Unidimensional and Multidimensional Models\n")
cat("============================================================\n\n")

# Use English names for display (mapping Polish -> English)
corsC_en <- corsC
colnames(corsC_en) <- name_vars_en
rownames(corsC_en) <- name_vars_en

# Select 10 indicators used in the paper
indicators_10 <- c('sojusz', 'nuklearny', 'agresja', 'konflikt', 'militarny',
                    'gospodarka', 'rozwoj', 'inflacja', 'społeczny', 'społeczeństwo')

# Model 1: Single factor (10 indicators)
model1 <- '
  F1 =~ sojusz + nuklearny + agresja + konflikt + militarny +
        gospodarka + rozwoj + inflacja + społeczny + społeczeństwo
'

# Model 2: Two factors
model2 <- '
  F1 =~ sojusz + nuklearny + agresja + konflikt + militarny
  F2 =~ gospodarka + rozwoj + inflacja + społeczny + społeczeństwo
  F1 ~~ F2
'

# Model 3: Three factors
model3 <- '
  F1 =~ sojusz + nuklearny + agresja
  F2 =~ konflikt + militarny + gospodarka
  F3 =~ rozwoj + inflacja + społeczny + społeczeństwo
  F1 ~~ F2
  F1 ~~ F3
  F2 ~~ F3
'

# Model 4: Three factors with residual covariance
model4 <- '
  F1 =~ sojusz + nuklearny + agresja
  F2 =~ konflikt + militarny + gospodarka
  F3 =~ rozwoj + inflacja + społeczny + społeczeństwo
  F1 ~~ F2
  F1 ~~ F3
  F2 ~~ F3
  społeczny ~~ społeczeństwo
'

fit1 <- cfa(model1, sample.cov = corsC, sample.nobs = totalN, std.lv = TRUE)
fit2 <- cfa(model2, sample.cov = corsC, sample.nobs = totalN, std.lv = TRUE)
fit3 <- cfa(model3, sample.cov = corsC, sample.nobs = totalN, std.lv = TRUE)
fit4 <- cfa(model4, sample.cov = corsC, sample.nobs = totalN, std.lv = TRUE)

cat("Model Comparison (10 indicators):\n\n")
cat(sprintf("%-10s %10s %4s %8s %8s %8s %8s\n",
            "Model", "Chi-sq", "df", "CFI", "TLI", "RMSEA", "SRMR"))
cat(paste(rep("-", 58), collapse=""), "\n")

for (m in list(list("1-Factor", fit1), list("2-Factor", fit2),
               list("3-Factor", fit3), list("3-F+Cov", fit4))) {
  fm <- fitMeasures(m[[2]], c("chisq", "df", "cfi", "tli", "rmsea", "srmr"))
  cat(sprintf("%-10s %10.1f %4.0f %8.3f %8.3f %8.4f %8.4f\n",
              m[[1]], fm["chisq"], fm["df"], fm["cfi"], fm["tli"],
              fm["rmsea"], fm["srmr"]))
}


## =============================================================================
## TABLE 5: MEASUREMENT INVARIANCE TESTING (11 weeks)
## =============================================================================

cat("\n\n============================================================\n")
cat("TABLE 5: Measurement Invariance Across 11 Weekly Periods\n")
cat("============================================================\n\n")

# Load weekly correlation matrices and compute covariance matrices
names_to_keep <- c('sojusz', 'nuklearny', 'rozwoj', 'konflikt', 'agresja', 'militarny')

all_means <- list()
all_sds <- list()
all_cors <- list()

for (week in 1:11) {
  # Load means and SDs
  means <- read.csv(sprintf("data/means_and_sd/means_and_sd_week%d.csv", week), header = TRUE)
  # Indices: sojusz=3, nuklearny=4, konflikt=5, agresja=6, militarny=8, rozwoj=15
  all_means[[week]] <- means$wordMean[c(3, 4, 5, 6, 8, 15)]
  all_sds[[week]] <- means$StandardDeviation[c(3, 4, 5, 6, 8, 15)]

  # Load correlation matrix
  cors <- as.matrix(read.csv(sprintf("data/correlation_matrices/cor_week%d.csv", week),
                              header = FALSE))
  colnames(cors) <- name_vars
  rownames(cors) <- name_vars
  all_cors[[week]] <- cors
}

# Create covariance matrices from correlations and SDs
covs <- list()
for (i in 1:11) {
  temp_cor <- all_cors[[i]][names_to_keep, names_to_keep]
  covs[[i]] <- cor2cov(temp_cor, all_sds[[i]])
}

# Model for invariance testing
model_inv <- 'F1 =~ sojusz + nuklearny + rozwoj + konflikt + agresja + militarny'

# --- Configural Invariance ---
fit_configural <- cfa(model_inv,
                      sample.cov = covs,
                      sample.mean = all_means,
                      sample.nobs = sample_sizes,
                      std.lv = TRUE,
                      meanstructure = TRUE,
                      estimator = "ML")

# --- Metric Invariance ---
fit_metric <- cfa(model_inv,
                  sample.cov = covs,
                  sample.mean = all_means,
                  sample.nobs = sample_sizes,
                  std.lv = TRUE,
                  meanstructure = TRUE,
                  group.equal = c("loadings"),
                  estimator = "ML")

# --- Scalar Invariance ---
fit_scalar <- cfa(model_inv,
                  sample.cov = covs,
                  sample.mean = all_means,
                  sample.nobs = sample_sizes,
                  std.lv = TRUE,
                  meanstructure = TRUE,
                  group.equal = c("loadings", "intercepts"),
                  estimator = "ML")

# Results table
mi_results <- data.frame(
  Model = c("Configural", "Metric", "Scalar"),
  Chi_sq = c(fitMeasures(fit_configural, "chisq"),
             fitMeasures(fit_metric, "chisq"),
             fitMeasures(fit_scalar, "chisq")),
  df = c(fitMeasures(fit_configural, "df"),
         fitMeasures(fit_metric, "df"),
         fitMeasures(fit_scalar, "df")),
  CFI = c(fitMeasures(fit_configural, "cfi"),
          fitMeasures(fit_metric, "cfi"),
          fitMeasures(fit_scalar, "cfi")),
  TLI = c(fitMeasures(fit_configural, "tli"),
          fitMeasures(fit_metric, "tli"),
          fitMeasures(fit_scalar, "tli")),
  RMSEA = c(fitMeasures(fit_configural, "rmsea"),
            fitMeasures(fit_metric, "rmsea"),
            fitMeasures(fit_scalar, "rmsea")),
  SRMR = c(fitMeasures(fit_configural, "srmr"),
           fitMeasures(fit_metric, "srmr"),
           fitMeasures(fit_scalar, "srmr"))
)

# Add delta columns
mi_results$Delta_CFI <- c(NA,
                           mi_results$CFI[2] - mi_results$CFI[1],
                           mi_results$CFI[3] - mi_results$CFI[2])
mi_results$Delta_RMSEA <- c(NA,
                             mi_results$RMSEA[2] - mi_results$RMSEA[1],
                             mi_results$RMSEA[3] - mi_results$RMSEA[2])

cat("Measurement Invariance Results:\n\n")
print(round(mi_results[, -1], 4), row.names = FALSE)

cat("\n\nChen (2007) thresholds: |dCFI| <= 0.01, |dRMSEA| <= 0.015\n")
cat(sprintf("Config -> Metric: dCFI = %.4f, dRMSEA = %.4f\n",
            mi_results$Delta_CFI[2], mi_results$Delta_RMSEA[2]))
cat(sprintf("Metric -> Scalar: dCFI = %.4f, dRMSEA = %.4f\n",
            mi_results$Delta_CFI[3], mi_results$Delta_RMSEA[3]))


## =============================================================================
## SUPPLEMENTARY: Measurement Invariance with N=30 (embedding dimensionality)
## =============================================================================

cat("\n\n============================================================\n")
cat("SUPPLEMENTARY: MI with N=30 (embedding dimensionality)\n")
cat("============================================================\n\n")

sample_sizes_n30 <- rep(30, 11)

fit_config_n30 <- suppressWarnings(
  cfa(model_inv, sample.cov = covs, sample.mean = all_means,
      sample.nobs = sample_sizes_n30, std.lv = TRUE,
      meanstructure = TRUE, estimator = "ML"))

fit_metric_n30 <- suppressWarnings(
  cfa(model_inv, sample.cov = covs, sample.mean = all_means,
      sample.nobs = sample_sizes_n30, std.lv = TRUE,
      meanstructure = TRUE, group.equal = c("loadings"),
      estimator = "ML"))

fit_scalar_n30 <- suppressWarnings(
  cfa(model_inv, sample.cov = covs, sample.mean = all_means,
      sample.nobs = sample_sizes_n30, std.lv = TRUE,
      meanstructure = TRUE, group.equal = c("loadings", "intercepts"),
      estimator = "ML"))

comparison <- data.frame(
  Model = c("Configural", "Metric", "Scalar"),
  CFI_orig = c(fitMeasures(fit_configural, "cfi"),
               fitMeasures(fit_metric, "cfi"),
               fitMeasures(fit_scalar, "cfi")),
  CFI_n30 = c(fitMeasures(fit_config_n30, "cfi"),
              fitMeasures(fit_metric_n30, "cfi"),
              fitMeasures(fit_scalar_n30, "cfi")),
  RMSEA_orig = c(fitMeasures(fit_configural, "rmsea"),
                 fitMeasures(fit_metric, "rmsea"),
                 fitMeasures(fit_scalar, "rmsea")),
  RMSEA_n30 = c(fitMeasures(fit_config_n30, "rmsea"),
                fitMeasures(fit_metric_n30, "rmsea"),
                fitMeasures(fit_scalar_n30, "rmsea"))
)

cat("Side-by-side comparison (Original N vs N=30):\n\n")
print(round(comparison[, -1], 3), row.names = FALSE)


## =============================================================================
## SUPPLEMENTARY: Sensitivity Analysis - Effect of N on Fit Indices
## =============================================================================

cat("\n\n============================================================\n")
cat("SUPPLEMENTARY: Sensitivity of Fit Indices to Sample Size\n")
cat("============================================================\n\n")

get_invariance_for_N <- function(N_value) {
  ss <- rep(N_value, 11)

  fc <- suppressWarnings(cfa(model_inv, sample.cov = covs, sample.mean = all_means,
                              sample.nobs = ss, std.lv = TRUE, meanstructure = TRUE,
                              estimator = "ML"))
  fm <- suppressWarnings(cfa(model_inv, sample.cov = covs, sample.mean = all_means,
                              sample.nobs = ss, std.lv = TRUE, meanstructure = TRUE,
                              group.equal = c("loadings"), estimator = "ML"))
  fs <- suppressWarnings(cfa(model_inv, sample.cov = covs, sample.mean = all_means,
                              sample.nobs = ss, std.lv = TRUE, meanstructure = TRUE,
                              group.equal = c("loadings", "intercepts"), estimator = "ML"))

  data.frame(
    N = N_value,
    CFI_config = as.numeric(fitMeasures(fc, "cfi")),
    CFI_metric = as.numeric(fitMeasures(fm, "cfi")),
    CFI_scalar = as.numeric(fitMeasures(fs, "cfi")),
    dCFI_metric = as.numeric(fitMeasures(fm, "cfi")) - as.numeric(fitMeasures(fc, "cfi")),
    dCFI_scalar = as.numeric(fitMeasures(fs, "cfi")) - as.numeric(fitMeasures(fm, "cfi")),
    RMSEA_config = as.numeric(fitMeasures(fc, "rmsea")),
    RMSEA_metric = as.numeric(fitMeasures(fm, "rmsea")),
    RMSEA_scalar = as.numeric(fitMeasures(fs, "rmsea"))
  )
}

N_values <- c(30, 100, 500, 1000, 5000, 10000, 50000, 100000, 500000)

cat("Running sensitivity analysis across N values...\n")
sensitivity <- do.call(rbind, lapply(N_values, get_invariance_for_N))

cat("\nCFI Values by N:\n")
print(round(sensitivity[, c("N", "CFI_config", "CFI_metric", "CFI_scalar",
                             "dCFI_metric", "dCFI_scalar")], 4))

cat("\nRMSEA Values by N:\n")
print(round(sensitivity[, c("N", "RMSEA_config", "RMSEA_metric", "RMSEA_scalar")], 4))

cat("\n============================================================\n")
cat("All analyses complete.\n")
cat("============================================================\n")
