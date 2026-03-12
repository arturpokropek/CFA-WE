## =============================================================================
## 06_generate_example_data.R
##
## Generate synthetic example data to test the full CFA-WE pipeline.
## Creates a CSV with ~10,000 synthetic "documents" containing words
## from two latent domains (conflict and economy).
## =============================================================================

set.seed(42)

# Word pools for two latent constructs
conflict_words <- c("war", "conflict", "military", "threat", "attack",
                     "battle", "army", "weapons", "defense", "combat",
                     "troops", "invasion", "violence", "enemy", "soldier")

economy_words <- c("economy", "inflation", "crisis", "growth", "market",
                    "trade", "unemployment", "debt", "budget", "tax",
                    "investment", "finance", "recession", "bank", "profit")

filler_words <- c("country", "people", "government", "president", "situation",
                   "world", "today", "year", "time", "new", "report",
                   "says", "according", "major", "also", "many", "more",
                   "some", "last", "first", "next", "now", "still",
                   "need", "want", "think", "know", "make", "take",
                   "good", "bad", "big", "small", "long", "high", "low",
                   "national", "international", "political", "public",
                   "social", "global", "local", "foreign", "policy",
                   "security", "development", "power", "change", "system")

generate_doc <- function(topic_prob = c(0.4, 0.3, 0.3), doc_length = 20) {
  n_conflict <- rbinom(1, doc_length, topic_prob[1])
  n_economy  <- rbinom(1, doc_length, topic_prob[2])
  n_filler   <- doc_length - n_conflict - n_economy

  words <- c(
    sample(conflict_words, max(0, n_conflict), replace = TRUE),
    sample(economy_words,  max(0, n_economy),  replace = TRUE),
    sample(filler_words,   max(0, n_filler),   replace = TRUE)
  )
  paste(sample(words), collapse = " ")
}

n_docs <- 10000
docs <- data.frame(
  id = 1:n_docs,
  text = sapply(1:n_docs, function(i) {
    # Vary topic mixture across documents
    topic <- sample(c("conflict", "economy", "mixed", "neutral"), 1,
                    prob = c(0.25, 0.25, 0.3, 0.2))
    len <- sample(10:40, 1)

    switch(topic,
      conflict = generate_doc(c(0.5, 0.1, 0.4), len),
      economy  = generate_doc(c(0.1, 0.5, 0.4), len),
      mixed    = generate_doc(c(0.3, 0.3, 0.4), len),
      neutral  = generate_doc(c(0.1, 0.1, 0.8), len)
    )
  }),
  stringsAsFactors = FALSE
)

write.csv(docs, "example_data.csv", row.names = FALSE)
cat(sprintf("Generated %d example documents -> example_data.csv\n", n_docs))
cat("Sample documents:\n")
for (i in 1:3) cat(sprintf("  [%d] %s\n", i, substr(docs$text[i], 1, 80)))
