# Word Embeddings (Extracted)

Word2Vec vectors for the 20 target words used in the paper, extracted from models trained on weekly Polish Twitter corpora (Feb-May 2022) using MATLAB's Text Analytics Toolbox.

Full embedding models contained ~58,000+ words each (~50-170 MB per file). These extracted files contain only the 20 words used in the analyses, reducing total size from ~1.2 GB to ~230 KB.

## File Format

Standard word2vec text format:
- First line: `20 100` (20 words, 100 dimensions)
- Subsequent lines: `<word> <dim1> <dim2> ... <dim100>`

## Files

| File | Period |
|------|--------|
| Embeddings_W1.vec | Week 1 (Feb 24 - Mar 2, 2022) |
| Embeddings_W2.vec | Week 2 (Mar 3 - Mar 9) |
| ... | ... |
| Embeddings_W11.vec | Week 11 (May 5 - May 12) |
| Embeddings_C.vec | Combined (all 11 weeks) |

## Verification

Run `code/04_verify_embeddings.R` to confirm that these extracted embeddings reproduce all correlation matrices used in the paper (differences < 10^-8).

## Target Words

wojna, nato, sojusz, nuklearny, konflikt, agresja, zagrożenie, militarny, interwencja, gospodarczy, kryzys, konsekwencja, gospodarka, ekonomiczny, rozwój, inflacja, finansowy, społeczny, społeczeństwo, cena

## Note

These embeddings were trained on preprocessed tweets (lowercased, stopwords removed, short words removed, URLs removed). The preprocessing pipeline is documented in `code/01_train_embeddings.m`.
