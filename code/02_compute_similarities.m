%% 02_compute_similarities.m
%% Compute mean-centered cosine similarity matrices from word embeddings
%%
%% This script:
%% 1. Loads pre-trained Word2Vec embeddings for each week
%% 2. Extracts vectors for 20 target words
%% 3. Mean-centers the vectors (subtracts row mean from each element)
%% 4. Computes pairwise cosine similarity
%% 5. Computes word frequency statistics
%%
%% Input:  Embeddings_W{1-11}.vec, documents{1-11}.txt
%% Output: cor_week{1-11}.csv           - 20x20 similarity matrices
%%         means_and_sd_week{1-11}.csv  - Word frequency statistics

clear all;

%% Configuration
dataDir = '../data/';

% 20 target words (Polish)
wordList = {'wojna', 'nato', 'sojusz', ...
            'nuklearny', 'konflikt', 'agresja', ...
            'zagrożenie', 'militarny', 'interwencja', ...
            'gospodarczy', 'kryzys', 'konsekwencja', ...
            'gospodarka', 'ekonomiczny', 'rozwój', ...
            'inflacja', 'finansowy', 'społeczny', ...
            'społeczeństwo', 'cena'};

%% Process each week
for week = 1:11
    fprintf('Processing week %d...\n', week);

    % Dynamic filenames
    embFile = sprintf('%sembeddings/Embeddings_W%d.vec', dataDir, week);
    docFile = sprintf('%sdocuments%d.txt', dataDir, week);
    meansSDFile = sprintf('%smeans_and_sd/means_and_sd_week%d.csv', dataDir, week);
    corFile = sprintf('%scorrelation_matrices/cor_week%d.csv', dataDir, week);

    % Read word embedding model
    emb = readWordEmbedding(embFile);

    % Read tokenized documents for frequency statistics
    str = extractFileText(docFile);
    textData = split(str, newline);
    documents = tokenizedDocument(textData);

    %% Extract word vectors
    numWords = length(wordList);
    embDim = size(word2vec(emb, wordList{1}), 2);
    vectors = zeros(numWords, embDim);

    for i = 1:numWords
        vectors(i, :) = word2vec(emb, wordList{i});
    end

    %% Mean-center vectors (key step for CFA-WE method)
    % Subtract the mean of each word's vector from all its elements
    rowMeans = mean(vectors, 2);  % Mean across dimensions for each word
    meanCenteredVectors = vectors - repmat(rowMeans, 1, embDim);

    %% Compute cosine similarity matrix on mean-centered vectors
    similarityMatrix = zeros(numWords, numWords);

    for i = 1:numWords
        for j = 1:numWords
            if i == j
                similarityMatrix(i, j) = 1;
            else
                v1 = meanCenteredVectors(i, :);
                v2 = meanCenteredVectors(j, :);
                similarityMatrix(i, j) = dot(v1, v2) / (norm(v1) * norm(v2));
            end
        end
    end

    %% Compute word frequency statistics
    bag = bagOfWords(documents);

    wordTotalCounts = zeros(1, numWords);
    wordStandardDeviations = zeros(1, numWords);
    wordMean = zeros(1, numWords);

    for i = 1:numWords
        wordIndex = find(strcmp(bag.Vocabulary, wordList{i}), 1);

        if isempty(wordIndex)
            fprintf('Warning: Word "%s" not found in week %d vocabulary.\n', wordList{i}, week);
            continue;
        end

        wordCounts = bag.Counts(:, wordIndex);
        wordTotalCounts(i) = sum(wordCounts);
        wordMean(i) = wordTotalCounts(i) / numel(documents);
        wordStandardDeviations(i) = std(wordCounts);
    end

    %% Save results
    % Save similarity matrix
    writematrix(similarityMatrix, corFile);

    % Save word statistics
    wordTable = table(wordList', wordTotalCounts', wordMean', wordStandardDeviations', ...
                      'VariableNames', {'Word', 'TotalCount', 'wordMean', 'StandardDeviation'});
    writetable(wordTable, meansSDFile);

    fprintf('Week %d complete.\n', week);
end

fprintf('\nAll similarity matrices and frequency statistics computed.\n');
fprintf('Output files saved to:\n');
fprintf('  %scorrelation_matrices/cor_week*.csv\n', dataDir);
fprintf('  %smeans_and_sd/means_and_sd_week*.csv\n', dataDir);
