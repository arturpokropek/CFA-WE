%% 01_train_embeddings.m
%% Train Word2Vec embeddings on weekly Polish Twitter corpora
%%
%% Requirements: MATLAB with Text Analytics Toolbox
%%
%% Input:  data_clean_week{1-11}.parquet - Cleaned tweet data (not shared)
%% Output: Embeddings_W{1-11}.vec       - Word2Vec models
%%         documents{1-11}.txt          - Tokenized documents (not shared)
%%
%% Note: Raw tweets cannot be shared due to platform ToS.
%%       Pre-trained embeddings are provided in data/embeddings/

clear all;

%% Configuration
dataDir = '../data/';
stopWordsFile = '../data/polish.stopwords.txt';

% Read stop words
fid = fopen(stopWordsFile, 'r');
stopWords = textscan(fid, '%s', 'Delimiter', '\n');
fclose(fid);
stopWords = stopWords{1};

%% Process each week
for week = 1:11
    fprintf('Processing week %d...\n', week);

    % Read parquet data
    dataFile = sprintf('%sdata_clean_week%d.parquet', dataDir, week);
    data = parquetread(dataFile);

    % Preprocess text
    textData = data.cleaned_tweet;

    % Remove URLs
    textData = regexprep(textData, '\<http\S*\>', '', 'ignorecase');

    % Remove 'rt' at beginning of tweets
    textData = regexprep(textData, '^rt ', '', 'ignorecase');

    % Convert to lowercase
    textData = lower(textData);

    % Tokenize and clean
    documents = tokenizedDocument(textData);
    documents = removeWords(documents, stopWords);
    documents = removeShortWords(documents, 2);
    documents = removeEmptyDocuments(documents);

    % Filter documents with at least 2 tokens
    tokenCounts = doclength(documents);
    documents = documents(tokenCounts >= 2);

    % Save tokenized documents
    docFile = sprintf('%sdocuments%d.txt', dataDir, week);
    writeTextDocument(documents, docFile);

    % Train Word2Vec embedding
    emb = trainWordEmbedding(documents);

    % Save embedding
    embFile = sprintf('%sEmbeddings_W%d.vec', dataDir, week);
    writeWordEmbedding(emb, embFile);

    fprintf('Week %d complete. Vocabulary size: %d\n', week, emb.Vocabulary.numWords);
end

fprintf('All weeks processed.\n');
