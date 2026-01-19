# Part-of-Speech Tagging using Hidden Markov Models (HMM)

This project implements a Part-of-Speech (POS) tagger using Hidden Markov Models and the Viterbi algorithm. The tagger is trained on the Wall Street Journal (WSJ) corpus and achieves high accuracy by modeling tag sequences and handling unknown words through morphological analysis.

## Overview

The POS tagger uses a Hidden Markov Model approach where:
- **Hidden states**: POS tags (what we want to predict)
- **Observations**: Words (what we can see)
- **Transition probabilities**: P(tag_i | tag_{i-1}) - probability of tag given previous tag
- **Emission probabilities**: P(word | tag) - probability of word given tag

The Viterbi algorithm finds the most likely sequence of tags given a sequence of words.

## Features

- **HMM-based POS Tagging**: Uses transition and emission probability matrices to model tag sequences
- **Viterbi Algorithm**: Implements dynamic programming to find the optimal tag sequence
- **Unknown Word Handling**: Classifies out-of-vocabulary words using:
  - Character patterns (digits, punctuation, capitalization)
  - Morphological suffixes (noun, verb, adjective, adverb endings)
- **Baseline Comparison**: Includes Most Frequent Tag (MFT) baseline for comparison
- **Laplace Smoothing**: Prevents zero probabilities for unseen transitions and emissions

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup

1. Clone this repository:
```bash
git clone https://your-repository-url-here
cd POS
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

The requirements include:
- numpy
- pandas

## Data Files

The project requires the following data files:

- `WSJ_02-21.pos`: Training corpus (~989,861 lines)
  - Format: Each line contains `word\tTAG\n` where TAG is the part-of-speech tag
  - Empty lines indicate sentence boundaries
  
- `WSJ_24.pos`: Test corpus with ground truth POS tags (~34,200 lines)
  - Used for evaluating model accuracy
  
- `test.words`: Test corpus words only (without tags)
  - Used for making predictions
  
- `hmm_vocab.txt`: Vocabulary file
  - Contains all words from training corpus plus special tokens:
    - `--unk--`: Generic unknown word
    - `--unk_noun--`: Unknown word classified as noun
    - `--unk_verb--`: Unknown word classified as verb
    - `--unk_adj--`: Unknown word classified as adjective
    - `--unk_adv--`: Unknown word classified as adverb
    - `--unk_digit--`: Unknown word containing digits
    - `--unk_punct--`: Unknown word containing punctuation
    - `--unk_upper--`: Unknown word with uppercase letters
    - `--n--`: Sentence boundary marker
    - `--s--`: Sentence start tag

## Usage

### Running the Notebook

Open and run the Jupyter notebook:

```bash
jupyter notebook part_of_speach.ipynb
```

The notebook executes in the following order:

1. **Data Loading**: Loads training corpus, vocabulary, and test data
2. **Preprocessing**: Converts words to vocabulary-mapped tokens
3. **Frequency Counting**: Builds transition and emission count dictionaries
4. **Matrix Creation**: Creates transition matrix A and emission matrix B with smoothing
5. **Viterbi Initialization**: Initializes probability and path matrices
6. **Forward Pass**: Computes best path probabilities for all words
7. **Backward Pass**: Reconstructs optimal tag sequence
8. **Evaluation**: Computes accuracy on test set

### Expected Results

- **Baseline (MFT) Accuracy**: ~0.9253 (92.53%)
- **HMM + Viterbi Accuracy**: ~0.9531 (95.31%)

The HMM approach performs better because it considers tag sequences and context, not just individual word-tag frequencies.

## How It Works

### 1. Data Preprocessing

The `preprocess()` function:
- Maps known words to their vocabulary indices
- Replaces unknown words with appropriate `--unk_*--` tokens based on morphological analysis
- Handles sentence boundaries using `--n--` markers

### 2. Unknown Word Classification

The `assign_unk()` function classifies unknown words by checking:
1. **Digits**: Words containing numbers → `--unk_digit--`
2. **Punctuation**: Words with punctuation → `--unk_punct--`
3. **Capitalization**: Words with uppercase → `--unk_upper--`
4. **Suffixes**: 
   - Noun suffixes (action, age, ance, cy, dom, etc.) → `--unk_noun--`
   - Verb suffixes (ate, ify, ise, ize) → `--unk_verb--`
   - Adjective suffixes (able, ese, ful, ic, ive, etc.) → `--unk_adj--`
   - Adverb suffixes (ward, wards, wise) → `--unk_adv--`
5. **Default**: Generic → `--unk--`

### 3. Building Probability Matrices

#### Transition Matrix A

- **A[i,j]** = P(tag_j | tag_i) = probability of transitioning from tag_i to tag_j
- **Formula**: A[i,j] = (count(tag_i → tag_j) + alpha) / (count(tag_i) + alpha × num_tags)
- Uses Laplace smoothing (alpha = 0.001) to prevent zero probabilities

#### Emission Matrix B

- **B[i,j]** = P(word_j | tag_i) = probability of word_j being emitted by tag_i
- **Formula**: B[i,j] = (count(tag_i, word_j) + alpha) / (count(tag_i) + alpha × num_words)
- Ensures rare word-tag combinations have non-zero probability

### 4. Viterbi Algorithm

The algorithm consists of three steps:

#### Step 1: Initialization
- Initialize `best_probs[i, j]`: log probability of best path ending at tag i for word j
- Initialize `best_paths[i, j]`: previous tag index in best path
- For first word: compute P(tag_i | START) × P(word_0 | tag_i) using log probabilities

#### Step 2: Forward Pass
- For each word position i and each tag j:
  - Find best previous tag k that maximizes path probability
  - Formula: `best_probs[j, i] = max_k [best_probs[k, i-1] + log(A[k,j]) + log(B[j, word_i])]`
- Store best probability and path for each (tag, position) pair

#### Step 3: Backward Pass (Backtracking)
- Find best tag for last word (highest probability)
- Follow `best_paths` backwards to reconstruct full tag sequence
- Returns optimal tag sequence that maximizes P(tags | words)

## Model Architecture

The model uses:
- **46 POS tags** (states) including: DT, NN, NNS, VB, VBD, VBG, VBN, VBP, VBZ, JJ, JJR, JJS, RB, RBR, RBS, IN, TO, CC, CD, PRP, PRP$, and more
- **Vocabulary size**: ~24,000+ words
- **Smoothing parameter**: alpha = 0.001 (Laplace/additive smoothing)

## Performance

The HMM + Viterbi approach achieves:
- **Accuracy**: 95.31% on WSJ_24 test corpus
- **Improvement**: ~2.78% over baseline MFT approach (92.53%)

This improvement demonstrates the value of modeling tag sequences and context rather than relying solely on word-tag frequency.

## File Structure

```
POS/
├── part_of_speach.ipynb    # Main Jupyter notebook with implementation
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── WSJ_02-21.pos          # Training corpus
├── WSJ_24.pos             # Test corpus with ground truth
├── test.words             # Test corpus words only
├── hmm_vocab.txt          # Vocabulary file
└── venv/                  # Virtual environment (if created)
```

## Key Functions

- `preprocess(vocab, data_fp)`: Preprocesses text and maps to vocabulary tokens
- `assign_unk(tok)`: Classifies unknown words into categories
- `get_word_tag(line, vocab)`: Extracts word and tag from corpus line
- `create_dictionaries(training_corpus, vocab)`: Builds frequency dictionaries
- `create_transition_matrix(alpha, tag_counts, transition_counts)`: Creates transition matrix A
- `create_emission_matrix(alpha, tag_counts, emission_counts, vocab)`: Creates emission matrix B
- `initialize(states, tag_counts, A, B, corpus, vocab)`: Initializes Viterbi matrices
- `viterbi_forward(A, B, test_corpus, best_probs, best_paths, vocab)`: Forward pass
- `viterbi_backward(best_probs, best_paths, corpus, states)`: Backward pass
- `compute_accuracy(pred, y)`: Computes prediction accuracy
- `predict_pos(prep, y, emission_counts, vocab, states)`: Baseline MFT prediction

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request with your suggested changes.

## License

[Specify your license here]

## References

- Hidden Markov Models for POS tagging
- Viterbi algorithm for sequence decoding
- Wall Street Journal corpus (Penn Treebank)
