# Toxic Comment Classification Project

## Overview

This project provides a comprehensive approach to toxic comment classification using multiple machine learning and deep learning techniques. It leverages traditional shallow classifiers (Logistic Regression, Decision Trees, SVM, KNN), deep learning models (RNNs, LSTMs, Bidirectional RNN/LSTM), and transformer-based models (BERT). The dataset used is the Jigsaw Toxic Comment Classification Challenge dataset, which contains comments labeled for various types of toxicity.

## Project Structure

`deep_learning_models.ipynb`: RNN, LSTM, Bidirectional RNN/LSTM, data cleaning, embedding, and evaluation.
`shallow_classifiers.ipynb`: Logistic Regression, Decision Tree, SVM, KNN, TF-IDF, and evaluation.
`bert_transformer_model.ipynb`: BERT transformer-based toxicity classification, data cleaning, training, evaluation, and predictions.
`project_report.pdf`: Final project report summarizing methodology, results, and conclusions.

## Data

- **Source**: Jigsaw Toxic Comment Classification Challenge
- **Files**: `train.csv`, `test.csv`, `test_labels.csv`
- **Labels**: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`

## Notebooks

### 1. Deep Learning Models (`deep_learning_models.ipynb`)

- Data loading and cleaning (removal of unused labels, normalization, stopword removal, etc.)
- Embedding using Word2Vec and GPT-based embeddings.
- Balancing the dataset for toxic/non-toxic comments.
- Implementation and comparison of:
  - Vanilla RNN
  - Vanilla LSTM
  - Bidirectional RNN/LSTM (single and multi-layer)
- Evaluation using multilabel confusion matrices, accuracy, precision, recall, and F1-score for each class.
- Insights on model performance and overfitting.

### 2. Shallow Classifiers (`shallow_classifiers.ipynb`)

- Data loading and cleaning (custom text cleaning, TF-IDF vectorization).
- Handling class imbalance by undersampling.
- Implementation and evaluation of:
  - Logistic Regression (one model per label)
  - Decision Tree
  - SVM
  - KNN
- Visualization of top TF-IDF words per class.
- Confusion matrices and micro-average metrics.
- Sample predictions on custom sentences.

### 3. BERT Transformer Model (`bert_transformer_model.ipynb`)

- Data loading and cleaning (normalization, punctuation/number removal, URL removal).
- Handling class imbalance by sampling.
- Tokenization using BERT tokenizer.
- Training BERT for multi-label classification (6 toxicity labels).
- Evaluation using accuracy, F1-score, precision, recall.
- Saving/loading trained models and losses.
- User input prediction for toxicity labels.
- Fine-tuning by freezing BERT layers and training only the classifier head.

## Results

### Shallow Classifiers

Four classic machine learning models were evaluated: Logistic Regression, Decision Tree, Support Vector Machine (SVM), and K-Nearest Neighbours (KNN). Each model was trained on a balanced dataset, with precision and F1-score prioritized due to the imbalanced nature of the original data.

| Model               | Accuracy | Precision | Recall | F1-Score |
| ------------------- | -------- | --------- | ------ | -------- |
| Logistic Regression | 0.9633   | 0.5337    | 0.4866 | 0.4807   |
| Decision Tree       | 0.9648   | 0.4357    | 0.3867 | 0.4055   |
| SVM                 | 0.9600   | 0.5059    | 0.4970 | 0.4627   |
| KNN                 | 0.9095   | 0.2550    | 0.2373 | 0.1952   |

**Key Findings:**

- Logistic Regression achieved the highest precision and F1-score, making it the best shallow classifier for this task.
- KNN performed the worst, likely due to its sensitivity to feature scaling and high-dimensional data.
- Accuracy was high for all models, but precision and F1-score provided a more realistic measure of performance given the class imbalance.

---

### Deep Learning Models (RNNs & LSTMs)

The project explored Vanilla RNNs, LSTMs, and Bidirectional variants. The main insights were:

1. **Increasing the number of layers led to worse performance**, likely due to overfitting and overgeneralization, especially with imbalanced data.
2. **Uni-directional RNNs and LSTMs outperformed bidirectional and multi-layer models**, suggesting that exact word order is less critical for hate speech classification than the presence of certain word sequences.
3. **RNNs performed better than LSTMs** for this dataset, as LSTMs are more suited for longer sequences and context. The average tweet length was only 34 words, so LSTMs tended to overfit.

**Best Model:**  
The Vanilla RNN and Bidirectional Single RNN achieved the highest F1-scores among deep learning models, outperforming more complex architectures.

---

### Transformer-Based Model (BERT)

Two approaches were tested using BERT for multi-label classification:

- **Approach 1:** Trained the entire model (no frozen layers) for 5 epochs.

  - **Accuracy:** 0.65
  - **F1 Score:** 0.81
  - **Precision:** 0.78
  - **Recall:** 0.84
  - Training loss decreased, but validation loss increased, indicating some overfitting. Despite lower accuracy (expected for multilabel tasks), F1, precision, and recall were strong.

- **Approach 2:** Frozen all layers except the classifier head, trained for 20 epochs with scheduler and gradient clipping.
  - **Accuracy:** 0.465
  - **F1 Score:** 0.195
  - **Precision:** 0.65
  - **Recall:** 0.114
  - Performance dropped significantly, likely due to insufficient fine-tuning capacity and the challenges of multilabel prediction.

**Key Findings:**

- The unfrozen BERT model (Approach 1) was superior, especially in F1-score and recall.
- Freezing layers (Approach 2) led to underfitting and poor multilabel performance.
- BERT was able to correctly identify toxic and identity hate labels in sample predictions, outperforming other models in nuanced classification.

---

### Overall Insights

- **Model Complexity:** More complex models (deeper RNNs, LSTMs, frozen BERT) did not necessarily yield better results and often suffered from overfitting or underfitting.
- **Best Models:** Vanilla RNN, Bidirectional Single RNN, Logistic Regression, and unfrozen BERT were the top performers in their respective categories.
- **Metric Selection:** F1-score and precision are more reliable than accuracy for evaluating models

## How to Run

1. Place the dataset files (`train.csv`, `test.csv`, `test_labels.csv`) in the appropriate directory.
2. Open the notebooks in Jupyter or VS Code.
3. Run the cells sequentially to reproduce results and visualizations.
4. For BERT, ensure GPU is available for faster training.

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, seaborn, scikit-learn, tqdm
- nltk, gensim, tensorflow, keras, torch, transformers
- Jupyter Notebook or VS Code

## Report

- [`project_report.pdf`](project_report.pdf): Detailed methodology, experiments, results, and conclusions.

## Authors

- Group Name: The Cardinal Sin
- Members: Muhammad Ibrahim Farrukh, Safiullah Sarfaraz, Mustafa Abbas, Abdullah Ghani, Jawad Saeed

## License

This project is for educational purposes.
