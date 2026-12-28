# Comment Toxicity

Multi-label toxic comment classification with a bidirectional LSTM in TensorFlow/Keras, plus a small Gradio demo. Each comment gets an independent score for six labels: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`.

## Data
`train.csv` from the Kaggle [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge). It is not included here; download it from Kaggle (a free account and accepting the competition rules are required). The notebook uses the first 100,000 rows.

## How it works
1. `TextVectorization` turns each comment into a sequence of 1,800 token ids.
2. The data is shuffled once and split 70% training, 20% validation, 10% test.
3. Embedding, bidirectional LSTM and dense layers end in six sigmoid outputs, trained with binary cross-entropy for 5 epochs.
4. The test set is scored with precision, recall and binary accuracy.
5. Gradio serves a text box that returns the six labels.

## How to run
`Comment_Toxicity.ipynb` was written for Google Colab with a GPU. `comment_toxicity.py` is the same code as a script.

```bash
pip install -r requirements.txt      # Python 3.9 to 3.11
python comment_toxicity.py           # with train.csv in this folder
```

To keep the data elsewhere, set `TOXICITY_DATA=/path/to/train.csv`. In Colab, upload `train.csv` or point `TOXICITY_DATA` at a file on your Drive. Training takes several minutes per epoch on a Colab GPU and is much slower on a CPU. The demo is launched with `share=True`, which creates a temporary public link.

## Limitations
- Most comments are not toxic, so accuracy is high almost by default; precision and recall are more informative.
- The vocabulary is built from all 100,000 rows, including validation and test text.
