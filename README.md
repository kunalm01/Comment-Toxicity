# Comment toxicity classifier

**For anyone exploring comment moderation: it reads a comment and says which of six kinds of abuse it contains.**

There is no live app, screenshot or score here. The model has to be trained on Kaggle data first, and the saved notebook has no scores for the current train and test split.

## How it works

```mermaid
flowchart TB
    D["<b>Data</b><br/>100,000<br/>Wikipedia comments"] --> P["<b>Prepare</b><br/>words to numbers<br/>split 70 / 20 / 10"]
    P --> M["<b>Model</b><br/>reads each comment<br/>in both directions"]
    M --> R["<b>Result</b><br/>6 yes/no labels"]
    R --> G["<b>Demo</b><br/>a text box<br/>in the browser"]
```

## What it answers

One example the notebook kept from an earlier training run, for the comment "You freaking suck!":

| toxic | severe toxic | obscene | threat | insult | identity hate |
|---|---|---|---|---|---|
| **yes** | no | **yes** | no | **yes** | no |

## The design decision

Each of the six labels gets its own yes or no, instead of the model picking a single category. One comment can be both obscene and an insult, or none of the six.

## Limits

- **No accuracy figure.** An earlier run mixed training comments into the test set, so its scores were removed. The code is fixed but has not been run again.
- The word list is built from all 100,000 comments, including the ones used for testing.
- Most comments are not toxic, so plain accuracy would look high even for a poor model. Judge it by precision and recall.
- The word list is not saved with the model, so the demo works only in the same run that trained it.

## Run it

Python 3.9 to 3.11. Download `train.csv` from the [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) on Kaggle (free account, accept the rules) and put it in this folder.

```bash
pip install -r requirements.txt
python comment_toxicity.py
```

<details>
<summary>Colab, data location and the model</summary>

[`Comment_Toxicity.ipynb`](Comment_Toxicity.ipynb) is the same code, written for Google Colab with a GPU. Training takes several minutes per epoch there and much longer on a CPU. To keep the data elsewhere, set `TOXICITY_DATA=/path/to/train.csv`.

The demo starts with `share=True`, which creates a temporary **public** link.

**Model.** Each comment becomes 1,800 word ids, then goes through an embedding, a bidirectional LSTM and three dense layers to six sigmoid outputs, trained with binary cross-entropy for 5 epochs.

</details>
