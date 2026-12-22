# Zero-layer transformer

I trained a NumPy next-token model on the LaTeX source of the ATLAS Higgs discovery paper. It only learns an embedding and an unembedding. With no attention or context beyond the current token, it acts like a low-rank bigram model.

## What it learned

All three expected continuations ranked first: `Hi` → `##ggs`, `##oso` → `##n`, and `##ua` → `##rk`. Their probabilities were just 0.038%, 0.022%, and 0.0038%. The model picked up the patterns, but its predictions were far from confident.

![Top five continuations after each of three WordPiece tokens.](figures/next-token-probabilities.png)

Each panel has its own probability scale. These examples are from the training text, not held-out data.

## Run it

```sh
pip install -r requirements.txt
python network4.py path/to/TheATLASJulyPaper.tex
python test.py
```

Training uses the `bert-base-cased` tokenizer and saves `trained.npz`. The full paper uses a lot of memory because the inputs are dense one-hot vectors.

Based on PHY359 coursework at U of T. Text: [ATLAS Collaboration (2012), arXiv:1207.7214](https://arxiv.org/abs/1207.7214).
