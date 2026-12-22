# Zero-layer transformer

Trained a zero-layer transformer on the LaTeX source of the ATLAS Higgs boson discovery paper. The model consists of two matrices, an embedding and an unembedding, implemented in NumPy with cross-entropy loss:

$$z=W^{(U)}W^{(E)}x.$$

There is no attention or dependence on previous tokens beyond the current input token. The model learns bigram statistics.

## Predictions

![Five most probable next tokens for three inputs](figures/next-token-probabilities.png)

For the input tokens `Hi`, `##oso` and `##ua`, the most probable next tokens in the saved model are `##ggs`, `##n` and `##rk`, respectively. The probabilities are 0.038%, 0.022% and 0.0038%. The examples come from the training text and the probabilities are quite low.

## Code

~~~sh
pip install -r requirements.txt
python network4.py path/to/TheATLASJulyPaper.tex
python test.py
~~~

The training script uses the `bert-base-cased` tokenizer and saves `trained.npz`. Training on the full paper can use several GB of memory because the tokens are represented by dense one-hot vectors.

PHY359, University of Toronto. Text source: [ATLAS Collaboration (2012), arXiv:1207.7214](https://arxiv.org/abs/1207.7214).
