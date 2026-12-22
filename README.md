# Zero-layer transformer

A NumPy next-token model trained on the LaTeX source of the ATLAS Higgs discovery paper. It uses a token embedding and an unembedding, without attention or context beyond the current token. The result is a low-rank bigram model.

```sh
pip install -r requirements.txt
python network4.py path/to/TheATLASJulyPaper.tex
python test.py
```

The training script uses the bert-base-cased tokenizer and saves the weights in `trained.npz`. The test script prints the five most likely next tokens for three example inputs. In the saved checkpoint, `##ggs`, `##n`, and `##rk` ranked first after `Hi`, `##oso`, and `##ua` respectively, though the absolute probabilities were low. In the saved checkpoint, ##ggs, ##n and ##rk ranked first after Hi, ##oso and ##ua respectively (with low absolute probabilities). Training on the full source is memory-intensive.

Based on PHY359 coursework at U of T. Text source: [ATLAS Collaboration (2012), arXiv:1207.7214](https://arxiv.org/abs/1207.7214).
