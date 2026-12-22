import network4
import numpy as np
from transformers import AutoTokenizer

saved = np.load("trained.npz")
for name in ["W1", "W2"]:
    W = saved[name]
    print(name, W.shape, "all finite:", np.isfinite(W).all())
dh, dv = saved["W1"].shape
net = network4.Network(dv, dh)

net.W1 = saved["W1"]
net.W2 = saved["W2"]

words = ["Hi", "A"]

for word in words:
    print(word)
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
    tokens = tokenizer.tokenize(word)
    id1 = tokenizer.convert_tokens_to_ids(tokens)

    x = np.zeros(dv)
    x[id1[0]] = 1
    h, z = net.feedforward(x)
    q = net.softmax(z)
    indices  = np.argsort(q)[-5:][::-1]
    top_tokens = tokenizer.convert_ids_to_tokens(indices.tolist())
    for token, index in zip(top_tokens, indices):
        print(token, q[index])





