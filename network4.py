import numpy as np
from transformers import AutoTokenizer



class Network:
    def __init__(self, dv, dh):

        self.W1 = np.random.randn(dh, dv) / np.sqrt(dv)
        self.W2 = np.random.randn(dv, dh) / np.sqrt(dh)
    def feedforward(self, x):
        h = self.W1 @ x
        z = self.W2 @ h
        return h, z

    def softmax(self, z):
        s = -z - np.max(-z)
        return np.exp(s) / np.sum(np.exp(s))
    def log_softmax(self, z):
        s = -z - np.max(-z)
        return s - np.log(np.sum(np.exp(s)))



    def CE(self, z, y):
        q = self.softmax(z)
        return q, -(y @ self.log_softmax(z))

    def partial_L_by_z(self, z, y):
        return y - self.softmax(z)


    def partial_L_by_W1(self, W2, x, z, y):

        return np.outer(W2.T @ (self.partial_L_by_z(z, y)), x.T)

    def partial_L_by_W2(self, W1, x, z, y):
        return np.outer(self.partial_L_by_z(z, y), (W1 @ x).T)

    def update_param(self, learningRate, W1, W2, data):
        sumW1 = 0
        sumW2 = 0
        sumCE = 0
        for x, y, h, z in data:
            q, CE = self.CE(z, y)
            partialW1 = self.partial_L_by_W1(W2, x, z, y)
            partialW2 = self.partial_L_by_W2(W1, x, z, y)
            sumW1 += partialW1
            sumW2 += partialW2
            sumCE += CE
        avgCE = sumCE / len(data)
        avgpartialW1 = sumW1 / len(data)
        avgpartialW2 = sumW2 / len(data)
        delW1 = - learningRate * avgpartialW1
        delW2 = - learningRate * avgpartialW2
        W1 += delW1
        W2 += delW2
        return avgCE

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train a zero-layer next-token model")
    parser.add_argument("corpus", nargs="?", default="data/TheATLASJulyPaper.tex")
    args = parser.parse_args()
    with open(args.corpus, "r", encoding="utf-8") as f:
        sequence = f.read()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
    # sequence = "Using a Transformer network is simple"
    training_pairs = []

    batch_size = 128
    learningRate = 0.1
    dv = len(tokenizer)
    dh = 100
    net = Network(dv, dh)
    tokens = tokenizer.tokenize(sequence)
    id = tokenizer.convert_tokens_to_ids(tokens)
    print("Tokenization finished:", len(id), flush=True)
    for i in range(len(id) - 1):
        x = np.zeros(dv)
        y = np.zeros(dv)
        x[id[i]] = 1
        y[id[i + 1]] = 1
        training_pairs.append((x, y))
    print("Training pairs ready", flush=True)


    # print(tokens)

    loss = []
    epochs = 10
    for epoch in range(epochs):
        np.random.shuffle(training_pairs)

        for i in range(0, len(training_pairs), batch_size):
            data = []
            for x, y in training_pairs[i: i + batch_size]:
                h, z = net.feedforward(x)
                data.append((x, y, h, z))
            batch_loss = net.update_param(learningRate, net.W1, net.W2, data)
            loss.append(batch_loss)
            print(
                "Batch:", i // batch_size + 1,
                "Loss:", batch_loss,
                flush=True)
        print("epoch", epoch, "finished")

    np.savez("trained.npz", W1 = net.W1, W2 = net.W2)




