"""Small supervised transformer with a learned position embedding and CLS pooling."""
import re
from collections import Counter
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, size, classes):
        super().__init__()
        self.words = nn.Embedding(size, 64, padding_idx=0)
        self.position = nn.Embedding(64, 64)
        self.block = nn.TransformerEncoderLayer(64, 4, 128, dropout=.1, batch_first=True)
        self.output = nn.Linear(64, classes)

    def forward(self, tokens):
        states = self.words(tokens) + self.position(torch.arange(tokens.size(1)))
        return self.output(self.block(states, src_key_padding_mask=tokens.eq(0))[:,0])


def fit_encoder(train, labels, test, classes, root):
    torch.manual_seed(41)
    torch.set_num_threads(3)
    def words(t):
        return re.findall(r"[a-z]+|\d+", t.lower())[:63]
    counts = Counter(w for t in train for w in words(t))
    vocab = {w:i+3 for i,(w,n) in enumerate(counts.most_common()) if n >= 2}
    def tokenize(texts):
        rows = [[2]+[vocab.get(w,1) for w in words(t)] for t in texts]
        return torch.tensor([r+[0]*(64-len(r)) for r in rows])
    x, y = tokenize(train), torch.tensor([classes.index(s) for s in labels])
    model = Encoder(max(vocab.values())+1,len(classes))
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    weights = y.bincount(minlength=len(classes)).clamp_min(1).float().rsqrt()
    for _ in range(10):
        for batch in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x[batch]), y[batch],weight=weights).backward()
            opt.step()
    torch.save(dict(weights=model.state_dict(),vocab=vocab,classes=classes),root/"encoder.pt")
    model.eval()
    with torch.no_grad():
        return [classes[i] for batch in tokenize(test).split(64) for i in model(batch).argmax(1)]
