"""
Deep Learning, Assignment 3B (questions 1-5)

Run one part from the terminal, e.g.:
    py assignment3b_final.py q3
    py assignment3b_final.py q4
    py assignment3b_final.py q5
"""

import sys
import random
import torch, torch.nn as nn, torch.nn.functional as F
from data_trf import load_imdb, load_imdb_synth, load_xor

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_LEN = 256  # sequences longer than this are cut

# QUESTION 1: padding and batching
def padding(seqs, pad_idx):
    """Pad every sequence to the longest in the batch -> LongTensor (batch, time)."""
    seqs = [s[:MAX_LEN] for s in seqs] # cut sequences longer than MAX_LEN (added for q4)
    longest = max(len(s) for s in seqs) # take longest sequence

    padded = [] # empty list to collect padded sequences
    for s in seqs:
        n_missing = longest - len(s) # how many pad tokens this sequence needs
        new_seq = s + [pad_idx] * n_missing # add the pad tokens at the end
        padded.append(new_seq)
    return torch.tensor(padded, dtype=torch.long) # list of lists -> tensor of integers

def batches(x, y, bs, pad_idx, shuffle=True):
    """Sort by length, cut into batches of bs, pad each batch, return them in random order."""
    order = sorted(range(len(x)), key=lambda i: len(x[i])) # shortest first
    x = [x[i] for i in order]
    y = [y[i] for i in order]

    starts = list(range(0, len(x), bs)) # first index of each batch
    if shuffle:
        random.shuffle(starts)

    all_batches = [] # empty list to collect batches
    for i in starts:
        xb = padding(x[i:i + bs], pad_idx) # padded input batch
        yb = torch.tensor(y[i:i + bs], dtype=torch.long) # labels
        all_batches.append((xb, yb))
    return all_batches


# QUESTION 2-3: baseline model with a choice of global pool
class Model(nn.Module):
    def __init__(self, vocab_size, numcls, emb=300, pool='mean'):
        super().__init__()
        self.pool = pool # 'mean', 'max' or 'select'
        self.embedding = nn.Embedding(vocab_size, emb) # vocab_size = len(i2w)
        self.fc = nn.Linear(emb, numcls) # scores per class

    def forward(self, x):
        x = self.embedding(x) # (b, t, 300)

        if self.pool == 'mean':
            x = x.mean(dim=1) # average over time
        elif self.pool == 'max':
            x = x.max(dim=1)[0] # per-dimension max over time
        elif self.pool == 'select':
            x = x[:, 0, :] # first vector only
        return self.fc(x)# (b, numcls)


# QUESTION 4: baseline + one layer of self-attention
class AttentionModel(nn.Module):
    def __init__(self, vocab_size, numcls, emb=300, pool='max'):
        super().__init__()
        self.pool = pool
        self.embedding = nn.Embedding(vocab_size, emb)
        self.fc = nn.Linear(emb, numcls)

    def forward(self, x):
        x = self.embedding(x)                           

        w = torch.bmm(x, x.transpose(1, 2)) # (b, t, t) dot products of all token pairs
        w = F.softmax(w, dim=2) # each row sums to 1
        x = torch.bmm(w, x) # (b, t, e) weighted sums of the inputs

        if self.pool == 'mean':
            x = x.mean(dim=1)
        elif self.pool == 'max':
            x = x.max(dim=1)[0]                          
        elif self.pool == 'select':
            x = x[:, 0, :]
        return self.fc(x)


# Training for q3, q4, and q5
def load(name):
    if name == 'imdb':  return load_imdb(final=False)
    if name == 'synth': return load_imdb_synth()
    if name == 'xor':   return load_xor()

@torch.no_grad()
def evaluate(model, x, y, pad_idx):
    model.eval()
    correct = 0
    for xb, yb in batches(x, y, 512, pad_idx, shuffle=False): 
        preds = model(xb.to(DEV)).argmax(dim=1).cpu()
        correct += (preds == yb).sum().item()
    return correct / len(x)

def run(dataset, pool='mean', lr=1e-3, bs=256, epochs=5, seed=0, attention=False):
    """Train one model on one dataset and print validation accuracy after every epoch.
    attention=False -> baseline Model (Q3), attention=True -> AttentionModel (Q4/Q5)."""
    torch.manual_seed(seed); random.seed(seed)
    (xtr, ytr), (xva, yva), (i2w, w2i), numcls = load(dataset)
    pad = w2i['.pad']
    ModelClass = AttentionModel if attention else Model
    model = ModelClass(len(i2w), numcls, 300, pool).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(epochs):
        model.train()
        for xb, yb in batches(xtr, ytr, bs, pad):
            loss = F.cross_entropy(model(xb.to(DEV)), yb.to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = evaluate(model, xva, yva, pad)
        print(f'{dataset} pool={pool} attn={attention} lr={lr} bs={bs} seed={seed} '
              f'epoch {ep+1}: val acc {acc:.3f}')
    return acc

# EXPERIMENTS
def question3():
    """Baseline model, all datasets x all three pools."""
    for ds in ['imdb', 'synth', 'xor']:
        for pool in ['mean', 'max', 'select']:
            run(ds, pool=pool, epochs=5 if ds == 'imdb' else 3)

def question4():
    """Self-attention model with max pool"""
    run('xor', pool='max', attention=True, epochs=3)

def question5():
    """Run on all three data sets. Run self-attention, select pool. Tune lr, bs,epochs mostly on synth and xor."""
    run('synth', pool='select', attention=True, lr=0.001, bs=32, epochs=30)
    run('xor',   pool='select', attention=True, lr=0.001, bs=32, epochs=30)
    run('imdb',  pool='select', attention=True, lr=0.001, bs=64, epochs=5) # no tuning needed

if __name__ == '__main__':
    parts = {'q3': question3, 'q4': question4, 'q5': question5}
    wanted = sys.argv[1:]
    if not wanted:
        print('Usage: py assignment3b_final.py q3 | q4 | q5')
    for name in wanted:
        parts[name]()