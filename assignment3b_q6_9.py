"""
Deep Learning, Assignment 3B (questions 6-9)

Builds on assignment3b_final.py (questions 1-5): same padding/batching,
same training loop idea, same datasets from data_trf.py.

Run one part from the terminal, e.g.:
    python assignment3b_q6_9.py q7
    python assignment3b_q6_9.py q8
    python assignment3b_q6_9.py q9
"""

import sys, math, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from data_trf import load_imdb, load_imdb_synth, load_xor

DEV = torch.device('cuda' if torch.cuda.is_available()
                   else 'mps' if torch.backends.mps.is_available()   # Apple-silicon GPU
                   else 'cpu')
MAX_LEN = 256  # sequences longer than this are cut (as in Q4)


# ---------------------------------------------------------------------------
# Data helpers (same as Q1 in assignment3b_final.py)
# ---------------------------------------------------------------------------
def padding(seqs, pad_idx):
    """Pad every sequence to the longest in the batch -> LongTensor (batch, time)."""
    seqs = [s[:MAX_LEN] for s in seqs]
    longest = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_idx] * (longest - len(s)) for s in seqs], dtype=torch.long)


def batches(x, y, bs, pad_idx, shuffle=True):
    """Sort by length, cut into batches of bs, pad each batch, return them in random order."""
    order = sorted(range(len(x)), key=lambda i: len(x[i]))
    x = [x[i] for i in order]
    y = [y[i] for i in order]
    starts = list(range(0, len(x), bs))
    if shuffle:
        random.shuffle(starts)
    return [(padding(x[i:i + bs], pad_idx), torch.tensor(y[i:i + bs], dtype=torch.long))
            for i in starts]


def load(name):
    if name == 'imdb':  return load_imdb(final=False)
    if name == 'synth': return load_imdb_synth()
    if name == 'xor':   return load_xor()


# ---------------------------------------------------------------------------
# Simple self-attention (Q4): no parameters, no scaling, one head
# ---------------------------------------------------------------------------
class SimpleSelfAttention(nn.Module):
    def __init__(self, emb, heads=None):
        super().__init__()

    def forward(self, x):                       # x: (b, t, e)
        w = torch.bmm(x, x.transpose(1, 2))     # (b, t, t) raw dot products
        w = F.softmax(w, dim=2)                 # rows sum to one
        return torch.bmm(w, x)                  # (b, t, e)


# ---------------------------------------------------------------------------
# QUESTION 6: full multi-head self-attention
#   1. scale the dot products by 1/sqrt(per-head embedding size)
#   2. separate linear maps for keys, queries and values
#   3. k heads computed in parallel (heads are an extra batch dimension)
# ---------------------------------------------------------------------------
class SelfAttention(nn.Module):
    def __init__(self, emb, heads=6):
        super().__init__()
        assert emb % heads == 0, 'embedding size must be divisible by the number of heads'
        self.emb, self.heads = emb, heads

        self.tokeys    = nn.Linear(emb, emb, bias=False)
        self.toqueries = nn.Linear(emb, emb, bias=False)
        self.tovalues  = nn.Linear(emb, emb, bias=False)
        self.unifyheads = nn.Linear(emb, emb)   # final linear operation

    def forward(self, x, mask=None):
        """mask (optional): bool (b, t), True for real tokens, False for padding.
        Padding positions are then never attended to (used in Q9)."""
        b, t, e = x.size()
        h = self.heads
        s = e // h                               # hemb: per-head embedding size

        k = self.tokeys(x)                       # (b, t, e)
        q = self.toqueries(x)
        v = self.tovalues(x)

        # cut the embedding dimension into h chunks of size s ...
        k = k.view(b, t, h, s)                   # (b, t, h, s)
        q = q.view(b, t, h, s)
        v = v.view(b, t, h, s)

        # ... and move the heads next to the batch dimension
        k = k.transpose(1, 2)                    # (b, h, t, s)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)

        # weights from the last two dims; everything in front is a batch dim
        w = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(s)
        assert w.size() == (b, h, t, t)
        if mask is not None:                     # padding keys get weight 0 after the softmax
            w = w.masked_fill(~mask[:, None, None, :], float('-inf'))
        w = F.softmax(w, dim=-1)                 # softmax over the keys

        z = torch.matmul(w, v)                   # (b, h, t, s)
        assert z.size() == (b, h, t, s)

        z = z.transpose(1, 2).contiguous().view(b, t, e)  # (b, t, h, s) -> (b, t, e)
        return self.unifyheads(z)


ATTENTION = {'simple': SimpleSelfAttention, 'full': SelfAttention}


# ---------------------------------------------------------------------------
# QUESTION 9: transformer block
#   self-attention -> residual -> layer norm -> dropout
#   feedforward (emb -> 4*emb -> emb, ReLU) -> residual -> layer norm -> dropout
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, emb, heads=6, ff_mult=4, dropout=0.1):
        super().__init__()
        self.attention = SelfAttention(emb, heads)
        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)
        self.ff = nn.Sequential(
            nn.Linear(emb, ff_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_mult * emb, emb))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.norm1(self.attention(x, mask) + x)  # residual around self-attention
        x = self.drop(x)
        x = self.norm2(self.ff(x) + x)           # residual around feedforward
        return self.drop(x)


# ---------------------------------------------------------------------------
# One classifier for Q7, Q8 and Q9
#   embedding (+ optional position embedding)
#   -> either one self-attention layer (simple/full) or `depth` transformer blocks
#   -> global pool -> linear
# ---------------------------------------------------------------------------
class Classifier(nn.Module):
    def __init__(self, vocab_size, numcls, emb=300, attention='full', heads=6,
                 pos=False, depth=0, dropout=0.1, pool='select', cls_idx=None, mask_pad=False, pad_idx=0):
        super().__init__()
        self.pool = pool
        # Q9: mask padding tokens in the transformer blocks' self-attention
        self.mask_pad, self.pad_idx = mask_pad, pad_idx
        # Q9 option: index of a token (we use '.start') that is put in front of every
        # sequence, so the select pool reads a dedicated summary position (like BERT's [CLS])
        self.cls_idx = cls_idx
        self.embedding = nn.Embedding(vocab_size, emb)
        # Q8: position embeddings: a second embedding layer, indexed by position 0..t-1
        self.pos_embedding = nn.Embedding(MAX_LEN + 1, emb) if pos else None

        self.depth = depth
        if depth > 0:   # Q9: stack of transformer blocks
            self.body = nn.ModuleList([TransformerBlock(emb, heads, 4, dropout) for _ in range(depth)])
        else:           # Q7/Q8: a single self-attention layer
            self.body = ATTENTION[attention](emb, heads)

        self.fc = nn.Linear(emb, numcls)

    def forward(self, x):
        if self.cls_idx is not None:                            # prepend the summary token
            x = torch.cat([torch.full_like(x[:, :1], self.cls_idx), x], dim=1)
        b, t = x.size()
        mask = (x != self.pad_idx) if self.mask_pad else None   # (b, t), True = real token
        x = self.embedding(x)                                   # (b, t, e)
        if self.pos_embedding is not None:
            positions = torch.arange(t, device=x.device)        # (t,)
            x = x + self.pos_embedding(positions)[None, :, :]   # (1, t, e) broadcasts over batch

        if self.depth > 0:
            for block in self.body:                             # (b, t, e) -> (b, t, e)
                x = block(x, mask)
        else:
            x = self.body(x)                                    # (b, t, e)

        if self.pool == 'mean':
            x = x.mean(dim=1)
        elif self.pool == 'max':
            x = x.max(dim=1)[0]
        elif self.pool == 'select':
            x = x[:, 0, :]
        return self.fc(x)                                       # (b, numcls)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, x, y, pad_idx, bs=256):
    model.eval()
    correct = 0
    for xb, yb in batches(x, y, bs, pad_idx, shuffle=False):
        correct += (model(xb.to(DEV)).argmax(dim=1).cpu() == yb).sum().item()
    return correct / len(x)


def run(dataset, lr=1e-3, bs=32, epochs=10, seed=0, warmup=0, clip=None, cosine=False, wd=0.0,
        verbose=True, data=None, **model_kw):
    """Train one model, print validation accuracy after every epoch, return list of accuracies.
    model_kw go to Classifier (attention, heads, pos, depth, dropout, pool, emb, cls_idx).
    warmup: linear learning-rate warmup over this many steps (Q9).
    cosine: after the warmup, decay the learning rate to 0 with a cosine over the remaining steps (Q9).
    wd: weight decay (uses AdamW when > 0) (Q9)."""
    torch.manual_seed(seed); random.seed(seed)
    (xtr, ytr), (xva, yva), (i2w, w2i), numcls = data if data is not None else load(dataset)
    pad = w2i['.pad']
    model = Classifier(len(i2w), numcls, **model_kw).to(DEV)
    # Adam, or AdamW (decoupled weight decay) when wd > 0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd) if wd else torch.optim.Adam(model.parameters(), lr=lr)
    total = epochs * math.ceil(len(xtr) / bs)

    def schedule(i):
        if warmup and i < warmup:
            return (i + 1) / warmup
        if cosine:
            progress = (i - warmup) / max(1, total - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    accs, self_log = [], []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tot_loss, tot_correct, n = 0.0, 0, 0
        for xb, yb in batches(xtr, ytr, bs, pad):
            out = model(xb.to(DEV))
            loss = F.cross_entropy(out, yb.to(DEV))
            opt.zero_grad(); loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); sched.step()
            tot_loss += loss.item() * len(yb); tot_correct += (out.argmax(1).cpu() == yb).sum().item(); n += len(yb)
        acc = evaluate(model, xva, yva, pad)
        accs.append(acc)
        self_log.append(dict(epoch=ep + 1, train_loss=tot_loss / n, train_acc=tot_correct / n, val_acc=acc))
        if verbose:
            print(f'{dataset} {model_kw} lr={lr} bs={bs} seed={seed} epoch {ep+1}: '
                  f'train loss {tot_loss/n:.3f} train acc {tot_correct/n:.3f} | '
                  f'val acc {acc:.3f} ({time.time()-t0:.0f}s)', flush=True)
    run.log = self_log          # per-epoch train/val numbers of the last call
    return accs


# ---------------------------------------------------------------------------
# EXPERIMENTS (settings are the ones reported in the report)
# ---------------------------------------------------------------------------
def question7():
    """Simple vs full self-attention, select pool, one layer, no position embeddings."""
    for ds in ['synth', 'xor']:
        data = load(ds)
        for att in ['simple', 'full']:
            for seed in range(3):
                run(ds, data=data, attention=att, pool='select', lr=1e-3, bs=32, epochs=30, seed=seed)
        # extra: full self-attention with a single head (hits the same 0.75 ceiling as simple SA)
        for seed in range(3):
            run(ds, data=data, attention='full', heads=1, pool='select', lr=1e-3, bs=32, epochs=10, seed=seed)
    # extra: simple SA on synth at the learning rate that worked for XOR in Q8
    for seed in range(3):
        run('synth', attention='simple', pool='select', lr=1e-2, bs=16, epochs=30, seed=seed)
    data = load('imdb')
    for att in ['simple', 'full']:
        run('imdb', data=data, attention=att, pool='select', lr=1e-3, bs=64, epochs=5)


def question8():
    """Simple self-attention, select pool, XOR: tune lr and batch size, without vs with position embeddings."""
    data = load('xor')
    for pos in [False, True]:
        for lr in [1e-2, 1e-3, 1e-4]:
            for bs in [16, 64, 256]:
                for seed in range(3):
                    run('xor', data=data, attention='simple', pos=pos, pool='select',
                        lr=lr, bs=bs, epochs=20, seed=seed)


def question9():
    """3 transformer blocks + select pool on IMDb (final settings from the report)."""
    # final model: 0.859 val. accuracy after 6 epochs (best 0.866 after epoch 4) in our run
    run('imdb', depth=3, emb=144, heads=6, pos=True, dropout=0.1, pool='select', mask_pad=True,
        lr=1e-3, bs=32, epochs=6, warmup=625, cosine=True, clip=1.0)


if __name__ == '__main__':
    parts = {'q7': question7, 'q8': question8, 'q9': question9}
    wanted = sys.argv[1:]
    if not wanted:
        print('Usage: python assignment3b_q6_9.py q7 | q8 | q9')
    for name in wanted:
        parts[name]()
