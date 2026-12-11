import sys, math, random, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributions as dist
from data_trf import load_toy

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


#Question 10
@torch.no_grad()  # batch sampling musnt be part of computation grpah
def sample_batch(data, b, l):
    N = data.size(0)
    starts = torch.randint(0, N - l + 1, (b,))       # random start index per instance
    idx = starts[:, None] + torch.arange(l)[None, :]   #all positions to read
    return data[idx].long()                            

def question10():
    (train, val), (i2c, c2i) = load_toy(final=False)
    print('train size:', train.size(0), ' val size:', val.size(0), ' vocab:', len(i2c))

    b, L = 4, 32
    x = sample_batch(train, b, L + 1)      
    inputs, targets = x[:, :-1], x[:, 1:]   
    print('batch:', tuple(x.shape), ' inputs:', tuple(inputs.shape), ' targets:', tuple(targets.shape))

    decode = lambda row: ''.join(i2c[i] for i in row.tolist())
    for i in range(b):
        print(f'input  {i}: "{decode(inputs[i])}"')
        print(f'target {i}: "{decode(targets[i])}"')


#Question 11
class CausalSelfAttention(nn.Module):
    def __init__(self, emb, heads=6):
        super().__init__()
        assert emb % heads == 0
        self.emb, self.heads = emb, heads
        self.tokeys     = nn.Linear(emb, emb, bias=False)
        self.toqueries  = nn.Linear(emb, emb, bias=False)
        self.tovalues   = nn.Linear(emb, emb, bias=False)
        self.unifyheads = nn.Linear(emb, emb)

    def forward(self, x):
        b, t, e = x.size()
        h = self.heads
        s = e // h
        k = self.tokeys(x).view(b, t, h, s).transpose(1, 2)      
        q = self.toqueries(x).view(b, t, h, s).transpose(1, 2)
        v = self.tovalues(x).view(b, t, h, s).transpose(1, 2)

        w = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(s)  # (b, h, t, t), row = query, col = key

        #causal mask
        rows, cols = torch.triu_indices(t, t, offset=1, device=x.device)
        w[..., rows, cols] = float('-inf')

        w = F.softmax(w, dim=-1)                                  
        z = torch.matmul(w, v)                                    
        z = z.transpose(1, 2).contiguous().view(b, t, e)          
        return self.unifyheads(z)


class TransformerBlock(nn.Module):
    def __init__(self, emb, heads=6, ff_mult=4, dropout=0.1):
        super().__init__()
        self.attention = CausalSelfAttention(emb, heads)
        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)
        self.ff = nn.Sequential(
            nn.Linear(emb, ff_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_mult * emb, emb))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(self.attention(x) + x)  
        x = self.drop(x)
        x = self.norm2(self.ff(x) + x)         
        return self.drop(x)


class GPT(nn.Module):
    def __init__(self, vocab, emb=300, heads=6, depth=6, context=256, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab, emb)
        self.pos_embedding   = nn.Embedding(context, emb)
        self.blocks = nn.Sequential(*[TransformerBlock(emb, heads, dropout=dropout) for _ in range(depth)])
        self.toprobs = nn.Linear(emb, vocab)

    def forward(self, x):                                           
        b, t = x.size()
        positions = torch.arange(t, device=x.device)
        x = self.token_embedding(x) + self.pos_embedding(positions)[None, :, :]  
        x = self.blocks(x)                                         
        return self.toprobs(x)                                     


def lm_loss(logits, targets):
    loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='sum')
    return loss / targets.numel()


def train(model, data, steps, bs=64, context=256, lr=3e-4, warmup=1000, clip=1.0, log_every=100,
          eval_every=None, callback=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warmup)) 
    losses, gnorms = [], []
    t0 = time.time()

    model.train()
    for i in range(steps):
        x = sample_batch(data, bs, context + 1).to(DEV)
        inputs, targets = x[:, :-1], x[:, 1:]

        loss = lm_loss(model(inputs), targets)
        opt.zero_grad()
        loss.backward()
        gnorm = nn.utils.clip_grad_norm_(model.parameters(), clip)  
        opt.step()
        sched.step()

        losses.append(loss.item())
        gnorms.append(gnorm.item())
        if (i + 1) % log_every == 0:
            print(f'step {i+1:6d}  loss {sum(losses[-log_every:]) / log_every:.4f} nats/char  '
                  f'grad norm {gnorm.item():.3f}  lr {sched.get_last_lr()[0]:.2e}  '
                  f'time {time.time() - t0:.0f}s')
        if callback is not None and (i + 1) % eval_every == 0:
            callback(i + 1)
    return losses, gnorms


def plot_curves(losses, gnorms, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot(losses, lw=0.5); a1.set_xlabel('batch'); a1.set_ylabel('training loss (nats/char)')
    a2.plot(gnorms, lw=0.5); a2.set_xlabel('batch'); a2.set_ylabel('gradient norm'); a2.set_yscale('log')
    fig.tight_layout(); fig.savefig(fname, dpi=150)
    print('saved', fname)


@torch.no_grad()
def check_causal(model, vocab, t=64): #changing the last input token shouldnt change the outputs at any earlier position
    model.eval()
    x = torch.randint(0, vocab, (2, t), device=DEV)
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % vocab
    diff = (model(x)[:, :-1] - model(x2)[:, :-1]).abs().max().item()
    print(f'causality check: max change in earlier outputs = {diff:.2e} (should be 0)')


def question11():
    torch.manual_seed(0); random.seed(0)
    (train_data, val_data), (i2c, c2i) = load_toy(final=False)
    vocab = len(i2c)

    model = GPT(vocab, emb=300, heads=6, depth=6, context=256, dropout=0.1).to(DEV)
    print('device:', DEV, ' parameters:', sum(p.numel() for p in model.parameters()))
    check_causal(model, vocab)

    print(f'loss of a uniform guess: ln({vocab}) = {math.log(vocab):.3f} nats/char')
    losses, gnorms = train(model, train_data, steps=3000, bs=64, lr=3e-4, warmup=1000)
    plot_curves(losses, gnorms, 'q11_loss.png')


#Question 12
@torch.no_grad()
def val_bits(model, data, nbatches=1000, bs=64, context=256):
    model.eval()
    total = 0.0
    for _ in range(nbatches):
        x = sample_batch(data, bs, context + 1).to(DEV)
        inputs, target = x[:, :-1], x[:, -1]                
        logits = model(inputs)[:, -1, :]                    
        logp = F.log_softmax(logits, dim=-1)                
        nats = -logp.gather(1, target[:, None]).squeeze(1)  
        total += nats.sum().item()
    model.train()
    return total / (nbatches * bs) / math.log(2)         


def question12():
    torch.manual_seed(0); random.seed(0)
    (train_data, val_data), (i2c, c2i) = load_toy(final=False)
    vocab = len(i2c)
    model = GPT(vocab, emb=300, heads=6, depth=6, context=256, dropout=0.1).to(DEV)

    print(f'uniform guess: log2({vocab}) = {math.log2(vocab):.3f} bits/char')
    print(f'validation at initialization: {val_bits(model, val_data):.3f} bits/char')

    losses, gnorms = train(model, train_data, steps=3000, bs=64, lr=3e-4, warmup=1000)
    print(f'final training loss (all positions): {sum(losses[-100:]) / 100 / math.log(2):.3f} bits/char')
    print(f'validation after 3000 batches: {val_bits(model, val_data):.3f} bits/char')


#Question 13
def sample(lnprobs, temperature=1.0):

    if temperature == 0.0:
        return lnprobs.argmax()
    p = F.softmax(lnprobs / temperature, dim=0)
    cd = dist.Categorical(p)
    return cd.sample()


@torch.no_grad()
def generate(model, seed, length=200, temperature=1.0, context=256):
    model.eval()
    seq = seed.to(DEV)
    for _ in range(length):
        logits = model(seq[None, -context:])[0, -1, :]  
        nxt = sample(logits, temperature)
        seq = torch.cat([seq, nxt[None]])              
    model.train()
    return seq


def plot_q13(losses, gnorms, val_steps, val_vals, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot([l / math.log(2) for l in losses], lw=0.3, alpha=0.6, label='training (all positions)')
    a1.plot(val_steps, val_vals, 'o-', color='C3', label='validation (last position)')
    a1.set_xlabel('batch'); a1.set_ylabel('loss (bits/char)'); a1.set_yscale('log'); a1.legend()
    a2.plot(gnorms, lw=0.3); a2.set_xlabel('batch'); a2.set_ylabel('gradient norm'); a2.set_yscale('log')
    fig.tight_layout(); fig.savefig(fname, dpi=150)
    print('saved', fname)


def question13(steps=50_000, eval_every=10_000, seed_len=16, tag='q13', ntrain=100_000, save_best=False):
    torch.manual_seed(0); random.seed(0)
    (train_data, val_data), (i2c, c2i) = load_toy(ntrain=ntrain, final=False)  # val data does not depend on ntrain
    vocab = len(i2c)
    print('training characters:', train_data.size(0), ' validation characters:', val_data.size(0))
    decode = lambda seq: ''.join(i2c[i] for i in seq.tolist())
    model = GPT(vocab, emb=300, heads=6, depth=6, context=256, dropout=0.1).to(DEV)

    # one fixed seed of 16 characters from the validation data, so the samples are easy to compare
    s = torch.randint(0, val_data.size(0) - seed_len, (1,)).item()
    seed = val_data[s:s + seed_len].long()

    val_steps, val_vals = [], []
    best = {'val': float('inf'), 'step': None}
    open(f'{tag}_samples.txt', 'w', encoding='utf-8').close()

    def evaluate(step):
        v = val_bits(model, val_data, nbatches=200)    # 200 x 64 = 12 800 predictions
        out = generate(model, seed, length=200)
        text = f'[{decode(out[:seed_len])}]{decode(out[seed_len:])}'
        report = f'--- batch {step}: validation {v:.3f} bits/char\n{text}\n'
        if save_best and v < best['val']:              # Q14: keep the model from its best moment
            best['val'], best['step'] = v, step
            torch.save(model.state_dict(), f'{tag}_best.pt')
            report += f'(new best, saved {tag}_best.pt)\n'
        print(report)
        with open(f'{tag}_samples.txt', 'a', encoding='utf-8') as f:
            f.write(report + '\n')
        val_steps.append(step); val_vals.append(v)

    evaluate(0)
    losses, gnorms = train(model, train_data, steps=steps, bs=64, lr=3e-4, warmup=1000,
                           log_every=1000, eval_every=eval_every, callback=evaluate)

    torch.save(model.state_dict(), f'{tag}_model.pt')  # reuse in Q14 without retraining
    torch.save({'losses': losses, 'gnorms': gnorms, 'val_steps': val_steps, 'val_vals': val_vals},
               f'{tag}_log.pt')
    plot_q13(losses, gnorms, val_steps, val_vals, f'{tag}_curves.png')
    if save_best:
        print(f'best validation: {best["val"]:.3f} bits/char at batch {best["step"]}')


#Question 14 
#full training run with same model and settings as Q13

def question14():
    question13(steps=50_000, eval_every=1_000, tag='q14', ntrain=5_000_000, save_best=True)


if __name__ == '__main__':
    parts = {'q10': question10, 'q11': question11, 'q12': question12, 'q13': question13, 'q14': question14}
    wanted = sys.argv[1:]
    if not wanted:
        print('Usage: python assignment3b_q10_14.py q10 | q11 | q12 | q13 | q14')
    for name in wanted:
        parts[name]()
