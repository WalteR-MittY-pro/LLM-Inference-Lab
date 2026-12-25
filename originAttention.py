from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F

batch_size = 64
block_size=256
max_iters=5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2

torch.manual_seed(1338)

with open('data.txt','r',encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
encode = lambda s : [stoi[c] for c in s]
decode = lambda l : ''.join([itos[i] for i in l]) # type: ignore

data = torch.tensor(encode(text),dtype=torch.long)
n=int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out 

## 定义网络结构
class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        # 分为了6个头，这里定义单个头
        # 每个头都拿到完整的输入，但是各自关注点不同，输出就各自为六分之一，最后再汇总为一个整体
        self.key = nn.Linear(n_embd,head_size)  # WQ
        self.query = nn.Linear(n_embd,head_size) # WK
        self.value = nn.Linear(n_embd,head_size) # WV
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self,x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2,-1) * C**-0.5
        ## 下三角，将未来的值标为-∞，归一化时变为0，避免被看到
        wei = wei.masked_fill(self.tril[:T,:T],float('-inf')) # type:ignore 表示每个字要从前面的各个字和自己那里，各取多少比例的信息。
        wei = F.softmax(wei,dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out # out 的每一行，就是这个 head 给当前字整理出的一份上下文信息

class MultiHeadAttention(nn.Module):
    def __init__(self, head_size, n_head):
        super().__init__()
        self.sa_head = nn.ModuleList([Head(head_size) for _ in range(n_head)]) 
        self.w_o = nn.Linear(n_embd,n_embd) # 就是 concat后的拼接 Linear
        self.dropout = nn.Dropout(dropout)
    
    def forward(self,x):
        out = torch.cat([h(x) for h in self.sa_head],dim=-1) 
        out = self.w_o(out)
        return out
    
class FeedFoward(nn.Module):
    def __init__(self,n_embd):
        super().__init__()
        self.node = nn.Sequential(
            # 进入前馈，头的概念就取消了
            # 前馈拿到的就是整个维度的输入，全部传入后，进行参数扩宽学习再收窄
            nn.Linear(n_embd,4*n_embd), 
            nn.ReLU(),
            nn.Linear(4*n_embd,n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self,x):
        return self.node(x)

# 单纯的Multiheadattention + feedfoward后，效果不好
# 需要引入新的机制，一个是残差链接，一个是LayerNorm，必须成对出现
# 残差解决梯度信息流动性，通过加法方式，让梯度能够无损传递，但是单独用残差 → 尺度失控
# LN 将累加的梯度拉回正常尺度

class Block(nn.Module):
    def __init__(self,n_embd,n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa_head = MultiHeadAttention(head_size = head_size,n_head = n_head) 
        self.ffwd = FeedFoward(n_embd=n_embd)
        self.ln1 = nn.LayerNorm(n_embd) # 这里是layerNorm 不是 Linear！
        self.ln2 = nn.LayerNorm(n_embd)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self,x):
        x = x + self.sa_head(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
    
class BigramLanguageModel(nn.Module):
    def __init__(self,n_embd,n_head):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd,n_head) for _ in range(n_layer)])
        self.layerNorm = nn.LayerNorm(n_embd) # 原始论文不明显，但是需要添加
        self.lm_head = nn.Linear(n_embd,vocab_size)
        
    # x：64 条序列，每条有 256 个字符编号
    # t = token_embedding_table(x)，(64, 256, 384)。每个字符编号查表得到 384 个特征
    # p = position_embedding_table(...)	(256, 384)	256 个位置，每个位置有 384 个特征。64 条序列共用这张表
    # logits = lm_head(z)	
    # (64，256，384) + (256，384) --lm_head-->  (64, 256, 65)	
    # 64个batch，每个batch长度是256的字符长度，每个字符的下一个字符都可能取到其他65个，表示下一个字符取到其他65个字符的分数
    def forward(self,x,targets=None):
        B, T = x.shape
        t = self.token_embedding_table(x)
        p = self.position_embedding_table(torch.arange(T),device=device)
        z = t+p
        z = self.blocks(z) # 此时的 z 被称为 Final Hidden States（最终隐藏状态，尚未经过末尾 LayerNorm）。 它还不是预测结果，而是模型用于做出预测的内部信息表示
        z = self.layerNorm(z) # 经过 n_layer 层 Transformer Block 后，残差连接不断累加信息，向量的数值分布可能发生变化,此处进行归一化
        logits = self.lm_head(z) # Logits 就是模型对词表中每一个 Token 成为下一个 Token 的原始预测分数
        
        if targets==None:
            loss = None
        else:
            # x logits 的未归一化分数了，所以这里的维度就是要从 logits取而不是z或者x了
            B,T,C = logits.shape 
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits,targets)
        return logits, loss
    
    def generate(self,x,max_tokens):
        for _ in range(max_tokens):
            x_cond = x[:,-block_size:] # 写法注意，-block_size指的是单个字符，加了冒号才是最后block_size个字符
            logits,loss = self(x_cond)
            logits = logits[:,-1,:] 
            probes = F.softmax(logits,dim=-1) # 真正把 Logits 转换为概率
            x_next = torch.multinomial(probes,num_samples=1) # 从概率中抽样
            x = torch.cat([x,x_next],dim=-1)
        return x
    
model = BigramLanguageModel(n_embd,n_head)
m = model.to(device)

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        
    x,y = get_batch('train')
    logits,loss = model(x,y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_tokens=500)[0].tolist()))