---
title: "Building an LLM from Scratch – Part 2: Self-Attention"
date: 2026-12-24
permalink: /posts/llm-from-scratch-part-2/
excerpt: "Part 3: Self-Attention"
tags:
  - llm
  - pytorch
  - from-scratch
  - machine-learning
---

# Building an LLM from Scratch: Self-Attention

Right now we reach the heart and core of modern LLMs. For me, this is the most important and coolest part of all.

## Scaled Dot-Product Attention

We're going to implement the scaled dot-product attention, which the paper *Attention Is All You Need* (2017) describes as follows:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

## What do Q, K and V mean?

$$Q$$, $$K$$ and $$V$$ stand for **Q**uery, **K**ey and **V**alue. The terminology is borrowed from databases and search systems.

You can think about it this way: each token's query is compared with the keys of all tokens, including its own. The dot products are scores, and softmax turns each row of scores into weights.

$$
\operatorname{softmax}(\boldsymbol{x}) = \frac{1}{\sum_{j=1}^{n}{e^{x_j}}}\left(e^{x_1}, \ldots, e^{x_n}\right) \qquad \boldsymbol{x} \in \mathbb{R}^n
$$

A good property of softmax is that it turns any vector into a probability vector: every entry is positive and they all add up to 1. For example:

$$
\operatorname{softmax}(1, 2, 3) \approx (0.090,\ 0.245,\ 0.665)
$$

The weights form the attention matrix. Multiplying it by $$V$$ gives one **context vector** per token, which is a weighted average of the value vectors.

Let's see it in code. Consider our inputs as a list of embedded tokens, one per row:

```python
import torch
from torch import nn

torch.manual_seed(0)

# 5 tokens, each one embedded with d_model = 3
inputs = torch.randn(5, 3)

# Each of the 5 tokens acts as a query
Q = K = V = inputs
d_k = K.shape[-1]
scores = Q @ K.T                                    # (5, 5)
weights = torch.softmax(scores / d_k**0.5, dim=-1)  # each row sums to 1
context = weights @ V                               # (5, 3)
print(context)
```

```
tensor([[ 1.2998, -0.3403, -1.9735],
        [ 0.9618, -0.4529, -1.6778],
        [ 0.4505,  0.1794, -1.3098],
        [ 0.1416, -0.1882, -0.8685],
        [-0.1528,  0.5789, -1.0928]])
```

## But why does that work?

Each entry of $$QK^T$$ is the inner product between a query and a key:

$$
\langle v, w \rangle = \|v\| \|w\| \cos \theta
$$

If $$v$$ and $$w$$ point in similar directions, $$\theta$$ is close to $$0$$ and $$\cos \theta \approx 1$$. If they point in opposite directions, $$\theta$$ is close to $$\pi$$ and $$\cos \theta \approx -1$$. If they are perpendicular, the product is 0.

So the score tells us how well two vectors match. Keep in mind that it also depends on their lengths, not only on the angle between them.

### But why that $$\frac{1}{\sqrt{d_k}}$$?

First, what is $$d_k$$? We have $$K \in M_{n \times d_k}(\mathbb{R})$$, where $$n$$ is the number of tokens and $$d_k$$ is the size of each key vector.

The paper says: "We suspect that for large values of $$d_k$$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients."

The paper also gives an intuition. If the components of $$q$$ and $$k$$ are independent, with mean 0 and variance 1, then $$q \cdot k$$ has variance $$d_k$$. Dividing by $$\sqrt{d_k}$$ brings the variance back to $$1$$.

## All good, but how will the model be trained?

So far there is nothing to learn. For this we introduce three weight matrices, $$W_Q$$, $$W_K$$ and $$W_V$$. With $$X$$ being our input matrix, we redefine:

$$
\begin{align*}
    Q &= X W_Q \\
    K &= X W_K \\
    V &= X W_V
\end{align*}
$$

Now there are weights for the model to train. $$X$$ is the output of the previous layer (for the first layer, the embeddings).

```python
torch.manual_seed(0)

W_q, W_k, W_v = torch.rand(3, 3, 5)

Q = inputs @ W_q
K = inputs @ W_k
V = inputs @ W_v

d_k = K.shape[-1]
scores = Q @ K.T
weights = torch.softmax(scores / d_k**0.5, dim=-1)
context = weights @ V
print(weights)
print(context.shape)
```

```
tensor([[0.1927, 0.2420, 0.1607, 0.2236, 0.1810],
        [0.1423, 0.4857, 0.0386, 0.2160, 0.1173],
        [0.1981, 0.0902, 0.3894, 0.1342, 0.1881],
        [0.1767, 0.3638, 0.0800, 0.2188, 0.1607],
        [0.2972, 0.2170, 0.1856, 0.1351, 0.1650]])
torch.Size([5, 5])
```

## Creating the model to train

Now let's implement self-attention as a PyTorch module:

```python
class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_q, self.W_k, self.W_v = (nn.Linear(d_in, d_out, bias=False) for _ in range(3))

    def forward(self, x):
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = Q @ K.transpose(-2, -1)
        weights = torch.softmax(scores / K.shape[-1]**0.5, dim=-1)
        return weights @ V

attention = SelfAttention(d_in=3, d_out=3)
print(attention(inputs))
```

```
tensor([[ 0.2184, -0.3207,  0.1268],
        [ 0.1670, -0.3105,  0.1292],
        [ 0.1518, -0.3795,  0.3806],
        [ 0.0917, -0.3475,  0.3226],
        [ 0.0989, -0.3600,  0.3799]], grad_fn=<MmBackward0>)
```

## Causal attention

Our goal is a model that predicts the next token based on the previous ones. During training it sees the whole sentence at once, so without any care a token could look at the very token it is supposed to predict. That's cheating: when the model generates text, the future doesn't exist yet. So we hide the future tokens.

We want the weights to look like this:

$$
W = \begin{bmatrix}
    w_{11} & 0      & 0      & \ldots & 0 \\
    w_{21} & w_{22} & 0      & \ldots & 0 \\
    w_{31} & w_{32} & w_{33} & \ldots & 0 \\
    \vdots & \vdots & \vdots & \ddots & \vdots  \\
    w_{n1} & w_{n2} & w_{n3} & \ldots & w_{nn}
\end{bmatrix}
$$

The trick is to set every score above the main diagonal to $$-\infty$$, so that softmax turns them into zeros:

```python
Q, K = inputs @ W_q, inputs @ W_k
scores = Q @ K.transpose(-2, -1)
n = scores.shape[0]  # number of tokens
mask = torch.triu(torch.ones(n, n), diagonal=1)
masked = scores.masked_fill(mask.bool(), -torch.inf)
weights = torch.softmax(masked / K.shape[-1]**0.5, dim=-1)
print(weights)
```

```
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.2266, 0.7734, 0.0000, 0.0000, 0.0000],
        [0.2923, 0.1331, 0.5746, 0.0000, 0.0000],
        [0.2105, 0.4334, 0.0953, 0.2607, 0.0000],
        [0.2972, 0.2170, 0.1856, 0.1351, 0.1650]])
```

And here is the module with the mask. It also applies **dropout**, which randomly zeroes some weights during training to reduce overfitting (it's turned off by default here).

```python
class CausalAttention(nn.Module):
    # context_length is the maximum number of tokens
    def __init__(self, d_in, d_out, context_length, dropout=0.0):
        super().__init__()
        self.W_q, self.W_k, self.W_v = (nn.Linear(d_in, d_out, bias=False) for _ in range(3))
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        num_tokens = x.shape[-2]
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = Q @ K.transpose(-2, -1)
        scores = scores.masked_fill(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )
        weights = torch.softmax(scores / K.shape[-1]**0.5, dim=-1)
        weights = self.dropout(weights)
        return weights @ V

ca = CausalAttention(d_in=3, d_out=3, context_length=5)
print(ca(inputs))
```

```
tensor([[-0.6600,  1.3164,  1.3901],
        [-0.7349,  1.2835,  0.9138],
        [-0.4867,  0.8636,  0.8980],
        [-0.3678,  0.5943,  0.4817],
        [-0.3722,  0.4274,  0.5026]], grad_fn=<MmBackward0>)
```
