---
title: "Building an LLM from Scratch – Part 1: Tokenization & Embeddings"
date: 2026-12-23
permalink: /posts/llm-from-scratch-part-1/
tags:
  - llm
  - pytorch
  - from-scratch
  - machine-learning
---

## Introduction

Last week I started to learn more about LLMs, and since the best way to learn is to get your hands dirty, I decided to build a smaller version of one to get a better understanding of its inner workings. In this series I plan to share what I'm currently learning, my doubts and questions, challenges and things like that. I'm not an LLM specialist.

This is part one of "Build an LLM from Scratch". Here we'll clarify what has to happen before a model can be trained to generate tokens. Before we dive deeper there are some prerequisites: some knowledge of <u>Python</u> and Linear Algebra (what a vector is and how to multiply matrices), and an idea of what an LLM (Large Language Model) is.

As you might know, an LLM is trained on text (books, articles, papers, ...), but this text can't be used in its raw format. The reason is very simple: we can't do calculations with words, so we have to find a way to transform the text into numbers. The first step is called **tokenization**, which consists of splitting the text into smaller parts (aka tokens). Tokens can be thought of as words, but they're more than that: they can also be punctuation, special characters or parts of words, which helps the LLM capture the structure of the text.

After splitting the text we still need numbers. That's where **encoding** comes in, transforming each token into a number (ID). Every distinct token gets its own ID, and a repeated token always gets the same one. Now, instead of a list of tokens, we work with a list of IDs (sometimes we also call these IDs tokens).

## Tokenization

For a concrete example in vanilla Python:

```python
text = "This is an example of a sentence that could be used to train an LLM"
text = text.lower()  # Only for simplicity, this doesn't happen in practice
tokens = text.split()  # Splits on whitespace, so punctuation stays glued to words
token_to_id = {token: i for i, token in enumerate(sorted(set(tokens)))}
token_ids = [token_to_id[token] for token in tokens]
print(token_ids)
```

Splitting into words has its limits. `"llm"` and `"llm."` become two unrelated tokens, and a word that isn't in our vocabulary has no ID at all.

### Byte-Pair Encoding

A more sophisticated process is [Byte-Pair Encoding](https://en.wikipedia.org/wiki/Byte-pair_encoding) (BPE). It starts with very small units (in GPT-2, individual bytes) and repeatedly merges the pair that appears most often next to each other in a large body of text. Each merge creates a new token. As a result, common words tend to become a single token, while rare words are split into smaller pieces, so the tokenizer can handle words it has never seen.

You can use it through a library from OpenAI called [tiktoken](https://github.com/openai/tiktoken):

```python
import tiktoken

text = "This is an example of a sentence that could be used to train an LLM"
tokenizer = tiktoken.get_encoding("gpt2")
token_ids = tokenizer.encode(text)  # these are already the IDs
```

## Embeddings

An ID is only a label: token 500 isn't "bigger" or more important than token 20. So we give each token a vector, called an **embedding**, that the model can adjust during training.

All these vectors are the rows of a matrix:

$$
E \in M_{\lvert\mathcal{V}\rvert \times d}(\mathbb{R})
$$

where $$\lvert\mathcal{V}\rvert$$ is the vocabulary size and $$d$$ is the embedding dimension. The embedding of the token with ID $$t$$ is simply row $$t$$ of $$E$$.

### Position matters

The same token gets the same row wherever it appears, but "the dog bit the man" and "the man bit the dog" don't mean the same thing. GPT-2 solves this with a second matrix $$P$$, with one vector per position. For the token $$t_i$$ at position $$i$$:

$$
x_i = E_{t_i} + P_i
$$

The paper *Attention Is All You Need* uses fixed sine and cosine functions for the positions instead, but reports nearly identical results with learned ones.

### In PyTorch

```python
import torch
from torch import nn

vocab_size = 50257     # GPT-2 vocabulary
context_length = 1024  # maximum number of tokens
d_model = 768          # embedding dimension in the smallest GPT-2

token_embedding = nn.Embedding(vocab_size, d_model)
position_embedding = nn.Embedding(context_length, d_model)

ids = torch.tensor(token_ids)             # (num_tokens,)
positions = torch.arange(len(token_ids))  # (num_tokens,)
x = token_embedding(ids) + position_embedding(positions)
print(x.shape)                            # (num_tokens, d_model)
```

Both matrices start with random values and are learned during training. The matrix $$X$$, with one row $$x_i$$ per token, is what goes into the next part of the model: attention.
