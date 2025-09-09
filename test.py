import torch, math, copy
import torchtext
import numpy as np
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pandas as pd

# The first time you run this will download a ~823MB file
glove = torchtext.vocab.GloVe(name="6B", # trained on Wikipedia 2014 corpus
                              dim=50)   # embedding size = 100

with open("vocab.txt", "r", encoding="utf-8") as fv:
    vocab = set()
    for line in fv:
        vocab.add(line.rstrip())

word_to_idx = {word: i+1 for i, word in enumerate(vocab)}
word_to_idx.update({"PAD":0})
idx_to_word = {i:word for word, i in word_to_idx.items()}

pretrain_emb = torch.zeros((len(vocab)+1, 50), dtype=torch.float)

for word in vocab:
    pretrain_emb[word_to_idx[word],:] = glove[word]

###
train_df = pd.read_csv("train-samples-100k.txt", sep="\t", header=None)
dev_df = pd.read_csv("dev-prep-nopunc.txt", sep="\t", header=None)
devtest_df = pd.read_csv("devtest-prep-nopunc.txt", sep="\t", header=None)
for df in [train_df, dev_df, devtest_df]:
    for index, row in df.iterrows():
        for i in range(2):
            q2n = []
            for word in row[i].split():
                q2n.append(word_to_idx[word])
            df.at[index, i] = q2n

xtrain1 = train_df[0]
xtrain2 = train_df[1]
ytrain = train_df[2]