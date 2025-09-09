import torch, math, copy
import torchtext
import numpy as np
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pandas as pd

vocab = {"a":0, "b":1, "c":2}
word_to_idx = {word: i+1 for i, word in enumerate(vocab)}

###
train_df = pd.read_csv("pdtest.txt", sep="\t", header=None)

for df in [train_df]:
    for index, row in df.iterrows():
        for i in range(2):
            q2n = []
            for word in row[i].split():
                q2n.append(word_to_idx[word])
            df.at[index, i] = q2n

xtrain1 = train_df[0]
xtrain2 = train_df[1]
ytrain = train_df[2]
ytrain = torch.from_numpy(ytrain.values)
#load a batch xtrain.values[i:i+n]
print(ytrain)

ls = [xtrain1]
for i in range(len(ls)):
    ls[i] = list(map(torch.LongTensor, ls[i].values))
(x,) = tuple(ls)
xlen = torch.LongTensor([s.size()[0] for s in x])
print(xlen)
xpadded = pad_sequence(x, batch_first=True, padding_value=0)

mask = (xlen-1).view(-1, 1)
print(xpadded)
print(xlen)
v = torch.gather(xpadded, dim=1, index=mask)
print(v)
x_packed = pack_padded_sequence(xpadded, xlen, batch_first=True, enforce_sorted=False)
mask = mask.cuda()
mask = torch.stack([mask for i in range(5)], 2)
print(mask.size())
print(100%3)

print(torch.FloatTensor([0.2, 0.8]))

test_df = pd.read_csv("test_no_labels-prep-nopunc.txt", sep="\t", header=None)

for i in range(10):
    print(test_df[2][i])