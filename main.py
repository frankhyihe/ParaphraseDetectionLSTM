import torch, math, copy
import torchtext
import numpy as np
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence, pad_packed_sequence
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

xdev1 = dev_df[0]
xdev2 = dev_df[1]
ydev = dev_df[2]

xdevtest1 = devtest_df[0]
xdevtest2 = devtest_df[1]
ydevtest = devtest_df[2]

ytrain = torch.from_numpy(ytrain.values)
ydev = torch.from_numpy(ydev.values)
ydevtest = torch.from_numpy(ydevtest.values)

ls = [xtrain1, xtrain2, xdev1, xdev2, xdevtest1, xdevtest2]

for i in range(len(ls)):
    ls[i] = list(map(torch.LongTensor, ls[i].values))

(xtrain1, xtrain2, xdev1, xdev2, xdevtest1, xdevtest2) = tuple(ls)

###

EMBEDDING_DIM = 50

class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, n_layers, output_dim, bidirectional, dropout):
        super(Encoder, self).__init__()
        self.embeddings = nn.Embedding.from_pretrained(pretrain_emb.cuda(), freeze=False)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, bidirectional=bidirectional, batch_first=True, dropout=dropout if n_layers > 1 else 0)
        #self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
        #self.dropout = nn.Dropout(dropout)
        self.dropout_emb = nn.Dropout2d(dropout)
        self.dropout = dropout

    def forward(self, inputs, lens): #padded sequence of word indices and lenths
        x = self.embeddings(inputs)
        if self.dropout == 0.:
            pass
        else:
            x = x.permute(0, 2, 1)
            x = self.dropout_emb(x)
            x = x.permute(0, 2, 1)
        x = pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        out, h = self.rnn(x)
        out, lens_unpacked = pad_packed_sequence(out, batch_first=True)
        #out = self.fc(self.dropout(out))

        return out

class Para_RNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, n_layers, output_dim, bidirectional, dropout):
        super(Para_RNN, self).__init__()
        self.encoder = Encoder(vocab_size, embedding_dim, hidden_dim, n_layers, output_dim, bidirectional, dropout)
        self.input_dim = 5 * hidden_dim * 2 if bidirectional else 5 * hidden_dim
        if dropout == 0.:

            self.fc = nn.Sequential(
                nn.Linear(self.input_dim, self.input_dim // 2),
                nn.Linear(self.input_dim // 2, output_dim)
            )
        else:
            self.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.input_dim, self.input_dim // 2),
                nn.Dropout(dropout),
                nn.Linear(self.input_dim // 2, output_dim)
            )
        self.output_dim = output_dim

    def distance(self, x1, x2):
        return torch.exp(-torch.sum(torch.abs(x1 - x2), dim=1)).cuda()

    def forward(self, input1, input2, len1, len2):
        out1 = self.encoder(input1, len1)
        out2 = self.encoder(input2, len2)
        mask1 = (len1-1).view(-1, 1)
        mask2 = (len2-1).view(-1, 1)
        mask1 = torch.stack([mask1 for i in range(out1.size()[2])],2)
        mask2 = torch.stack([mask2 for i in range(out2.size()[2])],2)
        
        v1 = torch.gather(out1, dim=1, index=mask1.cuda())
        v2 = torch.gather(out2, dim=1, index=mask2.cuda())

        #features = torch.abs(v1 - v2)
        output = self.distance(v1.view(v1.size()[0], -1), v2.view(v2.size()[0], -1))

        #output = self.fc(features)

        return output#.view(-1, self.output_dim)


weight = torch.FloatTensor([0.6, 0.4]).cuda()
criterion = nn.CrossEntropyLoss(weight=weight)

def train(epochs, batch_size, model, criterion, optimizer, train_data, dev_data, devtest_data):
    highest = 0.
    devtest_acc = 0.

    num_examples = len(train_data[0])
    batch_num = num_examples // batch_size
    last_batch = num_examples % batch_size
    dev_time = batch_num // 10
    for epoch in range(epochs):
        print("Epoch: {}/{}".format(epoch+1, epochs))
        for b in range(batch_num):
            data1, data2, target = train_data[0][b*batch_size:b*batch_size+batch_size], train_data[1][b*batch_size:b*batch_size+batch_size], train_data[2][b*batch_size:b*batch_size+batch_size]
            len1, len2 = torch.LongTensor([len(s) for s in data1]), torch.LongTensor([len(s) for s in data2])
            data1, data2 = pad_sequence(data1, batch_first=True, padding_value=0), pad_sequence(data2, batch_first=True, padding_value=0)

            data1, data2, target = data1.cuda(), data2.cuda(), target.cuda()

            optimizer.zero_grad()
            model.train()
            output = model(data1, data2, len1, len2)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            if b % dev_time == 0:
                dev_acc = dev(batch_size, model, dev_data)
                if dev_acc >= highest:
                    highest = dev_acc
                    devtest_acc = dev(batch_size, model, devtest_data)
                    best = copy.deepcopy(model)
                print("\t {} Samples trained dev accuracy: {:.2f} %".format(b*batch_size, dev_acc), "best test accuracy: {:.2f} %".format(devtest_acc))

        dev_acc = dev(batch_size, model, dev_data)
        if dev_acc >= highest:
            highest = dev_acc
            devtest_acc = dev(batch_size, model, devtest_data)
            best = copy.deepcopy(model)
        print("\t End of Epoch dev accuracy: {:.2f} %".format(dev_acc), "best test accuracy: {:.2f} %".format(devtest_acc))

    return devtest_acc, best

def dev(batch_size, model, dev_data, write=False, test=False):
    total_correct = 0
    model.eval()
    num_examples = len(dev_data[0])
    batch_num = num_examples // batch_size
    last_batch = num_examples % batch_size
    with torch.no_grad():
        count = 0
        count0 = 0
        for b in range(batch_num):
            data1, data2, target = dev_data[0][b*batch_size:b*batch_size+batch_size], dev_data[1][b*batch_size:b*batch_size+batch_size], dev_data[2][b*batch_size:b*batch_size+batch_size]
            len1, len2 = torch.LongTensor([len(s) for s in data1]), torch.LongTensor([len(s) for s in data2])
            data1, data2 = pad_sequence(data1, batch_first=True, padding_value=0), pad_sequence(data2, batch_first=True, padding_value=0)

            data1, data2, target = data1.cuda(), data2.cuda(), target.cuda()

            pred = model(data1, data2, len1, len2).argmax(dim=1, keepdim=True)
            if write:
            #with open("result.txt", "a", encoding="utf-8") as fout:
                count += torch.where(pred > target.view_as(pred), 1, 0).sum().item()
                count0 += torch.where(pred < target.view_as(pred), 1, 0).sum().item()
            total_correct += pred.eq(target.view_as(pred)).sum().item()

        data1, data2, target = dev_data[0][batch_num*batch_size:batch_num*batch_size+last_batch], dev_data[1][batch_num*batch_size:batch_num*batch_size+last_batch], dev_data[2][batch_num*batch_size:batch_num*batch_size+last_batch]
        len1, len2 = torch.LongTensor([len(s) for s in data1]), torch.LongTensor([len(s) for s in data2])
        data1, data2 = pad_sequence(data1, batch_first=True, padding_value=0), pad_sequence(data2, batch_first=True, padding_value=0)

        data1, data2, target = data1.cuda(), data2.cuda(), target.cuda()
        pred = model(data1, data2, len1, len2).argmax(dim=1, keepdim=True)
        if write:
            #with open("result.txt", "a", encoding="utf-8") as fout:
            count += torch.where(pred > target.view_as(pred), 1, 0).sum().item()
            count0 += torch.where(pred < target.view_as(pred), 1, 0).sum().item()
        total_correct += pred.eq(target.view_as(pred)).sum().item()
    if write:
        return total_correct / len(dev_data[0]) * 100., count / (len(dev_data[0]) - total_correct) * 100., count0 / (len(dev_data[0]) - total_correct) * 100.
    else:
        return total_correct / len(dev_data[0]) * 100.

network = Para_RNN(vocab_size=len(vocab)+1, embedding_dim=50, hidden_dim=64, n_layers=1, output_dim=2, bidirectional=False, dropout=0.0).cuda()
optimizer = torch.optim.Adam(network.parameters(), lr=0.001, amsgrad=True)

test_acc, best_model = train(3, 32, network, criterion, optimizer, (xtrain1, xtrain2, ytrain), (xdev1, xdev2, ydev), (xdevtest1, xdevtest2, ydevtest))


print(dev(32, best_model, (xdevtest1, xdevtest2, ydevtest), True))



test_df = pd.read_csv("test_no_labels-prep-nopunc.txt", sep="\t", header=None)
for index, row in test_df.iterrows():
    for i in range(2):
        q2n = []
        for word in row[i+1].split():
            q2n.append(word_to_idx[word])
        test_df.at[index, i+1] = q2n

xtest1 = test_df[1]
xtest2 = test_df[2]

#different methods for hard task
def dev(batch_size, model, dev_data, write=False):
    total_correct = 0
    thresh = 0.6
    model.eval()
    num_examples = len(dev_data[0])
    batch_num = num_examples // batch_size
    last_batch = num_examples % batch_size
    with torch.no_grad():
        for b in range(batch_num):
            data1, data2, target = dev_data[0][b*batch_size:b*batch_size+batch_size], dev_data[1][b*batch_size:b*batch_size+batch_size], dev_data[2][b*batch_size:b*batch_size+batch_size]
            len1, len2 = torch.LongTensor([len(s) for s in data1]), torch.LongTensor([len(s) for s in data2])
            data1, data2 = pad_sequence(data1, batch_first=True, padding_value=0), pad_sequence(data2, batch_first=True, padding_value=0)

            data1, data2, target = data1.cuda(), data2.cuda(), target.cuda()

            out = model(data1, data2, len1, len2) #(B,)
            cmp = torch.ones_like(out, dtype=torch.float).cuda()
            cmp = cmp * thresh
            
            pred = torch.where(out > cmp, 1, 0).cuda()
            
            total_correct += pred.eq(target.view_as(pred)).sum().item()

        data1, data2, target = dev_data[0][batch_num*batch_size:batch_num*batch_size+last_batch], dev_data[1][batch_num*batch_size:batch_num*batch_size+last_batch], dev_data[2][batch_num*batch_size:batch_num*batch_size+last_batch]
        len1, len2 = torch.LongTensor([len(s) for s in data1]), torch.LongTensor([len(s) for s in data2])
        data1, data2 = pad_sequence(data1, batch_first=True, padding_value=0), pad_sequence(data2, batch_first=True, padding_value=0)

        data1, data2, target = data1.cuda(), data2.cuda(), target.cuda()
        out = model(data1, data2, len1, len2)
        cmp = torch.ones_like(out, dtype=torch.float).cuda()
        cmp = cmp * thresh
        
        pred = torch.where(out > cmp, 1, 0).cuda()
        
        total_correct += pred.eq(target.view_as(pred)).sum().item()
    if write:
        return total_correct / len(dev_data[0]) * 100., count / (len(dev_data[0]) - total_correct) * 100., count0 / (len(dev_data[0]) - total_correct) * 100.
    else:
        return total_correct / len(dev_data[0]) * 100.

#hard
criterion = nn.MSELoss()
network = Para_RNN(vocab_size=len(vocab)+1, embedding_dim=50, hidden_dim=128, n_layers=1, output_dim=2, bidirectional=False, dropout=0.5).cuda()
optimizer = torch.optim.SGD(network.parameters(), lr=0.1)#, amsgrad=True)

test_acc, best_model = train(3, 32, network, criterion, optimizer, (xtrain1, xtrain2, ytrain), (xdev1, xdev2, ydev), (xdevtest1, xdevtest2, ydevtest))

def test(batch_size, model, dev_data):
    total = []
    model.eval()
    thresh = 0.6
    num_examples = len(dev_data[0])
    batch_num = num_examples // batch_size
    last_batch = num_examples % batch_size
    with torch.no_grad():
        for b in range(batch_num):
            data1, data2 = dev_data[0][b*batch_size:b*batch_size+batch_size], dev_data[1][b*batch_size:b*batch_size+batch_size]
            len1, len2 = torch.LongTensor([len(s) for s in data1]), torch.LongTensor([len(s) for s in data2])
            data1, data2 = pad_sequence(data1, batch_first=True, padding_value=0), pad_sequence(data2, batch_first=True, padding_value=0)

            data1, data2 = data1.cuda(), data2.cuda()

            out = model(data1, data2, len1, len2) #(B,)
            cmp = torch.ones_like(out, dtype=torch.float).cuda()
            cmp = cmp * thresh
            
            pred = torch.where(out > cmp, 1, 0)
            total.append(pred.view(-1,1).cpu())
            

        data1, data2 = dev_data[0][batch_num*batch_size:batch_num*batch_size+last_batch], dev_data[1][batch_num*batch_size:batch_num*batch_size+last_batch]
        len1, len2 = torch.LongTensor([len(s) for s in data1]), torch.LongTensor([len(s) for s in data2])
        data1, data2 = pad_sequence(data1, batch_first=True, padding_value=0), pad_sequence(data2, batch_first=True, padding_value=0)

        data1, data2 = data1.cuda(), data2.cuda()
        out = model(data1, data2, len1, len2) #(B,)
        cmp = torch.ones_like(out, dtype=torch.float).cuda()
        cmp = cmp * thresh
            
        pred = torch.where(out > cmp, 1, 0)
        total.append(pred.view(-1,1).cpu())
    with open("result.csv", "a", encoding="utf-8") as fout:
        print("ID","Category", sep=",", file=fout)
        result = torch.cat(total, 0).detach().numpy()
        for i in range(len(result)):
            print(i,result[i][0],sep=",", file=fout)

test(32,best_model,(xtest1, xtest2))