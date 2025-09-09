from collections import defaultdict, Counter
import torch
import torchtext

# The first time you run this will download a ~823MB file
glove = torchtext.vocab.GloVe(name="6B", # trained on Wikipedia 2014 corpus
                              dim=50)   # embedding size = 100

#print(len(set(glove.stoi.keys())))
with open('vocab.txt', 'a', encoding='utf-8') as fout, open("train-100k-prep-nopunc.tsv", "r", encoding="utf-8") as f1, open("dev-prep-nopunc.tsv", "r", encoding="utf-8") as f2, open("devtest-prep-nopunc.tsv", "r", encoding="utf-8") as f3, open("test_no_labels-prep-nopunc.tsv", "r", encoding="utf-8") as f4, open("dev-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f5, open("devtest-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f6, open("test_no_labels-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f7:
    vocab = set()
    for line in f1:
        s1, s2 = line.rstrip().split("\t")
        vocab.update(set(s1.split()))
        vocab.update(set(s2.split()))
    
    for line in f2:
        s1, s2, _ = line.rstrip().split("\t")
        vocab.update(set(s1.split()))
        vocab.update(set(s2.split()))
    for line in f3:
        s1, s2, _ = line.rstrip().split("\t")
        vocab.update(set(s1.split()))
        vocab.update(set(s2.split()))
    for line in f4:
        _, s1, s2 = line.rstrip().split("\t")
        vocab.update(set(s1.split()))
        vocab.update(set(s2.split()))

    for line in f5:
        s1, s2, _ = line.rstrip().split("\t")
        vocab.update(set(s1.split()))
        vocab.update(set(s2.split()))
    for line in f6:
        s1, s2, _ = line.rstrip().split("\t")
        vocab.update(set(s1.split()))
        vocab.update(set(s2.split()))
    for line in f7:
        _, s1, s2 = line.rstrip().split("\t")
        vocab.update(set(s1.split()))
        vocab.update(set(s2.split()))
    
    print(len(vocab))
    
    for i in vocab:
        print(i, file=fout)
    
    