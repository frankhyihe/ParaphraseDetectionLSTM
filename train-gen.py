from copy import deepcopy
with open('train-samples-100k.txt', 'a', encoding='utf-8') as fout, open("train-100k-prep-nopunc.tsv", "r", encoding="utf-8") as f1:#, open("dev-prep-nopunc.tsv", "r", encoding="utf-8") as f2, open("devtest-prep-nopunc.tsv", "r", encoding="utf-8") as f3, open("test_no_labels-prep-nopunc.tsv", "r", encoding="utf-8") as f4, open("dev-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f5, open("devtest-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f6, open("test_no_labels-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f7:    
    tmp = ""
    l0 = "0"
    l1 = "1"
    i = 0
    for line in f1:
        if i == 0:
            s1, s2 = line.rstrip().split("\t")
            s1 = s1.rstrip()
            s2 = s2.lstrip()
            tmp = deepcopy(s2)
            print(s1, s2, l1, sep="\t", file=fout)
            i += 1
        else:
            s1, s2 = line.rstrip().split("\t")
            s1 = s1.rstrip()
            s2 = s2.lstrip()
            print(tmp, s1, l0, sep="\t", file=fout)
            tmp = deepcopy(s2)
            print(s1, s2, l1, sep="\t", file=fout)
            
        
    
    
    