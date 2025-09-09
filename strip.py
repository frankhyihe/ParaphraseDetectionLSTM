with open('dev-prep-nopunc.txt', 'a', encoding='utf-8') as fout, open("dev-prep-nopunc.tsv", "r", encoding="utf-8") as f1:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = s1.rstrip()
        s2 = s2.strip()
        _ = _.lstrip()
        print(s1, s2, _, sep="\t", file=fout)

with open('devtest-prep-nopunc.txt', 'a', encoding='utf-8') as fout, open("devtest-prep-nopunc.tsv", "r", encoding="utf-8") as f1:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = s1.rstrip()
        s2 = s2.strip()
        _ = _.lstrip()
        print(s1, s2, _, sep="\t", file=fout)

with open('devtest-hard-prep-nopunc.txt', 'a', encoding='utf-8') as fout, open("devtest-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f1:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = s1.rstrip()
        s2 = s2.strip()
        _ = _.lstrip()
        print(s1, s2, _, sep="\t", file=fout)

with open('dev-hard-prep-nopunc.txt', 'a', encoding='utf-8') as fout, open("dev-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f1:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = s1.rstrip()
        s2 = s2.strip()
        _ = _.lstrip()
        print(s1, s2, _, sep="\t", file=fout)

with open('test_no_labels-prep-nopunc.txt', 'a', encoding='utf-8') as fout, open("test_no_labels-prep-nopunc.tsv", "r", encoding="utf-8") as f1:
    for line in f1:
        _, s1, s2 = line.rstrip().split("\t")
        _ = _.rstrip()
        s1 = s1.strip()
        s2 = s2.lstrip()
        print(_, s1, s2, sep="\t", file=fout)

with open('test_no_labels-hard-prep-nopunc.txt', 'a', encoding='utf-8') as fout, open("test_no_labels-hard-prep-nopunc.tsv", "r", encoding="utf-8") as f1:
    for line in f1:
        _, s1, s2 = line.rstrip().split("\t")
        _ = _.rstrip()
        s1 = s1.strip()
        s2 = s2.lstrip()
        print(_, s1, s2, sep="\t", file=fout)