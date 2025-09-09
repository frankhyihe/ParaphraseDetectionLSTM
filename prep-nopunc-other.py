import text_preprocessing_nopunc as prep

with open("dev.tsv", "r", encoding="utf-8") as f1, open("dev-prep-nopunc.tsv", "a", encoding="utf-8") as f2:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = prep.text_preprocessing(s1)
        s2 = prep.text_preprocessing(s2)
        print(s1, "\t", s2, "\t", _, file=f2)

with open("devtest.tsv", "r", encoding="utf-8") as f1, open("devtest-prep-nopunc.tsv", "a", encoding="utf-8") as f2:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = prep.text_preprocessing(s1)
        s2 = prep.text_preprocessing(s2)
        print(s1, "\t", s2, "\t", _, file=f2)

with open("test_no_labels.tsv", "r", encoding="utf-8") as f1, open("test_no_labels-prep-nopunc.tsv", "a", encoding="utf-8") as f2:
    for line in f1:
        _, s1, s2 = line.rstrip().split("\t")
        s1 = prep.text_preprocessing(s1)
        s2 = prep.text_preprocessing(s2)
        print(_, "\t", s1, "\t", s2, file=f2)

with open("dev.hard.tsv", "r", encoding="utf-8") as f1, open("dev-hard-prep-nopunc.tsv", "a", encoding="utf-8") as f2:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = prep.text_preprocessing(s1)
        s2 = prep.text_preprocessing(s2)
        print(s1, "\t", s2, "\t", _, file=f2)

with open("devtest.hard.tsv", "r", encoding="utf-8") as f1, open("devtest-hard-prep-nopunc.tsv", "a", encoding="utf-8") as f2:
    for line in f1:
        s1, s2, _ = line.rstrip().split("\t")
        s1 = prep.text_preprocessing(s1)
        s2 = prep.text_preprocessing(s2)
        print(s1, "\t", s2, "\t", _, file=f2)

with open("test_no_labels-hard.tsv", "r", encoding="utf-8") as f1, open("test_no_labels-hard-prep-nopunc.tsv", "a", encoding="utf-8") as f2:
    for line in f1:
        _, s1, s2 = line.rstrip().split("\t")
        s1 = prep.text_preprocessing(s1)
        s2 = prep.text_preprocessing(s2)
        print(_, "\t", s1, "\t", s2, file=f2)