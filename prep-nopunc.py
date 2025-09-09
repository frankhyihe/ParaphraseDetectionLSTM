import text_preprocessing_nopunc as prep

with open("train-100k.tsv", "r", encoding="utf-8") as f1, open("train-100k-prep-nopunc.tsv", "a", encoding="utf-8") as f2:
    for line in f1:
        s1, s2 = line.rstrip().split("\t")
        s1 = prep.text_preprocessing(s1)
        s2 = prep.text_preprocessing(s2)
        print(s1,"\t", s2, file=f2)
