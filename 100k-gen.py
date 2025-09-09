with open("train.tsv", "r", encoding="utf-8") as f1, open("train-1k.tsv", "a", encoding="utf-8") as f2:
    i = 0
    for line in f1:
        print(line.rstrip(), file=f2)
        i += 1
        if i == 1000:
            break