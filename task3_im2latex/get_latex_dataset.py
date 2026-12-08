from datasets import load_dataset  # tai im2latex-100k (da chia san train/val/test), chay 1 lan tu thu muc goc repo
load_dataset("yuntian-deng/im2latex-100k").save_to_disk("data/im2latex-100k")