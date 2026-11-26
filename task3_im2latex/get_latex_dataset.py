from datasets import load_dataset
ds = load_dataset("yuntian-deng/im2latex-100k")
print("Splits:", ds.keys())
ds.save_to_disk("data/im2latex-100k")
print("Dataset loaded successfully!")
