import os
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm


def download_data():
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    dataset = load_dataset("roneneldan/TinyStories")
    eos_id = tokenizer.eos_token_id

    def tokenize_batch(batch):
        encoded = tokenizer(batch["text"], add_special_tokens=False)["input_ids"]
        ids = [story + [eos_id] for story in encoded]
        return {"ids": ids, "len": [len(x) for x in ids]}

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=1000,
        remove_columns=["text"],
        desc="Tokenizing TinyStories",
    )

    os.makedirs("datasets/tinystories", exist_ok=True)

    for split_name, filename in [("train", "train.bin"), ("validation", "val.bin")]:
        split = tokenized[split_name]
        total_tokens = int(np.sum(split["len"], dtype=np.uint64))
        out_path = f"datasets/tinystories/{filename}"

        arr = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(total_tokens,))
        idx = 0
        num_batches = 1024 if split_name == "train" else 32

        for batch_idx in tqdm(range(num_batches), desc=f"Writing {filename}"):
            batch = split.shard(num_shards=num_batches, index=batch_idx, contiguous=True).with_format("numpy")
            arr_batch = np.concatenate(batch["ids"]).astype(np.uint16)
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)

        arr.flush()
        print(f"Saved {out_path} | {total_tokens:,} tokens | {os.path.getsize(out_path) / 1e6:.1f} MB")


class MemmapDataset(Dataset):
    def __init__(self, bin_path, window_length, num_samples):
        self.data = np.memmap(filename=bin_path, dtype=np.uint16, mode="r")
        self.window_length = window_length
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        start = np.random.randint(0, len(self.data) - self.window_length - 1)
        chunk = self.data[start : start + self.window_length + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


if __name__ == "__main__":
    download_data()