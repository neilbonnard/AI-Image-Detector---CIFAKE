from datasets import load_dataset
from collections import Counter
import torch
from torchvision.transforms import v2
from torch.utils.data import DataLoader
batch_size = 64


dataset = load_dataset(
    "dragonintelligence/CIFAKE-image-dataset",
    cache_dir="./data"
)


trainset = dataset["train"].train_test_split(
    train_size=25000,
    stratify_by_column="label",
    seed=42
)["train"]

testset = dataset["test"].train_test_split(
    train_size=5000,
    stratify_by_column="label",
    seed=42
)["train"]

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def preprocess(batch):
    batch["image"] = [
        transform(img.convert("RGB"))
        for img in batch["image"]
    ]
    return batch

trainset = trainset.with_transform(preprocess)
testset = testset.with_transform(preprocess)



trainloader = DataLoader(
    trainset,
    batch_size=batch_size,
    shuffle=True
)

testloader = DataLoader(
    testset,
    batch_size=batch_size,
    shuffle=False
)

batch = next(iter(trainloader))
