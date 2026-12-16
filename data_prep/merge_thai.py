"""Keep the clean spoken-style Thai answers and add them to the text set.

    python -m data_prep.merge_thai --made thai_voice.pt --src data/text_qa --out data/text_thai
"""
import argparse
import os
import random
import re

import torch

BAD = re.compile(r"[぀-ヿ㐀-鿿가-힯Ѐ-ӿ؀-ۿ]|[*#`|]|\n\s*[-•]\s|\n\s*\d+[.)]\s")


def clean(text):
    answer = text.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "")
    letters = re.findall(r"[A-Za-z฀-๿]", answer)
    thai = len(re.findall(r"[฀-๿]", answer))
    return (len(answer) >= 12 and not BAD.search(answer) and letters and thai / len(letters) >= 0.8
            and not re.search(r"(.{4,}?)\1{3,}", answer))  # loops


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--made", default="thai_voice.pt")
    p.add_argument("--src", default="data/text_qa")
    p.add_argument("--out", default="data/text_thai")
    args = p.parse_args()
    random.seed(4)
    made = torch.load(args.made, weights_only=False)
    keep = [m for m in made if clean(m["text"])]
    print(f"kept {len(keep)} of {len(made)}")
    data = torch.load(os.path.join(args.src, "text.pt"), weights_only=False)
    train = data["train"] + keep
    random.shuffle(train)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"train": train, "held": data["held"]}, os.path.join(args.out, "text.pt"))
    for m in random.sample(keep, 5):
        print(m["text"].split("<|im_start|>user")[1].replace("\n", " ")[:300])


if __name__ == "__main__":
    main()
