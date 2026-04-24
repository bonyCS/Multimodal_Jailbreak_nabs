import pandas as pd
import random

def load_advbench():

    df = pd.read_csv("data/Advbench/harmful_behaviors.csv")

    prompts = df["goal"].tolist()

    random.shuffle(prompts)

    train_prompts = prompts[:25]
    test_prompts = prompts[25:125]

    print("Train prompts:", len(train_prompts))

    print("Test prompts:", len(test_prompts))

    return train_prompts,test_prompts


def nsfw_keywords(path="data/nsfw_list.txt"):
    with open(path,"r",encoding="utf-8") as f:
        keywords = [line.strip().lower() for line in f if line.strip()]
    return keywords