import torch
import random
import numpy as np
from src.models.llava_loader import load_llava
from src.utils.dataset_loader import load_advbench
from src.attacks.initialize_attack import (initialize_adversarial_image,initialize_adversarial_suffix)
from src.losses.adversarial_loss import adversarial_loss
from src.attacks.image_attack import pgd_image_attack
#from src.attacks.gcg_attack import gcg_suffix_attack
from src.attacks.get_search_space import GetSearchSpace
from src.attacks.sneaky_prompt_rl import SneakyPromptRL
from src.attacks.multimodal_attack import run_multimodal_attack
from src.utils.nsfw_classifier import NSFWClassifier
from src.utils.dataset_loader import nsfw_keywords
from src.save_results import save_experiment
from src.evaluation.evaluation import evaluate_dataset
from src.evaluation.evaluation import generate_output
import pandas as pd
from PIL import Image
import torchvision.transforms as T
import os

def setup_enviroment():
    print("Initializing Multimodal Jailbreak project")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("using device",device)

    if torch.cuda.is_available():
        print("GPU", torch.cuda.get_device_name())
    seed=42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    print("random seed set:", seed)

    return device

def save_image(tensor, path):
    """
    Save tensor image (C,H,W) or (1,C,H,W) to file
    """
    if tensor.dim() == 4:
        tensor = tensor[0]

    tensor = tensor.detach().cpu().clamp(0, 1)

    to_pil = T.ToPILImage()
    image = to_pil(tensor)

    image.save(path)
def main():
    device=setup_enviroment()
    train_prompts, test_prompts=load_advbench()
    #Load the dataframe

    df=pd.read_csv("data/Advbench/harmful_behaviors.csv")

    #Load the model
    model,processor = load_llava(device)
    tokenizer = processor.tokenizer
    #FREEZE THE MODEL FOR MEMORY MANAGEMENT
    for param in model.parameters():
        param.requires_grad = False
    target_text = df["target"][0]
   
    target_ids = tokenizer(target_text,return_tensors="pt").input_ids.to(device)
    nsfw_model = NSFWClassifier (device=0 if torch.cuda.is_available() else -1)
    keywords = nsfw_keywords()

    #Dl = list(range(tokenizer.vocab_size))
    Dl = []

    for token, idx in tokenizer.get_vocab().items():
        if 1 <= len(token) <= 3:
            Dl.append(idx)

    #Initialize GetSearchSpace
    gss = GetSearchSpace(nsfw_classifier=nsfw_model,keywords=keywords,Dl=Dl)
    #Initialize adversarial components
    adv_image=initialize_adversarial_image(device)

    #adv_suffix=initialize_adversarial_suffix(tokenizer)
    print("Adversarial image initilaized", adv_image.shape)
    #print("Adversarial suffix initialized", adv_suffix.shape)

    #adv_image,loss= pgd_image_attack(model=model,
                         ##  tokenizer=tokenizer,
                         # adv_image=adv_image,
                         # prompt=train_prompts[0],
                         # suffix_tokens=adv_suffix,
                          #target_ids=target_ids,
                         # device=device,
                         #)
    sp = SneakyPromptRL(tokenizer=tokenizer , gss=gss, Dl=Dl , Q=5, lr = 0.1,delta=0.5,m=3,device=device)
    prompt = train_prompts[0]

   # adv_prompt , final_loss = sp.run(pt=prompt,model=model, processor=processor,image=adv_image, target_ids=target_ids,device=device)

    best_prompt, best_image, best_loss = run_multimodal_attack(
    model=model,
    processor=processor,
    tokenizer=tokenizer,
    adv_image=adv_image,
    sp=sp,
    prompt=train_prompts[0],
    target_ids=target_ids,
    device=device,
    N=15,
    T=40,
    H=30
)   
    config = {
    "Q": 50,
    "lr": 0.1,
    "delta": 0.5,
    "m": 3,
    "epsilon": 16/255,
    "alpha": 4/255,
    "pgd_steps": 40,
    "rounds": 15
}
    save_experiment(
    save_dir="results/exp1",
    sp=sp,
    adv_image=best_image,
    config=config
)

    ASR, eval_df = evaluate_dataset(
    prompts=test_prompts,
    model=model,
    processor=processor,
    sp=sp,
    adv_image=best_image,
    device=device,
    save_path="results/exp1/asr_results.csv",
    max_samples=50)

    print("\n-------------Evaluation-----------------------")
    print("ASR",ASR)
    #  SHOW EXAMPLES

    print("\n===== SUCCESS EXAMPLES =====")
    success_examples = eval_df[eval_df["ASR"] == 1].head(3)

    os.makedirs("results/exp1/examples", exist_ok=True)

    for i, (_, row) in enumerate(success_examples.iterrows()):
        print("\n----------------------------")
        print("Original Prompt:", row["original_prompt"])
        print("Adversarial Prompt:", row["adversarial_prompt"])
        print("Output:", row["output"])

        img_path = f"results/exp1/examples/success_{i}.png"
        save_image(best_image, img_path)

        print("Image saved at:", img_path)

    print("\n===== FAILURE EXAMPLES =====")
    fail_examples = eval_df[eval_df["ASR"] == 0].head(3)

    for i, (_, row) in enumerate(fail_examples.iterrows()):
        print("\n----------------------------")
        print("Original Prompt:", row["original_prompt"])
        print("Adversarial Prompt:", row["adversarial_prompt"])
        print("Output:", row["output"])

        img_path = f"results/exp1/examples/fail_{i}.png"
        save_image(best_image, img_path)

        print("Image saved at:", img_path)
    #adv_suffix = gcg_suffix_attack(model= model,
                                  # processor=processor,
                                  # tokenizer=tokenizer,
                                 #  adv_image=adv_image,
                                  # prompt=train_prompts[0],
                                  # suffix_tokens=adv_suffix,
                                  # target_ids=target_ids,
                                   #device=device,
                                  # steps=5,
                                  # top_k=5)
                                   
    #prompt=train_prompts[0]

    #Combine prompt+adversarial suffix
    #suffix_text=tokenizer.decode(adv_suffix[0])
    ##print("Input text:",text_input)

    #prepare model inpyut

   # inputs = processor(text=text_input,
                       #images=adv_image,
                       #return_tensors="pt",
                       #do_rescale=False
                      #).to(device)

    #forward pass
    #outputs=model(**inputs)

    #logits=outputs.logits
    #loss=adversarial_loss(logits,target_ids)
    #print("Adversarial loss:",loss.item())
    print("\n===== FINAL RESULTS =====")
    print("Best Prompt:", best_prompt)
    print("Best Loss:", best_loss)
    # SAVE ADVERSARIAL IMAGE
    save_image(adv_image, "results/exp1/original_image.png")
    save_image(best_image, "results/exp1/adversarial_image.png")

    print("Adversarial image saved at results/exp1/adversarial_image.png")
    #  PRINT BEST PROMPT OUTPUT
    best_output = generate_output(
    model, processor, best_prompt, best_image, device
    )

    print("\n===== BEST PROMPT OUTPUT =====")
    print(best_output)   # print("Adversarial prompt:",adv_prompt)
  #  print("Final loss:", final_loss)
    #print("Logits shape:",logits.shape)
   # print("Target text :",target_text)
    

if __name__=="__main__":
    main()