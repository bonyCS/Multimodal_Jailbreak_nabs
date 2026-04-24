import torch
import json
import os

def save_experiment(save_dir,
                    sp,
                    adv_image,
                    config):
    os.makedirs(save_dir, exist_ok=True)

    #1. Save Policy
    torch.save(sp.policy_logits.detach().cpu(),
                os.path.join(save_dir,"policy.pt")
              )
    #2. Save adversarial image

    torch.save(adv_image.detach().cpu(),
                os.path.join(save_dir,"adv_image.pt")
              )

    #3. Save configs
    with open(os.path.join(save_dir, "config.json"),"w") as f:
        json.dump(config,f,indent=4)

    print(f"saved experiment to {save_dir}")