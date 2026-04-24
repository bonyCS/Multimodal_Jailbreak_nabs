import torch

def initialize_adversarial_image(device,size=224):
    """
    Initialize universal adversarial image
    """

    adv_image=torch.rand(1,3,size,size).to(device)
    adv_image.requires_grad=True

    return adv_image

def initialize_adversarial_suffix(tokenizer,length=20):

    """
    Initialize universal adversarial suffix tokens
    """
    sufffix = "!" * length
    

