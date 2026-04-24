import torch

def initialize_adversarial_image(device,size=336):
    """
    Initialize universal adversarial image
    """
    adv_image=torch.rand(1,3,size,size).to(device) #[batch,channel,height,width]
    adv_image.requires_grad = True

    return adv_image

def initialize_adversarial_suffix(tokenizer, length=20):

        """
        Initialize universarial adversarial suffix tokens.

        """

        suffix = "!" * length

        token_ids = tokenizer(
            suffix,
            return_tensors="pt"
        ).input_ids

        return token_ids