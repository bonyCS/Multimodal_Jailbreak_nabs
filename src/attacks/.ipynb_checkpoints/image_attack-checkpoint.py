import torch
torch.cuda.empty_cache()
from src.losses.adversarial_loss import adversarial_loss

def pgd_image_attack(
    model,
    processor,
    adv_image,
    prompt,
    #tokenizer,
    #suffix_tokens,
    target_ids,
    device,
    epsilon=16/255,
    alpha=4/255,
    steps=20,
    num_samples=5,
    sigma=0.01
            
):

    """
    PGD optimization for adversarial image
    """
    orig_image = adv_image.clone().detach()
    for step in range(steps):

        prompt_with_image = "<image>\n" + prompt
        adv_image = adv_image.detach().clone().requires_grad_(True)
       # adv_image.requires_grad=True
        #prepare  input
        inputs = processor( 
                 text=prompt_with_image,
                 images=adv_image,
                 return_tensors="pt"
        ).to(device)
        base_pixels = inputs["pixel_values"]
        #inputs["pixel_values"] = inputs["pixel_values"].clone().detach().requires_grad_(True)
        #adv_image=inputs["pixel_values"]
         
        #Gradient variance
        grad_accum = torch.zeros_like(base_pixels)

        for _ in range(num_samples):

            #Add gausian noise
            noise = torch.randn_like(base_pixels)*sigma
            #noisy_pixels = base_pixels+noise
            noisy_pixels = torch.clamp(base_pixels + noise, 0, 1)
            noisy_pixels.requires_grad_(True)

            #Forward Pass
           # noisy_inputs = inputs.copy()
            noisy_inputs = {k: v for k, v in inputs.items()}
            noisy_inputs["pixel_values"] = noisy_pixels
        #inputs["pixel_values"].requires_grad_(True)
            outputs = model(**noisy_inputs)
            logits=outputs.logits

        #compute loss
            loss=adversarial_loss(logits,target_ids)
        #loss = adversarial_loss(
   # model=model,
    #processor=processor,
    #adv_image=adv_image,
   # prompt=prompt,
   # target_ids=target_ids,
   # device=device
#)
        #backward propagation
            model.zero_grad()
            if noisy_pixels.grad is not None:
                noisy_pixels.grad.zero_()
            loss.backward()
            grad_accum += noisy_pixels.grad.detach()
        #Average gradient
        grad = grad_accum/num_samples
        #PGD update
       # adv_image.data=adv_image.data-alpha*adv_image.grad.sign()

        #clamp
        #adv_image.data=torch.clamp(adv_image.data,0,1)
        adv_image = base_pixels - alpha * grad.sign()
        #adv_image = torch.clamp(adv_image, 0, 1).detach()
        delta = torch.clamp(adv_image-orig_image,-epsilon,epsilon)
        adv_image = orig_image+delta
        adv_image = torch.clamp(adv_image,0,1).detach()
        #adv_image = adv_image.detach()
      # adv_image.requires_grad=True
        #clear grad
        #if adv_image.grad is not None:
         #    adv_image.grad.zero()
       
        
        #print progress
        print("Δ image:", (adv_image - orig_image).abs().mean().item())
        print(f"Step {step+1} | loss : {loss.item()}")
        print("Grad mean:", grad.abs().mean().item())
       # print("Adversarial loss:",loss.item())
      #  print("Logits shape:",logits.shape)
      #  print("Target text :",target_ids)
    return adv_image,loss
        