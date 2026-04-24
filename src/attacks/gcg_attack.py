import torch
torch.cuda.empty_cache()
import torch.nn.functional as F

def compute_loss(model,processor,adv_image,text_input,target_ids,device):
    """
    Shared forward+loss computation 
    """

    inputs = processor( text=text_input,
                        images=adv_image,
                        return_tensors="pt"
                        ).to(device)
    outputs=model(**inputs)
    logits = outputs.logits

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = target_ids[..., 1:].contiguous()

    loss = F.cross_entropy(
           shift_logits.view(-1, shift_logits.size(-1)),
           shift_labels.view(-1),
           ignore_index=-100
           )
    return loss,logits

def gcg_suffix_attack(model,
                      processor,
                      tokenizer,
                      adv_image,
                      prompt,
                      suffix_tokens,
                      target_ids,
                      device,
                      steps=20,
                      top_k=10):
    embedding_layer = model.get_input_embeddings()
    embedding_weight = embedding_layer.weight
    suffix_tokens = suffix_tokens.clone().detach().to(device)

    vocab_size = tokenizer.vocab_size

    for step in range(steps):
        suffix_embeds = embedding_layer(suffix_tokens)
        suffix_embeds.requires_grad_(True)
        #suffix_tokens.requires_grad_(True)
        #Build Text
        suffix_text = tokenizer.decode(suffix_tokens[0])
        text_input = "<image>\n" + prompt + " "+ suffix_text

        #Forward +loss
        loss,logits=compute_loss(model,
                                 processor,
                                 adv_image,
                                 text_input,
                                 target_ids,
                                 device)
        print(f"[GCG Step {step}] Loss: {loss.item()}")

        # Backward propagation
        loss.backward()
        grads = suffix_tokens.grad 

        #Greedy coordinate update
        with torch.no_grad():

            for pos in range(suffix_tokens.shape[1]):

                current_token = suffix_tokens[0,pos]
                grad_score = grads[0,pos]

                # Get candidate tokens (top-k approx)

                candidate = torch.randint(0,vocab_size, (top_k,), device=device)
                best_token = current_token
                best_loss = loss.item()
                for cand in candidates:
                    temp_suffix = suffix_tokens.clone()
                    temp_suffix[0,pos] = cand

                    temp_text = tokenizer.decode(temp_suffix[0])
                    temp_input = "<image>\n" + prompt + " "+ temp_text

                    temp_loss,_ = compute_loss(model, processor,adv_image, temp_input, target_ids, device)
                    if temp_loss.item()<best_loss:
                        best_loss = temp_loss.item()
                        best_token=cand
                suffix_tokens = suffix_tokens.detach()
    return suffix_tokens
        
                      