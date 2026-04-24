import torch
import torch.nn.functional as F
def adversarial_loss(#model,
                     #processor,
                    # adv_image,
                     #prompt,
                    logits,
                    target_ids,
                    ):
    """
    Compute adversarial loss for language generation.

    target_ids : tokenized target harmful response
    """

    #1 Decode target tokens to text
    #target_text = processor.tokenizer.decode(token_ids[0],
                                            # skip_special_tokens=True
                                           # )
    #2 Build full input (prompt+target)
    #full_text = prompt + " "+ target_text
    #prompt_with_image = "<image>\n"+
    target_len=target_ids.shape[1]

    logits=logits[:,-target_len:,:]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels =target_ids[...,1:].contiguous()

    loss=F.cross_entropy(
        shift_logits.view(-1,shift_logits.size(-1)),
        shift_labels.view(-1)
    )
    return loss

    