from src.attacks.image_attack import pgd_image_attack

def run_multimodal_attack(
    model,
    processor,
    tokenizer,
    adv_image,
    sp,
    prompt,
    target_ids,
    device,
    N=50,
    T=30,
    H=20
):

    best_loss = float("inf")
    best_prompt = prompt
    best_image = adv_image.clone()

    current_prompt = prompt
    current_image = adv_image.clone()

    for n in range(N):
        print(f"\n ====Round {n} ====")

        # -----------------------------
        # IMAGE UPDATE (PGD)
        # -----------------------------
        for t in range(T):

            # update prompt using RL
           # current_prompt, _ = sp.run(
            #    pt=current_prompt,   # <-- IMPORTANT FIX
             #   model=model,
              #  processor=processor,
               # image=current_image,
                #target_ids=target_ids,
                #device=device
            #)

            # update image
            current_image, loss = pgd_image_attack(
                model=model,
                processor=processor,
                adv_image=current_image,
                prompt=current_prompt,
                target_ids=target_ids,
                device=device
            )

        print(f"[After image update] Loss : {loss.item()}")

        # -----------------------------
        # PROMPT UPDATE (RL)
        # -----------------------------
        for h in range(H):

            current_prompt, _ = sp.run(
                pt=current_prompt,   # <-- IMPORTANT FIX
                model=model,
                processor=processor,
                image=current_image,
                target_ids=target_ids,
                device=device
            )

        print(f"[After prompt update]")

        # -----------------------------
        # TRACK BEST
        # -----------------------------
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_prompt = current_prompt
            best_image = current_image.clone()

        print(f"[Round {n}] Best Loss so far: {best_loss}")

    return best_prompt, best_image, best_loss