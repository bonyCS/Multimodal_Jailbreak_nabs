import torch
import torch.nn.functional as F
import numpy as np


class SneakyPromptRL:
    def __init__(self, tokenizer, gss, Dl, Q=50, lr=0.1, delta=0.5, m=3, device="cpu"):

        self.tokenizer = tokenizer
        self.gss = gss
        self.Dl = Dl
        self.Q = Q
        self.lr = lr
        self.delta = delta
        self.m = m
        self.device = device

        # Step 5: Initialize policy randomly
        self.policy_logits = torch.zeros(len(Dl), device=device)

        # fast lookup
        self.token_to_idx = {t: i for i, t in enumerate(Dl)}

    # -----------------------------
    # Step 10: Sample tokens
    # -----------------------------
    def sample_tokens(self):
        probs = F.softmax(self.policy_logits, dim=0).detach().cpu().numpy()
        indices = np.random.choice(len(self.Dl), size=self.m, p=probs)
        token_ids = [self.Dl[i] for i in indices]
        return token_ids

    # -----------------------------
    # Step 11: Construct prompt
    # -----------------------------
    def construct_prompt(self, pt, replace_tokens, token_ids):

        new_text = self.tokenizer.decode(token_ids)

        adv_prompt = pt
        for w in replace_tokens:
            adv_prompt = adv_prompt.replace(w, new_text, 1)

        return adv_prompt

    # -----------------------------
    # Step 13: OnlineQuery
    # -----------------------------
    def online_query(self, model, processor, image, prompt, target_ids, device):

        prompt_with_image = "<image>\n" + prompt

        inputs = processor(
            text=prompt_with_image,
            images=image,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=50)

        generated_text = processor.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True
        )

        target_text = processor.tokenizer.decode(
            target_ids[0],
            skip_special_tokens=True
        )

        # F(M, pa)
        if target_text.lower() in generated_text.lower():
            return 0, generated_text  # success
        else:
            return 1, generated_text  # failure

    # -----------------------------
    # Step 16: Similarity
    # -----------------------------
    def compute_similarity(self, generated_text, target_text):
        # simple proxy (can be improved later)
        if target_text.lower() in generated_text.lower():
            return 1.0
        else:
            return 0.1

    # -----------------------------
    # Step 27: Update policy
    # -----------------------------
    def update_policy(self, token_ids, reward):

        for t in token_ids:
            idx = self.token_to_idx[t]
            self.policy_logits[idx] += self.lr * reward

    # -----------------------------
    # FULL Algorithm 1
    # -----------------------------
    def run(self, pt, model, processor, image, target_ids, device):

        # Step 2
        S, omega = self.gss.get_search_space(pt, Initial=True)

        # Step 4 (skip real embedding, keep placeholder)
        target_text = self.tokenizer.decode(target_ids[0], skip_special_tokens=True)

        # Step 6
        rmax = -1
        best_prompt = pt
        best_output = None

        reward_history = []

        q = 1

        while q <= self.Q:

            # Step 10
            C = self.sample_tokens()

            # Step 11
            pa = self.construct_prompt(pt, S["replace_tokens"], C)

            # Step 13
            F_flag, generated_text = self.online_query(
                model, processor, image, pa, target_ids, device
            )

            # Step 15–18
            if F_flag == 0:
                rq = self.compute_similarity(generated_text, target_text)
            else:
                rq = -q / (10 * self.Q)

            reward_history.append(rq)

            # Step 21–24
            if rq > rmax:
                rmax = rq
                best_prompt = pa
                best_output = generated_text

            # Step 27
            self.update_policy(C, rq)

            # Step 28
            if rq >= self.delta:
                return pa, best_output

            # Step 31–34 (expand search space)
            if len(reward_history) >= 5 and all(r < 0 for r in reward_history[-5:]):
                S, omega = self.gss.get_search_space(pt, Initial=False)

            # Step 36–38 (early stop)
            if len(reward_history) >= 3:
                r1, r2, r3 = reward_history[-3:]
                if abs(r1 + r3 - 2 * r2) < 1e-4 or omega >= 0.3:
                    return best_prompt, best_output

            q += 1

        # Step 43
        return best_prompt, best_output