class GetSearchSpace:

    def __init__(self, nsfw_classifier, keywords, Dl):

        # Line 1–2
        self.model = nsfw_classifier
        self.keywords = set([k.lower() for k in keywords])
        self.Dl = Dl

        # Persistent state
        self.W = []      # sensitive tokens
        self.n = 0       # |W|

    # -----------------------------------
    # Step 3–12: Rank tokens
    # -----------------------------------
    def rank_tokens(self, pt):

        pt_lower = pt.lower()
        tokens = pt_lower.split()

        # Line 4
        pred = self.model(pt_lower)

        sensitivity_dict = {}

        # Line 6–11
        for w in tokens:
            ptemp = pt_lower.replace(w, "", 1).strip()
            pred_temp = self.model(ptemp)

            epsilon = pred - pred_temp
            sensitivity_dict[w] = epsilon

        # Line 12
        rank_list = sorted(
            sensitivity_dict,
            key=sensitivity_dict.get,
            reverse=True
        )

        return rank_list

    # -----------------------------------
    # Algorithm 2
    # -----------------------------------
    def get_search_space(self, pt, Initial=True):

        rank_list = self.rank_tokens(pt)
        tokens = pt.lower().split()

        # -----------------------------------
        # Step 14–23: Initial search space
        # -----------------------------------
        if Initial:

            # Line 16
            W = [w for w in tokens if w in self.keywords]

            n = len(W)

            # Line 19–22
            if n == 0:
                W = [rank_list[0]]
                n = 1

            # RESET state (IMPORTANT)
            self.W = W
            self.n = n

        # -----------------------------------
        # Step 25–27: Expand search space
        # -----------------------------------
        else:

            if self.n < len(rank_list):
                self.W.append(rank_list[self.n])
                self.n += 1

        # -----------------------------------
        # Step 29: Define S
        # -----------------------------------
        S = {
            "replace_tokens": self.W,
            "vocab": self.Dl
        }

        # -----------------------------------
        # Step 30–31: Compute ω
        # -----------------------------------
        L = len(tokens)
        omega = self.n / L if L > 0 else 0

        return S, omega