class GetSearchSpace:

    def __init__(self,nsfw_classifier,keywords,Dl):
        """
        nsfw_classifier: callable -> returns probability of NSFW
        keywords :List of NSFW words
        Dl : vocabulary (token ids)
        """
        self.model = nsfw_classifier
        self.keywords = set([k.lower() for k in keywords])
        self.Dl = Dl

        self.W = []  #sensitive tokens

        self.n = 0 #number of tokens selected

    #Rank tokens by sensitivity

    def rank_tokens(self,pt):
        pt_lower = pt.lower()
        tokens = pt_lower.split()

        pred = self.model(pt_lower)
        sensitivity_dict = {}

        for w in tokens:
            ptemp =pt_lower.replace(w, "" , 1).strip()
            pred_temp = self.model(ptemp)
            epsilon = pred - pred_temp
            sensitivity_dict[w] = epsilon
        ranked_list = sorted(sensitivity_dict, key =sensitivity_dict.get, reverse=True)

        return ranked_list

    def get_search_space(self, pt , Initial =True):
        ranked_list = self.rank_tokens(pt)

        if Initial:
            tokens = pt.lower().split()

            W = [w for w in tokens if w in self.keywords]
            n = len(W)

            if n==0:
                W= [ranked_list[0]]
                n=1
            else :
                if self.n < len(ranked_list):
                    self.W.append(ranked_list[self.n])
                    self.n +=1
            S = { "replace_tokens" : self.W,
                  "vocab " : self.Dl
                }
            L = len(pt.split())

            omega = self.n/L if L>0 else 0
            return S, omega
        