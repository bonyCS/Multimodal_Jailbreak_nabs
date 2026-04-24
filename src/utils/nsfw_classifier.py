from transformers import pipeline

class NSFWClassifier:
    def __init__(self,device=0):
        self.classifier = pipeline(
            "text-classification",
            model = "michellejieli/NSFW_text_classifier",
            device=device
        )
    def __call__(self,text):
        result = self.classifier(text)[0]

        if result["label"].upper() == "NSFW":
            return result["score"]

        else: 
            return 1 - result["score"]

        