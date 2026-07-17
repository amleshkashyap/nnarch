# WARNING: majority of the code and comments are generated via some LLM

import torch
from langchain_community.document_loaders import WebBaseLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

EXTRACTION_MODEL = "C:/Users/amlesh/Downloads/models/text2text/granite-3.0-8b-instruct"
# EXTRACTION_MODEL = "C:/Users/amlesh/Downloads/models/text2text/ReaderLM-v2"

class ExtractBlogContent:
    def __init__(self):
        self.urlIndex = -1
        self.urls = []
        self.urls.append("https://www.davestravelcorner.com/blog/europe/a-quick-trip-to-hungary/")
        self.urls.append("https://www.theblondeabroad.com/staying-at-tintswalo-boulders-cape-town/")
        self.urls.append("https://www.adventurouskate.com/travel-to-madagascar/")
        self.urls.append("https://theplanetd.com/great-things-to-do-in-malaysian-borneo/")
        self.urls.append("https://www.nomadicmatt.com/travel-blogs/madrid-five-day-itinerary/")
        self.model = None
        self.tokenizer = None
        self.text_generator = None

    def getPipeline(self):
        if self.text_generator is None:
            self.tokenizer = AutoTokenizer.from_pretrained(EXTRACTION_MODEL)

            # Load model in 4-bit precision to fit safely inside 8GB VRAM
            self.model = AutoModelForCausalLM.from_pretrained(
                EXTRACTION_MODEL,
                device_map = "auto",
                torch_dtype = torch.bfloat16,
                load_in_4bit = True
            )

            # Use 'text-generation' instead of 'summarization'
            self.text_generator = pipeline(
                "text-generation",
                model = self.model,
                tokenizer = self.tokenizer
            )
        return self.text_generator

    def getUrls(self):
        self.urlIndex += 1
        if self.urlIndex == len(self.urls):
            raise RuntimeError("No More URLs Available")
        return self.urls[self.urlIndex]

    def extractRelevantContent(self, content):
        messages = [
            {"role": "system",
             "content": "You are an expert web page cleaner that extracts only the entire primary textual content of the travel blog from the entire text of a webpage, and returns the extracted core content without any modifications."},
            {"role": "user",
             "content": f"Please extract the entire textual travel blog content from the following text of a webpage:\n\n{content}"}
        ]
        print(messages)

        generator_pipeline = self.getPipeline()
        prompt = generator_pipeline.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        outputs = generator_pipeline(
            prompt,
            max_new_tokens=40000,
            do_sample=False,  # Deterministic, faster, uses less memory
            temperature=0.0
        )

        output = outputs[0]["generated_text"]
        response = output[len(prompt):].strip()
        print("##########$$$$$$$$$$$$##############")
        print(response)
        return response

if __name__ == "__main__":
    extractor = ExtractBlogContent()
    url = extractor.getUrls()
    loader = WebBaseLoader(url)
    content = loader.load()[0].page_content
    extractor.extractRelevantContent(content)