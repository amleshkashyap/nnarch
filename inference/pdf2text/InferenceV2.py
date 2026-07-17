# WARNING: majority of the code and comments are generated via some LLM
# THIS IS NOT FULLY TESTED

import time
import torch
from pypdf import PdfReader
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq, pipeline, AutoModelForCausalLM, AutoTokenizer

# Update as required
# VLM_MODEL_ID = "ibm-granite/granite-docling-258M"
VLM_MODEL_ID = "C:/Users/amlesh/Downloads/models/pdf2text/granite-docling-258M"
SUMMARY_MODEL_ID = "C:/Users/amlesh/Downloads/models/text2text/granite-3.0-8b-instruct"

class PdfToTextInferenceV2:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32

        # Load VLM lazily only if needed to keep GPU free initially
        self.vlmModel = None
        self.vlmProcessor = None

    def loadVlm(self):
        if self.vlmModel is None:
            self.vlmProcessor = AutoProcessor.from_pretrained(VLM_MODEL_ID)
            # Use bfloat16 and empty cache to drastically lower VRAM usage
            self.vlmModel = AutoModelForVision2Seq.from_pretrained(
                VLM_MODEL_ID,
                torch_dtype = self.torchDtype,
                device_map = self.device,
            )
        return self.vlmModel


    def parsePdfHybrid(self, pdf_path: str) -> str:
        doc = PdfReader(pdf_path)
        fullText = []

        for page_num, page in enumerate(doc.pages):
            text = page.extract_text().strip()
            image_list = page.images

            if len(text) < 50 and len(image_list) > 0:
                print(f"[Page {page_num + 1}] Scanned page detected. Invoking VLM fallback...")
                self.loadVlm()

                pix = page.get_pixmap(dpi=150)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

                inputs = self.vlmProcessor(
                    images = img,
                    return_tensors = "pt"
                ).to("cuda", torch.bfloat16)

                with torch.no_grad():
                    generated_ids = self.vlmModel.generate(
                        **inputs,
                        max_new_tokens = 1024
                    )

                vlm_text = self.vlmProcessor.batch_decode(
                    generated_ids,
                    skip_special_tokens = True
                )[0]
                fullText.append(vlm_text)

                # Free VRAM aggressively after execution
                torch.cuda.empty_cache()
            else:
                # Native text found, skip the GPU entirely
                print(f"[Page {page_num + 1}] Native text extracted via CPU.")
                fullText.append(text)

        return "\n\n--- PAGE BREAK ---\n\n".join(fullText)

    def getSummarizerPipeline(self):
        tokenizer = AutoTokenizer.from_pretrained(SUMMARY_MODEL_ID)

        # Load model in 4-bit precision to fit safely inside 8GB VRAM
        model = AutoModelForCausalLM.from_pretrained(
            SUMMARY_MODEL_ID,
            device_map = "auto",
            torch_dtype = torch.bfloat16,
            load_in_4bit = True  # Crucial flag to prevent OOM
        )

        # Use 'text-generation' instead of 'summarization'
        text_generator = pipeline(
            "text-generation",
            model = model,
            tokenizer = tokenizer
        )
        return text_generator

    def summarizeText(self, extractedText: str, generatorPipeline) -> str:
        # Build a standard instruction format using Granite's chat template
        messages = [
            {"role": "system",
             "content": "You are a helpful assistant that writes concise summaries of provided documents."},
            {"role": "user",
             "content": f"Please provide a comprehensive summary of the following text:\n\n{extractedText}"}
        ]

        # Format the prompt automatically for the model
        prompt = generatorPipeline.tokenizer.apply_chat_template(
            messages,
            tokenize = False,
            add_generation_prompt = True
        )

        # Run text generation safely
        outputs = generatorPipeline(
            prompt,
            max_new_tokens = 400,
            do_sample = False,  # Deterministic, faster, uses less memory
            temperature = 0.0
        )

        # Extract only the newly generated response text
        generated_text = outputs[0]["generated_text"]
        response = generated_text[len(prompt):].strip()
        return response


if __name__ == "__main__":
    inference = PdfToTextInferenceV2()
    start_time = time.perf_counter()
    extracted_text = inference.parsePdfHybrid("arcAGI.pdf")
    end_time = time.perf_counter()
    runtime = end_time - start_time
    print(f"Runtime For PDF Parsing: {runtime:.6f} seconds")
    generator = inference.getSummarizerPipeline()
    start_time = time.perf_counter()
    result = inference.summarizeText(extracted_text, generator)
    end_time = time.perf_counter()
    runtime = end_time - start_time
    print(f"Runtime For Summarization: {runtime:.6f} seconds")
    print(result)
    with open("output.txt", "w") as text_file:
        text_file.write(result)