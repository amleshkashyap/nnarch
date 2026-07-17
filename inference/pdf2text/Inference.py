# WARNING: majority of the code and comments are generated via some LLM
# THIS IS NOT FULLY TESTED

import time
from transformers import AutoProcessor, AutoModelForVision2Seq
from docling.document_converter import DocumentConverter
import torch

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/pdf2text/granite-docling-258M"
# MODEL_ID = "ibm-granite/granite-docling-258M"

class PdfToTextInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForVision2Seq.from_pretrained(
            MODEL_ID,
            dtype = self.torchDtype,
            force_download = True
        ).to(self.device)

    def parseDocument(self, pdfPath):
        converter = DocumentConverter()
        document = converter.convert(pdfPath).document
        print(document.num_pages())
        # pages = convert_from_path(
        #     pdfPath,
        #     poppler_path = "C:/Users/amlesh/Downloads/Release-26.02.0-0/poppler-26.02.0/Library/bin"
        # )

        fullDocumentText = ""

        for i, page in document.pages.items():
            page_image = page.image
            prompt = "Convert this page to docling."
            print(f"{i}: Converting to docling")

            # Prepare inputs for the Vision-Language model
            inputs = self.processor(
                text = prompt,
                images = page_image,
                return_tensors = "pt"
            ).to(self.device)

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens = 4096,
                temperature = 0.2
            )

            print(f"{i}: Decoding")

            # generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            # Decode the output (skipping the prompt tokens)
            generated_text = self.processor.batch_decode(
                generated_ids[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens = True
            )[0]

            fullDocumentText += generated_text + "\n\n"
            print(f"{i}: full doc: {fullDocumentText}")
            if i == 5:
                break

        return fullDocumentText

    def summarizeDocument(self, content):
        summaryPrompt = f"Summarize the following document:\n\n{content}"
        summaryInputs = self.processor(
            text = summaryPrompt,
            return_tensors = "pt"
        ).to(self.device)

        summaryIds = self.model.generate(
            **summaryInputs,
            max_new_tokens = 250
        )

        summary = self.processor.batch_decode(
            summaryIds,
            skip_special_tokens = True
        )[0]

        print("Document Summary:")
        print(summary)
        return summary


if __name__ == "__main__":
    pdfPath = "arcAGI.pdf"
    inference = PdfToTextInference()
    startTime = time.perf_counter()
    content = inference.parseDocument(pdfPath)
    endTime = time.perf_counter()
    runtime = endTime - startTime
    print(f"Runtime For PDF Parsing: {runtime:.6f} seconds")
    startTime = time.perf_counter()
    result = inference.summarizeDocument(content)
    endTime = time.perf_counter()
    runtime = endTime - startTime
    print(f"Runtime For Summarization: {runtime:.6f} seconds")