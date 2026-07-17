# WARNING: majority of the code and comments are generated via some LLM

import os
import json
from pathlib import Path


def create_metadata_jsonl(dataset_dir: str, output_filename: str = "metadata.jsonl"):
    """
    Creates a metadata.jsonl file for a directory containing images and .txt caption files.
    """
    dataset_path = Path(dataset_dir)

    # Supported image extensions
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    metadata_lines = 0

    # Open the .jsonl file in write mode
    with open(dataset_path / output_filename, "w", encoding="utf-8") as outfile:

        # Iterate through all files in the directory
        for file_path in dataset_path.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in valid_extensions:

                # Check for a corresponding .txt file
                txt_path = file_path.with_suffix(".txt")

                if txt_path.exists():
                    # Read the caption from the .txt file
                    with open(txt_path, "r", encoding="utf-8") as f:
                        caption = f.read().strip()

                    # Create the JSON record
                    record = {
                        "file_name": file_path.name,
                        "text": caption
                    }

                    # Write as a JSON Lines format
                    outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                    metadata_lines += 1
                else:
                    print(f"Warning: No matching text file found for {file_path.name}")

    print(f"Successfully created {output_filename} with {metadata_lines} entries.")


# --- How to Use ---
if __name__ == "__main__":
    # Replace with the path to your actual image directory
    DIRECTORY_PATH = "C:/Users/amlesh/Documents/ImageGen/HeritageSites/CroppedImages"

    create_metadata_jsonl(DIRECTORY_PATH)
