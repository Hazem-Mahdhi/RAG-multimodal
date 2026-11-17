"""Convert PDF pages into overlapping color image crops."""

import os
import pypdfium2 as pdfium
from PIL import Image
from .config import IMAGES_DIR

def resize_image(image, max_size):
    """Redimensionne une image PIL pour qu'elle tienne dans max_size."""
    if image.width > max_size:
        ratio = max_size / image.width
        new_height = int(image.height * ratio)
        return image.resize((max_size, new_height), Image.Resampling.LANCZOS)
    return image

def convert_pdfs_to_images(
    pdf_paths,
    last_page_table_of_contents,
    output_folder=IMAGES_DIR,
):
    all_images = []
    all_source_names = []
    os.makedirs(output_folder, exist_ok=True)
    
    for path in pdf_paths:
        try:
            pdf = pdfium.PdfDocument(path)
            filename = os.path.basename(path)

            # Last page of the table of contents to avoid including it
            for i in range(last_page_table_of_contents,len(pdf)):
                pil_image = pdf[i].render(scale=3.0).to_pil()
                pil_image = pil_image.convert("RGB")
                pil_image = resize_image(pil_image, 2048)
                w,h = pil_image.size

                crops_coords = [
                    (0, 0, w, int(h * 0.50)),
                    (0, int(h * 0.25), w, int(h * 0.75)),
                    (0, int(h * 0.50), w, h),
                ]

                suffixes = ["_1_0-50", "_2_25-75", "_3_50-100"]
                
                for j, box in enumerate(crops_coords):
                    cropped_image = pil_image.crop(box)

                    all_images.append(cropped_image)
                    all_source_names.append(f"{filename} | Page {i+1} | Crop {suffixes[j]}")
                    
                    output_path = os.path.join(output_folder, f"{filename}_Page_{i+1}_Crop_{suffixes[j]}.png")
                    cropped_image.save(output_path, optimize=False, format='PNG')

                if i + 1 < len(pdf):
                    next_image = pdf[i + 1].render(scale=3.0).to_pil()
                    next_image = resize_image(next_image.convert("RGB"), 2048)
                    next_w, next_h = next_image.size
                    bottom_current = pil_image.crop((0, int(h * 0.75), w, h))
                    top_next = next_image.crop((0, 0, next_w, int(next_h * 0.25)))

                    transition_image = Image.new(
                        "RGB",
                        (max(w, next_w), bottom_current.height + top_next.height),
                    )
                    transition_image.paste(bottom_current, (0, 0))
                    transition_image.paste(top_next, (0, bottom_current.height))

                    all_images.append(transition_image)
                    all_source_names.append(
                        f"{filename} | Pages {i+1}-{i+2} | Crop _4_75-125"
                    )
                    transition_output_path = os.path.join(
                        output_folder,
                        f"{filename}_Pages_{i+1}-{i+2}_Crop__4_75-125.png",
                    )
                    transition_image.save(
                        transition_output_path,
                        optimize=False,
                        format="PNG",
                    )
                
        except Exception as e:
            print(f"⚠️ Error reading file {path}: {e}")
            
    return all_images, all_source_names

if __name__ == "__main__":
    from pathlib import Path

    pdf_paths = sorted(Path("data/pdf").glob("*.pdf"))
    convert_pdfs_to_images(pdf_paths, last_page_table_of_contents=0)