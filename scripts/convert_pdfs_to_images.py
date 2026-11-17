"""Convert every PDF in data/pdf into overlapping color crops in data/images."""

from src.config import DATA_DIR, IMAGES_DIR
from src.pdf_to_img import convert_pdfs_to_images


def main():
    pdf_paths = sorted(DATA_DIR.joinpath("pdf").glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDF files found in {DATA_DIR / 'pdf'}.")
        return

    convert_pdfs_to_images(
        pdf_paths,
        last_page_table_of_contents=0,
        output_folder=IMAGES_DIR,
    )


if __name__ == "__main__":
    main()
