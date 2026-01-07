from docling.document_converter import DocumentConverter

converter = DocumentConverter()


def pdf2md(file_path: str) -> str:
    result = converter.convert(file_path)
    doc = result.document
    markdown_content = doc.export_to_markdown()
    return markdown_content


if __name__ == "__main__":
    pdf_path = "/Users/an/Downloads/Publications-2/Bazanova & Vernon 2013 Interpreting EEG alpha activity.pdf"
    md_content = pdf2md(pdf_path)
    print(md_content)
