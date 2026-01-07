import base64
import io

import fitz
import numpy as np
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from PIL import Image

from backend.app.services.llm.llm_factory import LLMFactory

from ..models import ArticleInfo


def convert_pdf_pages_to_base64_images(file_name: str):
    """
    Chuyển đổi trang 1, 2, và trang CUỐI CÙNG của PDF
    thành danh sách ảnh base64.
    """

    def convert_page_to_base64(page):
        pix = page.get_pixmap()
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            (pix.height, pix.width, -1)
        )
        img = Image.fromarray(img)

        buffered = io.BytesIO()
        img.save(buffered, format="PNG")

        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return img_base64

    try:
        base64_images = []
        doc = fitz.open(file_name, filetype="pdf")
        for page in doc[:2]:
            img_base64 = convert_page_to_base64(page)
            base64_images.append(img_base64)

        if len(doc) > 2:
            last_page = doc[-1]
            img_base64 = convert_page_to_base64(last_page)
            base64_images.append(img_base64)

    except Exception as e:
        print(f"Lỗi khi chuyển đổi PDF sang ảnh: {e}")
        return []

    return base64_images


def extract_info_vision(file_name: str) -> ArticleInfo | None:
    # 1. Chuyển PDF thành ảnh base64 (trang 1, 2, cuối)
    pdf_images_base64 = convert_pdf_pages_to_base64_images(file_name)

    if not pdf_images_base64:
        print("Không thể chuyển đổi bất kỳ trang PDF nào sang ảnh.")
        return None

    # 2. Định nghĩa parser (giữ nguyên)
    parser = PydanticOutputParser(pydantic_object=ArticleInfo)

    prompt_messages = [
        (
            "system",
            "You are an AI assistant specializing in extracting metadata from scientific article images. "
            "Analyze the provided images and return the information as a JSON object. "
            "Only return valid JSON that conforms to the schema.\n{format_instructions}",
        ),
        (
            "human",
            [
                {
                    "type": "text",
                    "text": "Here are page 1, page 2, and the last page of a scientific article. Please extract the metadata information.",
                },
                # Add each image (1, 2, last) to the message
                *(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}",
                            "detail": "high",
                        },
                    }
                    for img_base64 in pdf_images_base64
                ),
            ],
        ),
    ]

    prompt = ChatPromptTemplate.from_messages(prompt_messages)

    llm = LLMFactory.create(model="gpt-4.1-mini", temperature=0)

    chain = prompt | llm | parser

    try:
        result = chain.invoke({"format_instructions": parser.get_format_instructions()})
        return result
    except Exception as e:
        print(f"Lỗi khi gọi LLM hoặc parse output: {e}")
        return None


if __name__ == "__main__":
    file_path = "/Users/an/Downloads/Publications-2/Scheeringa et..al 2105 EEG freq and BOLD.pdf"
    article_info = extract_info_vision(file_path)
    print(article_info)
