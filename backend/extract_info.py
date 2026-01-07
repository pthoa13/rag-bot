import base64
from pdf2image import convert_from_path, pdfinfo_from_path
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Optional, List
import io
from dotenv import load_dotenv

load_dotenv()


# --- Schema Pydantic (Keep as is) ---
class ArticleInfo(BaseModel):
    Title: Optional[str] = Field(None, description="The main title of the article")
    Authors: Optional[List[str]] = Field(
        None, description="List of author names", alias="Author(s)"
    )
    Corresponding_Author_Contact: Optional[str] = Field(
        None,
        description="Email or contact info for the corresponding author",
        alias="Corresponding Author Contact",
    )
    Affiliations: Optional[List[str]] = Field(
        None, description="List of author affiliations", alias="Affiliation(s)"
    )
    Abstract: Optional[str] = Field(None, description="The abstract of the paper")
    Keywords: Optional[List[str]] = Field(
        None, description="List of keywords", alias="Keywords"
    )
    Publication_Date: Optional[str] = Field(
        None, description="Date of publication", alias="Publication Date"
    )
    Journal_Name: Optional[str] = Field(
        None, description="Name of the journal", alias="Journal Name"
    )
    Volume_Issue_Page: Optional[str] = Field(
        None,
        description="Volume, Issue, and/or Page numbers",
        alias="Volume / Issue / Page Numbers",
    )
    DOI: Optional[str] = Field(None, description="Digital Object Identifier")
    ORCID_IDs: Optional[List[str]] = Field(
        None, description="List of ORCID IDs", alias="ORCID IDs"
    )
    Funding_Info: Optional[str] = Field(
        None, description="Funding information", alias="Funding Info"
    )
    Data_Availability_Statement: Optional[str] = Field(
        None,
        description="Statement on data availability",
        alias="Data Availability Statement",
    )


# --- HELPER FUNCTIONS (UPDATED) ---
def convert_pdf_pages_to_base64_images(
    file_name: str, poppler_bin_path: Optional[str] = None
):
    """
    Convert page 1, 2, and the LAST page of the PDF
    into a list of base64 images.
    """
    try:
        # 1. Get total number of pages
        info = pdfinfo_from_path(file_name, poppler_path=poppler_bin_path)
        page_count = info["Pages"]
    except Exception as e:
        print(f"Error getting PDF info (check poppler): {e}")
        return []

    if page_count == 0:
        print("PDF has no pages.")
        return []

    # 2. Build the list of pages to process
    # Use set to automatically remove duplicates
    pages_to_process = set()

    # Add page 1 (if file has at least 1 page)
    if page_count >= 1:
        pages_to_process.add(1)

    # Add page 2 (if file has at least 2 pages)
    if page_count >= 2:
        pages_to_process.add(2)

    # Add last page (if file has pages)
    if page_count > 0:
        pages_to_process.add(page_count)

    # Sort to process in order (e.g., [1, 2, 10] instead of [1, 10, 2])
    sorted_pages = sorted(list(pages_to_process))

    base64_images = []

    # 3. Loop through selected pages and convert
    print(f"Will process pages: {sorted_pages}")
    for page_num in sorted_pages:
        print(f"Processing page {page_num}...")
        try:
            img = convert_from_path(
                file_name,
                first_page=page_num,
                last_page=page_num,
                poppler_path=poppler_bin_path,
            )[
                0
            ]  # Get image

            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            base64_images.append(base64.b64encode(buffered.getvalue()).decode("utf-8"))
        except Exception as e:
            print(f"Error converting page {page_num}: {e}")

    return base64_images


# --- MAIN FUNCTION (UPDATED) ---
def extract_info_vision(file_name: str):
    # 1. Convert PDF to base64 images (page 1, 2, last)

    # *** NOTE FOR WINDOWS ***
    # poppler_path = r"C:\Program Files\poppler\bin"
    # pdf_images_base64 = convert_pdf_pages_to_base64_images(file_name, poppler_bin_path=poppler_path)

    # If Poppler is already in PATH (macOS, Linux)
    pdf_images_base64 = convert_pdf_pages_to_base64_images(file_name)

    if not pdf_images_base64:
        print("Could not convert any PDF pages to images.")
        return None

    # 2. Define parser (keep as is)
    parser = PydanticOutputParser(pydantic_object=ArticleInfo)

    # 3. Create prompt for vision model
    prompt_messages = [
        (
            "system",
            "You are an AI assistant specializing in extracting metadata from scientific article images. "
            "Analyze the provided images and return the information in JSON format. "
            "Only return valid JSON according to the schema.\n{format_instructions}",
        ),
        (
            "human",
            [
                {
                    "type": "text",
                    # Update prompt text
                    "text": "These are pages 1, 2, and the last page of a scientific article. Please extract metadata information.",
                },
                # Add each image (1, 2, last) to message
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

    # 4. Use vision model (e.g., gpt-4o)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    chain = prompt | llm | parser

    # 5. Call chain
    try:
        result = chain.invoke({"format_instructions": parser.get_format_instructions()})
        return result
    except Exception as e:
        print(f"Error calling LLM or parsing output: {e}")
        return None


# --- Entry point (Keep as is) ---
if __name__ == "__main__":
    result = extract_info_vision(
        "data/DelosAngeles et al. 2016 Electroencephalographic correlates of states of concentrative meditation.pdf"
    )
    if result:
        print(result.model_dump_json(indent=2))
