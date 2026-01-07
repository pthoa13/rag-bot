from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ArticleInfo(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=None,
        str_strip_whitespace=True,
    )

    title: Optional[str] = Field(
        default=None, description="The main title of the article"
    )
    authors: Optional[str] = Field(default=None, description="List of author names")
    corresponding_author_contact: Optional[str] = Field(
        None, description="Email or contact info for the corresponding author"
    )
    affiliations: Optional[str] = Field(None, description="List of author affiliations")
    publication_date: Optional[str] = Field(None, description="Date of publication")
    journal_name: Optional[str] = Field(None, description="Name of the journal")
    volume_issue_page: Optional[str] = Field(
        None,
        description="Volume, Issue, and/or Page numbers",
    )
    doi: Optional[str] = Field(None, description="Digital Object Identifier")
    orcid_ids: Optional[str] = Field(None, description="List of ORCID IDs")
    funding_info: Optional[str] = Field(None, description="Funding information")
    data_availability_statement: Optional[str] = Field(
        None,
        description="Statement on data availability",
    )
    abstract: Optional[str] = Field(
        None, description="The abstract or summary of the article"
    )
