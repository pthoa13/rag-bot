import asyncio
import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
from urllib.parse import quote

import requests
from Bio import Entrez

from .openalex import OpenAlexClient

Entrez.email = "munvicha1@gmail.com"

OPENALEX_BASE = "https://api.openalex.org"
CONTACT_EMAIL = "munvicha1@gmail.com"

OPENALEX_CLIENT = OpenAlexClient(OPENALEX_BASE, CONTACT_EMAIL)


def _search_ids(
    term: str, db: str, max_results: int = 10, sort: str = "relevance"
) -> List[str]:
    try:
        handle = Entrez.esearch(db=db, term=term, retmax=max_results, sort=sort)
        record = Entrez.read(handle)
        handle.close()
        return record.get("IdList", [])
    except Exception:
        return []


def _fetch_summaries(ids: List[str], db: str) -> List[Dict]:
    if not ids:
        return []
    ids_str = ",".join(ids)
    try:
        handle = Entrez.esummary(db=db, id=ids_str)
        records = Entrez.read(handle)
        handle.close()
        return records if isinstance(records, list) else [records]
    except Exception:
        return []


def _fetch_xml_content(id_: str) -> str:
    handle = Entrez.efetch(db="pmc", id=id_, retmode="xml")
    text = handle.read()
    handle.close()
    return text


def _parse_pmc_abstract(xml_text: str) -> Optional[str]:
    """
    Parse PMC XML text and extract the abstract (joins <p> elements).
    Returns None if no abstract found or on parse error.
    """
    if not xml_text:
        return None
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return None

    para_texts = []
    for abs_elem in root.findall(".//abstract"):
        p_texts = []
        for p in abs_elem.findall(".//p"):
            t = "".join(p.itertext()).strip()
            if t:
                p_texts.append(t)
        if p_texts:
            para_texts.append("\n\n".join(p_texts))
        else:
            whole = "".join(abs_elem.itertext()).strip()
            if whole:
                para_texts.append(whole)
    if para_texts:
        return "\n\n".join(para_texts)
    return None


async def search_pmc_article(query: str, max_results: int = 10):
    db = "pmc"
    search_term = query
    ids = await asyncio.to_thread(_search_ids, search_term, db, max_results)
    if not ids:
        return "No results found."

    records = await asyncio.to_thread(_fetch_summaries, ids, db)
    metadata_info = []
    for record in records:
        pmc_id = record.get("ArticleIds", {}).get("pmcid", "")
        doi = record.get("DOI", "")
        metadata = await asyncio.to_thread(
            OPENALEX_CLIENT.get_openalex_metrics, doi=doi
        )
        record.update(metadata)
        full_text_xml = await asyncio.to_thread(_fetch_xml_content, pmc_id[3:])
        abstract = await asyncio.to_thread(_parse_pmc_abstract, full_text_xml)
        record["Abstract"] = abstract or record.get("Abstract", "")
        record["full_text_xml"] = full_text_xml
        metadata_info.append(record)
    return metadata_info


if __name__ == "__main__":

    import asyncio

    out = asyncio.run(search_pmc_article("fMRI networks", max_results=1))
    print(out)
