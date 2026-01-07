import asyncio
import re
import xml.etree.ElementTree as ET
from http import HTTPStatus
from typing import Any, Dict, List, Optional

import aiohttp
import requests


class OpenAlexClientError(Exception):
    """Custom exception for OpenAlex API errors."""

    pass


class OpenAlexClient:
    """Client for fetching data and metrics from the OpenAlex API."""

    def __init__(self, openalex_base: str, email: str):
        self.openalex_base = openalex_base
        self.session = requests.Session()
        self.headers = {"User-Agent": f"mailto:{email}"}
        self.email = email

    def _make_request(self, url: str, params: Optional[Dict[str, Any]] = None) -> Dict:
        try:
            response = self.session.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code
            if status_code == HTTPStatus.NOT_FOUND:
                raise OpenAlexClientError(f"Resource not found (404) at {url}") from e
            raise OpenAlexClientError(
                f"HTTP error {status_code} fetching data from {url}: {e}"
            ) from e
        except requests.exceptions.RequestException as e:
            raise OpenAlexClientError(f"Network or request error for {url}: {e}") from e
        except Exception as e:
            raise OpenAlexClientError(f"An unexpected error occurred: {e}") from e

    def _get_empty_metrics(self) -> Dict[str, Any]:
        return {
            "citation_count": None,
            "journal_impact_2yr": None,
            "n_subjects": 0,
            "subjects": [],
        }

    def get_openalex_metrics(self, doi: str) -> Dict[str, Any]:
        if not doi:
            return self._get_empty_metrics()

        try:
            url = f"{self.openalex_base}/works/doi:{doi}"
            work = self._make_request(url)
            citation_count = work.get("cited_by_count", 0)
            topics = work.get("topics", [])
            subjects = [
                topic.get("display_name")
                for topic in topics
                if topic.get("display_name")
            ]
            n_subjects = len(subjects)
            primary_location = work.get("primary_location", {})
            source = primary_location.get("source", {})
            journal_id = (
                source.get("id", "").split("/")[-1] if source.get("id") else None
            )
            journal_impact = (
                self._calculate_journal_impact(journal_id) if journal_id else None
            )

            return {
                "citation_count": citation_count,
                "journal_impact_2yr": journal_impact,
                "n_subjects": n_subjects,
                "subjects": subjects,
            }

        except OpenAlexClientError as e:
            print(f"Error fetching OpenAlex metrics for DOI {doi}: {e}")
            return self._get_empty_metrics()
        except Exception as e:
            print(f"Unexpected error processing OpenAlex data for DOI {doi}: {e}")
            return self._get_empty_metrics()

    def _calculate_journal_impact(
        self, journal_id: str, target_year: int = 2024
    ) -> Optional[float]:
        if not journal_id:
            return None

        pub_year_1 = target_year - 2
        pub_year_2 = target_year - 1

        url = f"{self.openalex_base}/works"

        params = {
            "filter": f"primary_location.source.id:{journal_id},publication_year:{pub_year_1}|{pub_year_2}",
            "per_page": 200,
            "mailto": self.email,
        }

        try:
            data = self._make_request(url, params=params)
            works = data.get("results", [])
        except OpenAlexClientError:
            return None

        if not works:
            return None

        total_citations = 0
        for work in works:
            counts_by_year = work.get("counts_by_year")
            if counts_by_year and counts_by_year[0].get("year") == target_year:
                total_citations += counts_by_year[0].get("cited_by_count", 0)

        articles_count = len(works)
        impact_factor = total_citations / articles_count if articles_count > 0 else 0
        return round(impact_factor, 3)


# Respect NCBI policy: identify tool & email
NCBI_TOOL = "paper_agent"
NCBI_EMAIL = "munvicha1@gmail.com"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


# helper parsers
def _get_text(elem: Optional[ET.Element]) -> Optional[str]:
    if elem is None:
        return None
    return "".join(elem.itertext()).strip() or None


def _parse_pubdate(pubdate_elem: Optional[ET.Element]) -> Optional[str]:
    if pubdate_elem is None:
        return None
    # prefer <Year>, else try MedlineDate
    year = pubdate_elem.findtext("Year")
    if year:
        return year
    medline = pubdate_elem.findtext("MedlineDate")
    if medline:
        # extract year-like token
        m = medline.strip().split()[0]
        return m
    return None


def _parse_authors(author_list_elem: Optional[ET.Element]) -> Optional[str]:
    if author_list_elem is None:
        return None
    authors = []
    for a in author_list_elem.findall("Author"):
        # handle corporate/collective names
        coll = a.findtext("CollectiveName")
        if coll:
            authors.append(coll.strip())
            continue
        last = a.findtext("LastName") or ""
        fore = a.findtext("ForeName") or a.findtext("Initials") or ""
        name = (fore + " " + last).strip() if (fore or last) else None
        if name:
            authors.append(name)
    return ", ".join(authors) if authors else None


def _parse_abstract(article_elem: ET.Element) -> Optional[str]:
    # Abstract may contain multiple AbstractText nodes with labels
    abstract_texts = []
    for abstract in article_elem.findall(".//Abstract"):
        for at in abstract.findall("AbstractText"):
            # may have label attribute
            label = at.get("Label")
            text = _get_text(at)
            if not text:
                continue
            if label:
                abstract_texts.append(f"{label}: {text}")
            else:
                abstract_texts.append(text)
    if abstract_texts:
        return "\n\n".join(abstract_texts)
    return None


def _parse_keywords(root: ET.Element) -> Optional[str]:
    kw_elems = root.findall(".//Keyword")
    kws = [k.text.strip() for k in kw_elems if k is not None and k.text]
    return ", ".join(kws) if kws else None


def _parse_doi(article_elem: ET.Element) -> Optional[str]:
    # try ArticleIdList/ArticleId[@IdType='doi']
    aid = article_elem.find(".//ArticleIdList/ArticleId[@IdType='doi']")
    if aid is not None and aid.text:
        return aid.text.strip()
    # try ELocationID with EIdType='doi'
    el = article_elem.find(".//ELocationID[@EIdType='doi']")
    if el is not None and el.text:
        return el.text.strip()
    return None


async def fetch_pubmed_metadata(
    response_text: str,
    openalex_client: OpenAlexClient,
    *,
    max_concurrency: int = 4,
    retries: int = 2,
    retry_delay: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Parse PMIDs from `response_text`, fetch PubMed EFETCH XML per PMID (async),
    extract fields and call openalex_client.get_openalex_metrics(doi) in threadpool.

    Returns list of dicts in the same shape you requested.
    """

    # --- extract urls / pmids (reuse your helpers if present) ---
    def _get_urls_from_response(response: str) -> List[str]:
        url_pattern = r"https?://[^\s\)\]]+"
        external_reference = (
            response.split("### External")[-1] if "### External" in response else None
        )
        if external_reference is not None:
            if "#### PMC Source" in external_reference:
                external_reference = external_reference.split("#### PMC Source")[0]

        if not external_reference:
            return []

        return re.findall(url_pattern, external_reference)

    def extract_pmid(url: str) -> Optional[str]:
        import re

        match = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", url)
        return match.group(1) if match else None

    urls = _get_urls_from_response(response_text)
    if not urls:
        return []

    pmids = []
    pmid_to_url = {}
    for u in urls:
        pmid = extract_pmid(u)
        if pmid and pmid not in pmids:
            pmids.append(pmid)
            pmid_to_url[pmid] = u

    if not pmids:
        return []

    sem = asyncio.Semaphore(max_concurrency)
    session_timeout = aiohttp.ClientTimeout(total=30)

    async with aiohttp.ClientSession(timeout=session_timeout) as session:

        async def _fetch_one(pmid: str) -> Dict[str, Any]:
            attempt = 0
            last_exc = None
            while attempt <= retries:
                attempt += 1
                try:
                    async with sem:
                        params = {
                            "db": "pubmed",
                            "id": pmid,
                            "retmode": "xml",
                            "tool": NCBI_TOOL,
                            "email": NCBI_EMAIL,
                        }
                        async with session.get(EFETCH_URL, params=params) as resp:
                            text = await resp.text()
                            if resp.status != 200:
                                raise RuntimeError(
                                    f"EFETCH status {resp.status}: {text[:200]}"
                                )
                            root = ET.fromstring(text)
                            pa = root.find("PubmedArticle")
                            if pa is None:
                                raise RuntimeError(
                                    "No PubmedArticle found in EFETCH result"
                                )
                            article = pa.find(".//Article")
                            if article is None:
                                article = pa  # fallback

                            doi = _parse_doi(pa)
                            title = _get_text(pa.find(".//ArticleTitle")) or _get_text(
                                article.find("ArticleTitle")
                            )
                            journal = _get_text(
                                pa.find(".//Journal/Title")
                            ) or _get_text(article.find(".//Journal/Title"))
                            year = _parse_pubdate(
                                pa.find(".//Journal/JournalIssue/PubDate")
                            )
                            authors = _parse_authors(pa.find(".//AuthorList"))
                            abstract = _parse_abstract(pa)
                            keywords = _parse_keywords(pa)

                            data: Dict[str, Any] = {
                                "pmid": pmid,
                                "original_url": pmid_to_url.get(pmid, "unknown URL"),
                                "doi": doi,
                                "title": title,
                                "journal": journal,
                                "year": year,
                                "authors": authors,
                                "abstract": abstract,
                                "keywords": keywords,
                                "chunks": "",
                            }

                            # call openalex (blocking) in threadpool if DOI exists
                            if doi:
                                try:
                                    openalex_metrics = await asyncio.to_thread(
                                        openalex_client.get_openalex_metrics, doi
                                    )
                                except Exception as oe:
                                    openalex_metrics = {}
                                    print(f"OpenAlex fetch error for DOI {doi}: {oe}")
                                data.update(
                                    {
                                        "citation_count": openalex_metrics.get(
                                            "citation_count"
                                        ),
                                        "journal_impact_2yr": openalex_metrics.get(
                                            "journal_impact_2yr"
                                        ),
                                        "n_subjects": openalex_metrics.get(
                                            "n_subjects"
                                        ),
                                        "subjects": openalex_metrics.get("subjects"),
                                    }
                                )
                            else:
                                data.update(
                                    {
                                        "citation_count": None,
                                        "journal_impact_2yr": None,
                                        "n_subjects": 0,
                                        "subjects": [],
                                    }
                                )

                            return data

                except Exception as e:
                    last_exc = e
                    await asyncio.sleep(retry_delay * attempt)
                    continue

            return {
                "pmid": pmid,
                "original_url": pmid_to_url.get(pmid, "unknown URL"),
                "error": f"Failed after {retries} retries: {last_exc}",
            }

        # schedule all
        tasks = [asyncio.create_task(_fetch_one(p)) for p in pmids]
        results = await asyncio.gather(*tasks, return_exceptions=False)

    return results
