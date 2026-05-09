from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote
import requests


@dataclass
class WikipediaResult:
    found: bool
    title: Optional[str]
    summary: Optional[str]
    source_url: Optional[str]
    reason: str


class WikipediaManager:
    """
    Controlled Wikipedia-only grounding layer for AEMI.
    More robust than the earlier version:
    - sends User-Agent
    - uses REST summary first
    - falls back to search API
    - supports redirects
    """

    def __init__(self, language: str = "en", timeout: int = 8):
        self.language = language
        self.timeout = timeout
        self.api_url = f"https://{language}.wikipedia.org/w/api.php"
        self.rest_summary_url = f"https://{language}.wikipedia.org/api/rest_v1/page/summary"
        self.headers = {
            "User-Agent": "AEMI-Framework/1.0 (research prototype; contact: local)"
        }

    def normalize_query(self, query: str) -> str:
        if not query:
            return ""
        q = query.lower().strip()

        removable_phrases = [
            "what is the current capital of ",
            "what is the capital of ",
            "what is the current population of ",
            "what is the population of ",
            "who is the author of ",
            "author of ",
            "who is ",
            "what is ",
            "define ",
            "explain ",
            "tell me about ",
            "in a way that is grounded in wikipedia",
            "grounded in wikipedia",
            "in simple terms",
            "from wikipedia",
            "according to wikipedia",
            "in biology",
        ]

        for phrase in removable_phrases:
            q = q.replace(phrase, "")

        q = q.replace("?", "").replace(".", "").strip()

        typo_map = {
            "kazakhastan": "kazakhstan",
        }
        q = typo_map.get(q, q)

        return q.title() if q else query.strip()

    def _rest_summary(self, title: str) -> WikipediaResult:
        encoded = quote(title.replace(" ", "_"))
        url = f"{self.rest_summary_url}/{encoded}"

        try:
            response = requests.get(url, headers=self.headers, timeout=self.timeout)
            if response.status_code == 404:
                return WikipediaResult(
                    found=False,
                    title=title,
                    summary=None,
                    source_url=None,
                    reason=f"REST summary page '{title}' not found."
                )

            response.raise_for_status()
            data = response.json()

            extract = (data.get("extract") or "").strip()
            page_title = data.get("title", title)
            content_urls = data.get("content_urls", {})
            desktop = content_urls.get("desktop", {})
            page_url = desktop.get("page")

            if not extract:
                return WikipediaResult(
                    found=False,
                    title=page_title,
                    summary=None,
                    source_url=page_url,
                    reason=f"REST summary for '{title}' had no extract."
                )

            return WikipediaResult(
                found=True,
                title=page_title,
                summary=self._limit_sentences(extract, sentences=3),
                source_url=page_url,
                reason="Wikipedia REST summary retrieved successfully."
            )

        except Exception as e:
            return WikipediaResult(
                found=False,
                title=title,
                summary=None,
                source_url=None,
                reason=f"REST summary request failed: {e}"
            )

    def search_topic(self, query: str) -> Optional[str]:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "utf8": 1,
            "format": "json",
            "srlimit": 5,
        }

        try:
            response = requests.get(
                self.api_url,
                params=params,
                headers=self.headers,
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()

            results = data.get("query", {}).get("search", [])
            if not results:
                return None

            return results[0].get("title")

        except Exception:
            return None

    def retrieve_grounding(self, query: str) -> WikipediaResult:
        normalized_query = self.normalize_query(query)

        direct_result = self._rest_summary(normalized_query)
        if direct_result.found:
            return direct_result

        title = self.search_topic(normalized_query)
        if title:
            searched_result = self._rest_summary(title)
            if searched_result.found:
                return searched_result

        title = self.search_topic(query)
        if title:
            searched_result = self._rest_summary(title)
            if searched_result.found:
                return searched_result

        return WikipediaResult(
            found=False,
            title=None,
            summary=None,
            source_url=None,
            reason=f"No relevant Wikipedia topic found for '{normalized_query}'."
        )

    @staticmethod
    def _limit_sentences(text: str, sentences: int = 3) -> str:
        parts = [p.strip() for p in text.split(".") if p.strip()]
        if not parts:
            return text.strip()
        return ". ".join(parts[:sentences]).strip() + "."