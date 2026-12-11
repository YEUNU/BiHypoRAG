"""MS GraphRAG benchmark runner using graphrag.api local_search."""
import re
from typing import Any, Optional

import pandas as pd

from models.ms_graphrag.official_indexer import build_config, input_dir_for, output_dir_for


class MSGraphRAGAdapter:
    def __init__(self, model_id: str = "local", corpus_tag: str = "default"):
        _ = model_id
        self.corpus_tag = corpus_tag
        self.output_dir = output_dir_for(corpus_tag)
        self._config = build_config(corpus_tag, input_dir_for(corpus_tag))

        self._entities: Optional[pd.DataFrame] = None
        self._communities: Optional[pd.DataFrame] = None
        self._community_reports: Optional[pd.DataFrame] = None
        self._text_units: Optional[pd.DataFrame] = None
        self._relationships: Optional[pd.DataFrame] = None
        self._documents: Optional[pd.DataFrame] = None
        self._doc_id_to_title: Optional[dict[str, str]] = None
        self._short_id_to_doc_id: Optional[dict[str, str]] = None
        self._search_engine: Optional[Any] = None

    def _read_parquet(self, name: str) -> pd.DataFrame:
        path = self.output_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"MS GraphRAG parquet missing: {path}")
        return pd.read_parquet(path)

    def _ensure_loaded(self) -> None:
        if self._entities is None:
            self._entities = self._read_parquet("entities")
        if self._communities is None:
            self._communities = self._read_parquet("communities")
        if self._community_reports is None:
            self._community_reports = self._read_parquet("community_reports")
        if self._text_units is None:
            self._text_units = self._read_parquet("text_units")
            if not self._text_units.empty and "human_readable_id" in self._text_units.columns:
                self._short_id_to_doc_id = {
                    str(row["human_readable_id"]): str(row.get("document_id", "") or "")
                    for _, row in self._text_units.iterrows()
                }
            else:
                self._short_id_to_doc_id = {}
        if self._relationships is None:
            self._relationships = self._read_parquet("relationships")
        if self._documents is None:
            self._documents = self._read_parquet("documents")
            if not self._documents.empty and "id" in self._documents.columns:
                doc_titles: dict[str, str] = {}
                for _, row in self._documents.iterrows():
                    raw_text = str(row.get("text", "") or "")
                    first_line = raw_text.splitlines()[0].strip() if raw_text else ""
                    if first_line.startswith(("Title: ", "Document: ")):
                        title = first_line.split(": ", 1)[1].strip()
                    else:
                        title = re.sub(r"(__[0-9a-f]{8})?\.(pdf|txt|md|json)$", "", str(row.get("title", "") or ""), flags=re.IGNORECASE)
                    doc_titles[str(row["id"])] = title
                self._doc_id_to_title = doc_titles
            else:
                self._doc_id_to_title = {}

    def _extract_sources(self, context_data: Any) -> list[dict[str, Any]]:
        if not isinstance(context_data, dict):
            return []
        src_df = context_data.get("sources")
        if src_df is None or not hasattr(src_df, "iterrows") or src_df.empty:
            return []
        short_id_map = self._short_id_to_doc_id or {}
        doc_map = self._doc_id_to_title or {}
        sources: list[dict[str, Any]] = []
        for _, row in src_df.iterrows():
            unit_id = str(row.get("id", "") or "")
            doc_id = short_id_map.get(unit_id, "")
            title = doc_map.get(doc_id, doc_id)
            title = re.sub(r"\.(pdf|txt|md|json)$", "", title, flags=re.IGNORECASE)
            sources.append({
                "doc": title,
                "text": str(row.get("text", "") or ""),
                "sent_id": 0,
            })
        return sources

    def _ensure_search_engine(self) -> Any:
        if self._search_engine is not None:
            return self._search_engine

        from graphrag.config.embeddings import entity_description_embedding
        from graphrag.logger.standard_logging import init_loggers
        from graphrag.query.factory import get_local_search_engine
        from graphrag.query.indexer_adapters import (
            read_indexer_entities,
            read_indexer_relationships,
            read_indexer_reports,
            read_indexer_text_units,
        )
        from graphrag.utils.api import get_embedding_store, load_search_prompt

        self._ensure_loaded()
        init_loggers(config=self._config, verbose=False, filename="query.log")
        description_embedding_store = get_embedding_store(
            config=self._config.vector_store,
            embedding_name=entity_description_embedding,
        )
        community_level = 2
        prompt = load_search_prompt(self._config.local_search.prompt)
        self._search_engine = get_local_search_engine(
            config=self._config,
            reports=read_indexer_reports(self._community_reports, self._communities, community_level),
            text_units=read_indexer_text_units(self._text_units),
            entities=read_indexer_entities(self._entities, self._communities, community_level),
            relationships=read_indexer_relationships(self._relationships),
            covariates={"claims": []},
            description_embedding_store=description_embedding_store,
            response_type="single concise answer",
            system_prompt=prompt,
            callbacks=[],
        )
        return self._search_engine

    async def local_search(self, query: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        engine = self._ensure_search_engine()
        result = await engine.search(query=query)
        answer = str(result.response or "").strip()
        sources = self._extract_sources(result.context_data)
        trace = [{"step": "ms_local_search_api"}]
        return answer, sources, trace

    async def run_workflow(self, query: str, history: Optional[list[dict[str, Any]]] = None) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        _ = history
        return await self.local_search(query)
