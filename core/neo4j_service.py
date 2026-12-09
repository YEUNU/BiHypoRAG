"""Shared async Neo4j driver wrapper configured via RAGConfig."""
import logging
from typing import Any, Optional

from neo4j import AsyncGraphDatabase

from .config import RAGConfig


class Neo4jService:
    _driver = None

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.uri = RAGConfig.NEO4J_URI
        self.user = RAGConfig.NEO4J_USER
        self.password = RAGConfig.NEO4J_PASSWORD

        if Neo4jService._driver is None:
            Neo4jService._driver = AsyncGraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                keep_alive=True,
                max_connection_pool_size=RAGConfig.NEO4J_POOL_SIZE,
                connection_acquisition_timeout=RAGConfig.NEO4J_POOL_ACQ_TIMEOUT,
            )
        self.driver = Neo4jService._driver

    async def execute_query(
        self,
        query: str,
        parameters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        async with self.driver.session() as session:
            result = await session.run(query, parameters or {})  # type: ignore
            return [dict(record) async for record in result]

    async def close(self):
        await Neo4jService.global_close()

    @classmethod
    async def global_close(cls):
        if cls._driver:
            await cls._driver.close()
            cls._driver = None
