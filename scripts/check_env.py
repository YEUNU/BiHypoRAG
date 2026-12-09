"""Environment connectivity check using RAGConfig only."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
from neo4j import AsyncGraphDatabase

from core.config import RAGConfig


async def check_endpoint(name: str, url: str, api_key: str) -> bool:
    check_url = f"{url.rstrip('/')}/models"
    print(f"Checking {name} at {check_url}...", end=" ", flush=True)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key and api_key != "EMPTY" else {}
    async with httpx.AsyncClient(timeout=10.0, headers=headers) as client:
        resp = await client.get(check_url)
    if resp.status_code != 200:
        print(f"FAILED (HTTP {resp.status_code})")
        return False
    print("OK")
    return True


async def check_neo4j() -> bool:
    print(f"Checking Neo4j at {RAGConfig.NEO4J_URI}...", end=" ", flush=True)
    driver = AsyncGraphDatabase.driver(
        RAGConfig.NEO4J_URI,
        auth=(RAGConfig.NEO4J_USER, RAGConfig.NEO4J_PASSWORD),
    )
    async with driver.session() as session:
        await session.run("RETURN 1")
    await driver.close()
    print("OK")
    return True


async def main() -> None:
    print("=== BiHypoRAG Environment Connectivity Check ===\n")
    ok = await asyncio.gather(
        check_endpoint("Generation Service", RAGConfig.VLLM_URL, RAGConfig.VLLM_API_KEY),
        check_endpoint("Embedding Service", RAGConfig.VLLM_EMBED_URL, RAGConfig.VLLM_EMBED_API_KEY),
        check_neo4j(),
    )
    if not all(ok):
        raise SystemExit(1)
    print("\nAll endpoints ready.")


if __name__ == "__main__":
    asyncio.run(main())
