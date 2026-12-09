"""Reset the configured Neo4j database by deleting all nodes, relationships, constraints, and indexes."""
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.neo4j_service import Neo4jService


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("reset-neo4j")


async def reset() -> None:
    neo4j = Neo4jService()
    logger.info("Resetting Neo4j database...")
    try:
        constraints = await neo4j.execute_query("SHOW CONSTRAINTS")
        for c in constraints:
            name = c["name"]
            logger.info("Dropping constraint: %s", name)
            await neo4j.execute_query(f"DROP CONSTRAINT {name}")

        total_rels = 0
        while True:
            res = await neo4j.execute_query("MATCH ()-[r]->() WITH r LIMIT 10000 DELETE r RETURN count(*) AS count")
            count = res[0]["count"]
            total_rels += count
            if count == 0:
                break
            logger.info("Deleted %d relationships (Total: %d)", count, total_rels)

        total_nodes = 0
        while True:
            res = await neo4j.execute_query("MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS count")
            count = res[0]["count"]
            total_nodes += count
            if count == 0:
                break
            logger.info("Deleted %d nodes (Total: %d)", count, total_nodes)

        indexes = await neo4j.execute_query("SHOW INDEXES")
        for idx in indexes:
            if idx["type"] in ("LOOKUP", "FULLTEXT", "VECTOR", "RANGE"):
                await neo4j.execute_query(f"DROP INDEX {idx['name']}")
                logger.info("Dropped index: %s", idx["name"])

        logger.info("Database reset complete.")
    finally:
        await neo4j.global_close()


if __name__ == "__main__":
    asyncio.run(reset())
