import re
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase

from app.config import settings


class Neo4jKnowledgeRetriever:
    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        database: str = "ykhoa",
    ):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = settings.NEO4J_KNOWLEDGE_DATABASE or database

    def close(self):
        self.driver.close()

    def search_with_relation_filter(
        self, query: str, allowed_relations: Optional[List[str]] = None, top_k: int = 3
    ) -> Dict[str, Any]:
        normalized_relations = None
        if allowed_relations:
            mapped = set()
            for r in allowed_relations:
                if r in ("CHUAN_DOAN_CHI_SO", "CANH_BAO_CAP_CUU"):
                    mapped.add("CHUAN_DOAN_CHI_SO")
                else:
                    mapped.add("LOI_KHUYEN")
            normalized_relations = list(mapped)

        stop_words = {
            "của", "cho", "có", "gì", "là", "mình", "như", "nào", "theo",
            "thì", "tôi", "và", "về", "với", "bị", "không", "vậy", "tuổi",
            "how", "what", "the", "and",
        }
        terms = list(dict.fromkeys(
            word for word in re.findall(r"[\w]+", query.casefold())
            if len(word) > 1 and not word.isdigit() and word not in stop_words
        ))

        cypher = """
        MATCH (d:Disease)-[rel]->(chunk:GuidelineChunk)
        WHERE $relations IS NULL OR type(rel) IN $relations
        OPTIONAL MATCH (chunk)-[]->(src)
        WITH d, rel, chunk, src,
             [term IN $terms
              WHERE toLower(coalesce(chunk.text, chunk.content, '')) CONTAINS term
                 OR toLower(coalesce(chunk.title, '')) CONTAINS term] AS matched_terms
        WHERE size($terms) = 0 OR size(matched_terms) > 0
        RETURN coalesce(chunk.id, elementId(chunk)) AS chunk_id,
               coalesce(chunk.title, '') AS title,
               coalesce(chunk.text, chunk.content, '') AS content,
               type(rel) AS relation,
               coalesce(d.name, 'Đái tháo đường') AS disease,
               coalesce(src.publisher, src.source, 'Bộ Y tế / Vinmec') AS source,
               coalesce(src.url, '') AS url,
               CASE WHEN size($terms) = 0 THEN 0.5
                    ELSE toFloat(size(matched_terms)) / size($terms) END AS score
        ORDER BY size(matched_terms) DESC, score DESC
        LIMIT $top_k
        """
        with self.driver.session(database=self.database) as session:
            records = session.run(
                cypher,
                terms=terms,
                relations=normalized_relations,
                top_k=top_k,
            ).data()

            if not records:
                fallback_cypher = """
                MATCH (d:Disease)-[rel:LOI_KHUYEN]->(chunk:GuidelineChunk)
                OPTIONAL MATCH (chunk)-[]->(src)
                RETURN coalesce(chunk.id, elementId(chunk)) AS chunk_id,
                       coalesce(chunk.title, '') AS title,
                       coalesce(chunk.text, '') AS content,
                       type(rel) AS relation,
                       coalesce(d.name, 'Đái tháo đường') AS disease,
                       coalesce(src.publisher, 'Bộ Y tế / Vinmec') AS source,
                       coalesce(src.url, '') AS url,
                       0.3 AS score
                LIMIT $top_k
                """
                records = session.run(fallback_cypher, top_k=top_k).data()

        graph_edges = [
            {
                "from": r["disease"],
                "relation": r["relation"],
                "to": r["chunk_id"],
                "source_node": r["source"],
            }
            for r in records
        ]
        return {"evidence": records, "graph_edges": graph_edges}