import unittest
from unittest.mock import patch

from app.tools.neo4j_retriever import Neo4jKnowledgeRetriever


class FakeResult:
    def data(self):
        return [
            {
                "chunk_id": "CHK_VINMEC_01",
                "content": "Tiêu chuẩn đường huyết.",
                "relation": "CHUAN_DOAN_CHI_SO",
                "disease": "Đái tháo đường tuýp 2",
                "article_title": "Tiêu chuẩn chẩn đoán",
                "source": "Vinmec",
                "url": "https://example.test/source",
                "score": 1.0,
            }
        ]


class FakeSession:
    def __init__(self):
        self.query = None
        self.parameters = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def run(self, query, **parameters):
        self.query = query
        self.parameters = parameters
        return FakeResult()


class FakeDriver:
    def __init__(self):
        self.database = None
        self.session_instance = FakeSession()

    def session(self, database):
        self.database = database
        return self.session_instance

    def close(self):
        pass


class KnowledgeRetrieverTests(unittest.TestCase):
    def test_search_uses_vimec_and_returns_evidence_edges(self):
        driver = FakeDriver()
        with patch(
            "app.tools.neo4j_retriever.GraphDatabase.driver",
            return_value=driver,
        ):
            retriever = Neo4jKnowledgeRetriever("bolt://test", "neo4j", "pw")
            result = retriever.search_with_relation_filter(
                "Đường huyết glucose",
                allowed_relations=["CHUAN_DOAN_CHI_SO"],
            )

        self.assertEqual(driver.database, "vimec")
        self.assertIn("đường", driver.session_instance.parameters["terms"])
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["graph_edges"][0]["relation"], "CHUAN_DOAN_CHI_SO")

    def test_query_without_search_terms_returns_empty(self):
        driver = FakeDriver()
        with patch(
            "app.tools.neo4j_retriever.GraphDatabase.driver",
            return_value=driver,
        ):
            retriever = Neo4jKnowledgeRetriever("bolt://test", "neo4j", "pw")
            result = retriever.search_with_relation_filter("tôi và là gì")

        self.assertEqual(result, {"evidence": [], "graph_edges": []})
        self.assertIsNone(driver.database)
