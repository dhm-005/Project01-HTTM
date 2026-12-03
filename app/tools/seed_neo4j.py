from neo4j import GraphDatabase
from app.config import settings

from app.tools.ingest_source import extract_info


NEO4J_URI = settings.NEO4J_URI
NEO4J_USER = settings.NEO4J_USER
NEO4J_PASSWORD = settings.NEO4J_PASSWORD
NEO4J_KNOWLEDGE_DATABASE = settings.NEO4J_KNOWLEDGE_DATABASE

KB_URL = settings.KB_URL


#   "type":"web",
#   "src_id": "VINMEC_01",
#   "chunk_id": "01",
#   "title": "Tiêu chuẩn chẩn đoán tiểu đường type 1",
#   "publisher": "Bệnh viện Đa khoa Quốc tế Vinmec",
#   "url": "https://www.vinmec.com/vie/bai-viet/tieu-chuan-chan-doan-tieu-duong-type-1-vi"

def clear_database(session):
    """Xóa dữ liệu knowledge graph, giữ nguyên các loại node khác trong database."""
    session.run(
        """
        MATCH (n)
        WHERE n:Disease OR n:GuidelineChunk OR n:SourceArticle
        DETACH DELETE n
        """
    ).consume()
    print(f"Đã xóa dữ liệu knowledge graph cũ trong database {NEO4J_KNOWLEDGE_DATABASE}.")

def seed(reset: bool = False):
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    relation_map = {
        "chẩn đoán chỉ số": "CHUAN_DOAN_CHI_SO",
        "lời khuyên": "LOI_KHUYEN",
    }

    try:
        with driver.session(database=NEO4J_KNOWLEDGE_DATABASE) as session:
            # 1. Xóa sạch DB cũ nếu reset=True
            if reset:
                clear_database(session)

            # 2. Tạo ràng buộc duy nhất (Unique Constraints)
            session.run(
                "CREATE CONSTRAINT disease_id " \
                "IF NOT EXISTS " \
                "FOR (d:Disease) REQUIRE d.id IS UNIQUE"
            ).consume()
            session.run(
                "CREATE CONSTRAINT chunk_id " \
                "IF NOT EXISTS " \
                "FOR (c:GuidelineChunk) REQUIRE c.id IS UNIQUE"
            ).consume()
            session.run(
                "CREATE CONSTRAINT source_id " \
                "IF NOT EXISTS " \
                "FOR (s:SourceArticle) REQUIRE s.id IS UNIQUE"
            ).consume()

            # 3. Duyệt từng nguồn và nạp dữ liệu
            for idx, url in enumerate(KB_URL):
                chunks = extract_info(f"src_{idx}", url)
                for item in chunks:
                    rel_type = relation_map.get(item["tag"], "LOI_KHUYEN")
                    cypher = f"""
                    MERGE (d:Disease {{id: 'TD'}})
                    ON CREATE SET d.name = 'Tiểu đường'
                    MERGE (s:SourceArticle {{id: $src_id}})
                    SET s.publisher = $publisher, s.url = $url
                    MERGE (c:GuidelineChunk {{id: $chunk_id}})
                    SET c.title = $title, c.text = $text, c.category = $tag
                    MERGE (d)-[:{rel_type}]->(c)
                    MERGE (c)-[:TRICH_TU]->(s)
                    """
                    session.run(
                        cypher,
                        src_id=item["src_id"],
                        publisher=item["publisher"],
                        url=item["url"],
                        chunk_id=item["chunk_id"],
                        title=item["title"],
                        text=item["content"],
                        tag=item["tag"],
                    ).consume()
                    print(f"Đã nạp [{item['tag']}] {item['chunk_id']} ({item['publisher']}).")
    finally:
        driver.close()

    print(f"Hoàn tất nạp Knowledge Graph vào database {NEO4J_KNOWLEDGE_DATABASE}.")


if __name__ == "__main__":
    seed()