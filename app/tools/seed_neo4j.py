from neo4j import GraphDatabase
from app.config import settings

from app.tools.ingest_source import extract_info


NEO4J_URI = settings.NEO4J_URI
NEO4J_USER = settings.NEO4J_USER
NEO4J_PASSWORD = settings.NEO4J_PASSWORD
NEO4J_KNOWLEDGE_DATABASE = settings.NEO4J_KNOWLEDGE_DATABASE


#   "type":"web",
#   "src_id": "VINMEC_01",
#   "chunk_id": "01",
#   "title": "Tiêu chuẩn chẩn đoán tiểu đường type 1",
#   "publisher": "Bệnh viện Đa khoa Quốc tế Vinmec",
#   "url": "https://www.vinmec.com/vie/bai-viet/tieu-chuan-chan-doan-tieu-duong-type-1-vi"

KB_URL=[
    "https://www.vinmec.com/vie/bai-viet/tieu-chuan-chan-doan-tieu-duong-type-1-vi",
    "https://www.vinmec.com/vie/bai-viet/thuc-don-7-ngay-cho-nguoi-tieu-duong-vi",
    "https://www.vinmec.com/vie/bai-viet/thap-dinh-duong-cho-nguoi-tieu-duong-vi",
    "https://daithaoduong.kcb.vn/upload/files/Pathway-T-_-Ngoc_-2017_08_21_-Approved%20(1).pdf",
    "https://daithaoduong.kcb.vn/dinh-duong-hop-ly-de-phong-benh",
    "https://www.vinmec.com/vie/bai-viet/dau-hieu-som-bao-hieu-benh-tieu-duong-vi"
]

def clear_database(session):
    """Xóa sạch toàn bộ node và relationship cũ trong database trước khi seed lại."""
    session.run("MATCH (n) DETACH DELETE n").consume()
    print(f"Đã xóa sạch dữ liệu cũ trong database {NEO4J_KNOWLEDGE_DATABASE}.")

def seed(reset: bool = True):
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
    seed(reset=True)