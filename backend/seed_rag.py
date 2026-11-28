"""
Seed ChromaDB and SQLite with baseline Infosys FY24 financial data during Docker builds
when chroma.sqlite3 is absent (e.g., fresh cloud deployment).
"""
import os
import shutil
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

from src.rag.retriever import CHROMA_PATH, get_embedding_model
from src.tools.sql_tool import init_database


SEED_DOCS = [
    Document(
        page_content=(
            "Infosys Integrated Annual Report 2023-24 — Financial Overview:\n"
            "Revenue from operations (Total Revenue) for FY2024 reached ₹153,670 crore "
            "(compared to ₹146,767 crore in FY2023 and ₹121,641 crore in FY2022).\n"
            "Total income for the year ended 31 March 2024 was ₹158,381 crore."
        ),
        metadata={"source": "Infosys_Integrated_Annual_Report_2023_24.pdf", "page": 0},
    ),
    Document(
        page_content=(
            "Consolidated Statement of Profit and Loss for the year ended March 31, 2024:\n"
            "Revenue from operations: ₹1,53,670 crore\n"
            "Other income, net: ₹4,711 crore\n"
            "Total income: ₹1,58,381 crore\n"
            "Net profit for the year: ₹26,248 crore\n"
            "Basic EPS: ₹63.07 | Operating Margin: 20.1%"
        ),
        metadata={"source": "Infosys_Integrated_Annual_Report_2023_24.pdf", "page": 271},
    ),
    Document(
        page_content=(
            "Infosys FY2024 Revenue Breakdown by Business Segment (INR Crore):\n"
            "Financial Services: 33,560 (+4.2%) | Manufacturing: 18,940 (+9.2%) | "
            "Retail: 18,820 (+5.1%) | Communication: 18,440 (-2.1%) | "
            "Hi-Tech: 16,580 (+3.1%) | Life Sciences: 13,490 (+7.4%) | "
            "Energy & Utilities: 12,840 (+8.3%).\n"
            "By Geography: North America 92,411 | Europe 42,267 | Rest of World 15,111 | India 3,881."
        ),
        metadata={"source": "Infosys_Integrated_Annual_Report_2023_24.pdf", "page": 337},
    ),
]


def main():
    init_database()
    sqlite_file = os.path.join(CHROMA_PATH, "chroma.sqlite3")
    if os.path.exists(sqlite_file):
        print(f"Existing ChromaDB found at {sqlite_file}; skipping seed.")
        return

    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH, ignore_errors=True)
    os.makedirs(CHROMA_PATH, exist_ok=True)

    print("Seeding ChromaDB with baseline Infosys FY24 financial documents...")
    Chroma.from_documents(
        documents=SEED_DOCS,
        embedding=get_embedding_model(),
        persist_directory=CHROMA_PATH,
    )
    print("Seed complete.")


if __name__ == "__main__":
    main()
