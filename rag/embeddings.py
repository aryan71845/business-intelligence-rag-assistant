from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

files = [
    "documents/kpi_definitions.txt",
    "documents/business_concepts.txt"
]

text = ""

for file_path in files:
    with open(file_path, "r", encoding="utf-8") as file:
        text += file.read() + "\n\n"

chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
embeddings = model.encode(chunks)

print("Number of chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)