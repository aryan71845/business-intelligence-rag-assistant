files = [
    "documents/kpi_definitions.txt",
    "documents/business_concepts.txt"
]

text = ""

for file_path in files:
    with open(file_path, "r", encoding="utf-8") as file:
        text += file.read() + "\n\n"

chunks = text.split("\n\n")

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(chunk)