import json

# Load JSON data from file
with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Write to feed.txt in the requested format
with open("feed.txt", "w", encoding="utf-8") as f:
    for item in data:
        metadata = item["kwargs"]["metadata"]
        title = metadata.get("title", "")
        published = metadata.get("published", "")
        page_content = item["kwargs"].get("page_content", "")
        
        f.write(f"{title}\n")
        f.write(f"{published}\n")
        f.write(f"{page_content}\n\n")