import json
import feedparser
import requests
from newspaper import Article
from langchain_core.documents import Document

rss_url = "https://timesofindia.indiatimes.com/rssfeedstopstories.cms"

response = requests.get(rss_url)
response.encoding = 'utf-8'
feed = feedparser.parse(response.text)

docs = []
for entry in feed.entries:
    article_url = entry.link
    print(f"Scraping: {entry.get('title')}")
    
    try:
        # Download and parse full article text using newspaper
        article = Article(article_url)
        article.download()
        article.parse()
        
        # Build Document with full body content, title, and published date
        doc = Document(
            page_content=article.text,
            metadata={
                "source": article_url,
                "title": article.title or entry.get('title'),
                "published": str(article.publish_date) if article.publish_date else entry.get('published', '')
            }
        )
        docs.append(doc)
    except Exception as e:
        print(f"Failed to parse {article_url}: {e}")

docs_dict = [doc.to_json() for doc in docs]

with open('feed.txt', 'a', encoding='utf-8') as f:
    json.dump(docs_dict, f, ensure_ascii=False, indent=4)

print(f"Successfully saved {len(docs_dict)} full articles to data.json")