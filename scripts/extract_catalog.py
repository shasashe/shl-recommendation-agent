import json
import re
import requests

from bs4 import BeautifulSoup

BASE_URL = "https://www.shl.com/solutions/products/product-catalog/"


def clean_text(text):

    if not text:
        return ""

    return re.sub(r"\s+", " ", text).strip()


def get_product_links():

    response = requests.get(BASE_URL)

    soup = BeautifulSoup(response.text, "lxml")

    links = []

    for a in soup.find_all("a", href=True):

        href = a["href"]

        if "/products/product-catalog/view/" in href:

            if href.startswith("/"):
                href = f"https://www.shl.com{href}"

            links.append(href)

    return list(set(links))


def scrape_product(url):

    try:

        response = requests.get(url, timeout=20)

        soup = BeautifulSoup(response.text, "lxml")

        title = soup.find("h1")

        title = clean_text(title.text) if title else "Unknown"

        page_text = clean_text(soup.get_text(" "))

        assessment = {
            "name": title,
            "url": url,
            "description": page_text[:5000]
        }

        return assessment

    except Exception as e:

        print(f"ERROR scraping {url}: {e}")

        return None


def main():

    product_links = get_product_links()

    print(f"Found {len(product_links)} products")

    assessments = []

    for url in product_links:

        print(f"Scraping: {url}")

        assessment = scrape_product(url)

        if assessment:
            assessments.append(assessment)

    with open("app/data/assessments.json", "w") as f:

        json.dump(assessments, f, indent=2)

    print(f"Saved {len(assessments)} assessments")


if __name__ == "__main__":
    main()