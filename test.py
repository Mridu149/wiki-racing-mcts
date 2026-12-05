import requests

session = requests.Session()
session.headers.update({
    "User-Agent": "WikiRacer/1.0"
})

URL = "https://en.wikipedia.org/w/api.php"


def get_links(page_title):
    params = {
        "action": "query",
        "format": "json",
        "titles": page_title,
        "prop": "links",
        "pllimit": "max"
    }

    page_titles = []

    while True:
        response = session.get(URL, params=params)
        response.raise_for_status()

        data = response.json()

        pages = data["query"]["pages"]

        for page in pages.values():
            for link in page.get("links", []):
                page_titles.append(link["title"])

        if "continue" not in data:
            break

        params["plcontinue"] = data["continue"]["plcontinue"]

    return page_titles


links = get_links("Assam")

print("Number of direct links:", len(links))

for link in links:
    print(link)
