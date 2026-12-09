try:
	from lxml import etree as ET
	print("Running with lxml.etree")
except ImportError:
	print("lxml is required. Install with: pip install lxml")
	raise

import csv
import os
from collections import Counter
from tqdm import tqdm

DBLP_XML_PATH = "dblp_data/dblp.xml/dblp.xml"
DBLP_SUBSET_CSV_PATH = "dblp_data/dblp_subset.csv"

# Publication-level tags that may contain <author> children
TAGS_TO_PARSE = (
	"article",
	"inproceedings",
	"proceedings",
	"book",
	"incollection",
	"phdthesis",
	"mastersthesis",
	"www",
)

# Default threshold for ambiguity; can be overridden via CLI
DEFAULT_THRESHOLD = 500


def compute_atomic_name(full_name: str) -> str | None:
	if not full_name:
		return None
	parts = full_name.strip().split()
	if not parts:
		return None
	first = parts[0]
	last = parts[-1]
	if not first or not last:
		return None
	return f"{first[0]} {last}"


def extract_publication_fields(elem) -> tuple[list[str], dict]:
	authors = [a.text for a in elem.findall("author") if a.text]

	# Common fields
	title = elem.findtext("title")
	year = elem.findtext("year")
	ee = elem.findtext("ee")
	url = elem.findtext("url")
	key = elem.get("key")
	pubtype = elem.tag

	# Heuristic venue extraction
	journal = elem.findtext("journal")
	booktitle = elem.findtext("booktitle")
	publisher = elem.findtext("publisher")
	venue = journal or booktitle or publisher

	meta = {
		"title": title,
		"year": year,
		"venue": venue,
		"ee": ee,
		"url": url,
		"key": key,
		"pubtype": pubtype,
	}
	return authors, meta


def iter_elements(xml_path: str, target_tags: tuple[str, ...]):
	# Disable external entity resolution to avoid DTD/network issues
	context = ET.iterparse(xml_path, events=("end",), resolve_entities=False)
	for _, elem in context:
		yield elem
		# IMPORTANT: only clear at publication-level boundaries to preserve children
		if elem.tag in target_tags:
			elem.clear()
			while elem.getprevious() is not None:
				del elem.getparent()[0]


def count_atomic_names(xml_path: str, tags: tuple[str, ...]) -> Counter:
	name_counts: Counter = Counter()
	for elem in tqdm(iter_elements(xml_path, tags), desc="Pass 1: Counting atomic names"):
		if elem.tag not in tags:
			continue
		authors, _ = extract_publication_fields(elem)
		for author in authors:
			atomic = compute_atomic_name(author)
			if atomic:
				name_counts[atomic] += 1
	return name_counts


def write_subset(xml_path: str, ambiguous_names: set[str], out_csv_path: str) -> int:
	written = 0
	with open(out_csv_path, "w", newline="", encoding="utf-8") as f_out:
		writer = csv.writer(f_out)
		writer.writerow(["atomic_name", "author", "pubtype", "year", "title", "venue", "key", "ee", "url"])

		for elem in tqdm(iter_elements(xml_path, TAGS_TO_PARSE), desc="Pass 2: Writing subset"):
			if elem.tag not in TAGS_TO_PARSE:
				continue
			authors, meta = extract_publication_fields(elem)
			if not authors:
				continue
			for author in authors:
				atomic = compute_atomic_name(author)
				if not atomic or atomic not in ambiguous_names:
					continue
				writer.writerow([
					atomic,
					author,
					meta["pubtype"] or "",
					meta["year"] or "",
					(meta["title"] or "").replace("\n", " ").strip(),
					(meta["venue"] or "").replace("\n", " ").strip(),
					meta["key"] or "",
					meta["ee"] or "",
					meta["url"] or "",
				])
				written += 1
	return written


def create_subset_csv(threshold: int) -> None:
	if not os.path.exists(DBLP_XML_PATH):
		print(f"Error: {DBLP_XML_PATH} not found.")
		print("Ensure the unzipped DBLP XML exists under 'dblp_data/dblp.xml/dblp.xml'.")
		return

	# Pass 1: Count atomic names
	name_counts = count_atomic_names(DBLP_XML_PATH, TAGS_TO_PARSE)
	try:
		top_samples = name_counts.most_common(20)
		if top_samples:
			print("Top atomic names by count (sample):")
			for name, cnt in top_samples:
				print(f"  {name}: {cnt}")
	except Exception:
		pass
	ambiguous = {name for name, count in name_counts.items() if count >= threshold}
	print(f"Ambiguous atomic names (>= {threshold}): {len(ambiguous)}")
	if not ambiguous:
		print("No ambiguous names found with current threshold; nothing to write.")
		return

	# Pass 2: Write subset rows for ambiguous names only
	total_written = write_subset(DBLP_XML_PATH, ambiguous, DBLP_SUBSET_CSV_PATH)
	print(f"Wrote {total_written} rows to {DBLP_SUBSET_CSV_PATH}")


if __name__ == "__main__":
	if not os.path.exists("dblp_data"):
		os.makedirs("dblp_data", exist_ok=True)

	# CLI: allow overriding threshold
	try:
		import argparse
		parser = argparse.ArgumentParser(description="Create ambiguous-name subset from DBLP XML")
		parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD, help="Minimum count for atomic name to be considered ambiguous")
		args = parser.parse_args()
		threshold = max(1, args.threshold)
	except Exception:
		threshold = DEFAULT_THRESHOLD

	create_subset_csv(threshold)
