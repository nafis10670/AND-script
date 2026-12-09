# WhoIsWho na-v3 (train)

Official **na-v3 train** split from AMiner CDN:

- **160** atomic names  
- **73,835** papers  

## Download

If `train_author.json` / `train_pub.json` are missing:

```bash
python download_whoiswho_data.py --out-dir v3
```

Direct URLs:

- https://lfs.aminer.cn/misc/ND-data/na-v3/train_author.json  
- https://lfs.aminer.cn/misc/ND-data/na-v3/train_pub.json  

Validate:

```bash
python run_benchmark.py --data-dir v3 --validate-only
```

## Citation index (optional, for Wu + citations)

```bash
python whoiswho_fetch_citations.py --train-author v3/train_author.json --train-pub v3/train_pub.json --out v3/whoiswho_citations.pkl
```

Set `OPENALEX_MAILTO` (required for polite-pool rate limits) and optionally `OPENALEX_API_KEY`.

See **PROFESSOR_README.md** for the full benchmark workflow.
