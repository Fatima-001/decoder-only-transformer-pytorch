# Dataset notes

This repository uses external text corpora for language-modelling experiments. The corpus files and processed training tensors are intentionally not included in Git.

## Hamlet

The initial architecture-screening corpus was a Hamlet text file. The development notes identify the source as the Folger Shakespeare Library and record a non-commercial Creative Commons attribution license. Check the exact source file and its current terms, and retain the required attribution in any academic or public release.

## WikiText-2

The follow-up experiments used the raw WikiText-2 train, validation, and test splits from the `Salesforce/wikitext` dataset repository on Hugging Face. The project used a pinned repository revision and verified the downloaded Parquet files with SHA-256 checksums during data preparation. The exact revision and checksums are recorded in the generated preparation metadata; retain that metadata locally for reproducibility.

During development, the upstream repository's license metadata and README were found to differ. Do not copy a license label into this repository without checking the exact upstream version and applicable terms. Do not redistribute the raw or processed dataset files from this project.

## Local data layout

The WikiText-2 preparation script expects the downloaded Parquet splits under `data/wikitext2/downloads/` and writes processed text/tensor files under `data/wikitext2/processed/`. The BPE preparation/training workflow writes encoded artifacts under `data/wikitext2_bpe/processed/`. These local data folders are excluded from Git.

From the repository root, run preparation using:

```cmd
python -m data.prepare_wikitext_data
```

Check the script and its metadata for the exact expected inputs and pinned revision before re-downloading data.
