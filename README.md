# W-9 Vendor Attachment Pipeline (NetSuite)

This project automates a backfill workflow for attaching W-9 PDFs to the correct NetSuite vendor records. It runs in three stages: `extract_w9.py` reads each W-9 PDF and extracts vendor fields (name, address, TIN, confidence, source), `merge_csv.py` matches extracted rows to a vendor master file and splits results into `auto_attach.csv` (safe auto matches) and `review_queue.csv` (manual decisions), and `attach_w9.js` is a NetSuite Map/Reduce script that reads `auto_attach.csv` and attaches the file to the matched vendor.

This repository is intended to hold the code and documentation only. Live W-9 PDFs, vendor master files, and generated CSV outputs should remain in a secure local workspace and are excluded from version control.

## What You Need

- Python 3.12+ (or a compatible 3.x runtime).
- Python packages: `pandas`, `pytesseract`, `pdf2image`, `Pillow`, `rapidfuzz` (optional but recommended).
- System packages:
  - `tesseract` executable in `PATH`.
  - `pdftotext` executable in `PATH` (typically from Poppler).
- NetSuite administrator access to deploy and run a Map/Reduce script.
- A controlled workspace containing:
  - Source W-9 files in `w9/`.
  - Vendor master CSV (`w9_master_truth_200.csv` by default).

## End-to-End Process

1. Place W-9 PDFs in `w9/`.
2. Run extraction:

```bash
python3 extract_w9.py
```

3. Run matching/decisioning:

```bash
python3 merge_csv.py
```

4. Validate outputs:
- `auto_attach.csv` for rows eligible for automated attachment.
- `review_queue.csv` for manual review and approval.

5. Upload `auto_attach.csv` to NetSuite File Cabinet.
6. Deploy and run `attach_w9.js` Map/Reduce in NetSuite.
7. Run a spot audit to confirm file-to-vendor attachments were created correctly.

## Key Files and Outputs

- `extract_w9.py`: OCR/text extraction pipeline for W-9 PDFs.
- `merge_csv.py`: Matching and decision policy engine.
- `attach_w9.js`: NetSuite Map/Reduce attachment script.
- `extracted_w9_data.csv`: Raw extraction result set.
- `auto_attach.csv`: Approved rows for automated attach.
- `review_queue.csv`: Manual review queue with top candidate matches.

## NetSuite Script Parameters (`attach_w9.js`)

- `custscript_w9_csv_file_id` (required): File Cabinet internal ID of `auto_attach.csv`.
- `custscript_w9_folder_id` (optional): Comma-separated File Cabinet folder IDs to limit file lookup.
- `custscript_w9_case_insensitive` (optional): `true/false` fallback filename matching.
- `custscript_w9_allow_partial` (optional): `true/false` partial filename fallback.
- `custscript_w9_min_confidence` (optional): Minimum `match_confidence` from CSV.
- `custscript_w9_dry_run` (optional): `true/false`; when true, logs only and does not attach.

## Data Governance Guidance

- Treat W-9 data as highly sensitive (contains tax identifiers and addresses).
- Restrict access by role to source PDFs, extracted CSVs, and generated outputs.
- Encrypt data at rest and in transit using your enterprise controls.
- Do not email raw CSV outputs or place them in shared public folders.
- Define retention windows for intermediate artifacts (`extracted_w9_data.csv`, `review_queue.csv`, local copies of `auto_attach.csv`).
- Track lineage from source PDF to output row (filename, extraction source, confidence, decision reason).
- Maintain approval evidence for manual review decisions before auto-attach execution.
- Log and preserve all Map/Reduce execution records for audit.
- Apply least-privilege access in NetSuite for script deployment, execution, and File Cabinet locations.

## IT Admin Implementation Checklist

- Verify Tesseract and Poppler (`pdftotext`) are installed on the runtime host.
- Create a dedicated service account/workstation for batch processing.
- Configure protected directories for `w9/` and output CSV files.
- Set script deployment to `dry_run=true` for first production validation.
- Validate folder restrictions (`custscript_w9_folder_id`) to prevent cross-folder attachment errors.
- Schedule the job in a maintenance window for initial production rollout.
- Enable monitoring/alerts for failed extraction rows and Map/Reduce errors.
- Define rollback procedure:
  - Stop script deployment.
  - Use execution logs to identify affected vendors/files.
  - Manually detach incorrect files if needed.

## Matching Policy Summary

- Matching uses weighted name/DBA/address similarity.
- EIN matches can receive a bonus only when TIN confidence is above threshold.
- If one EIN maps to multiple vendors (collision), the row is forced to manual review.
- Auto-attach requires both a high best score and a strong margin versus the second-best candidate.

## Operational Validation

- Before production:
  - Run extraction/matching on a representative sample.
  - Measure precision of `auto_attach.csv` with manual QA.
  - Tune thresholds in `merge_csv.py` CLI args if needed.
- During production:
  - Start in dry run mode in NetSuite.
  - Review logs for skipped rows, ambiguous filenames, and file-not-found errors.
- After production:
  - Reconcile expected vs attached file counts.
  - Archive final approved artifacts in your governed repository.

## Example Matching Command With Explicit Thresholds

```bash
python3 merge_csv.py \
  --extracted extracted_w9_data.csv \
  --master w9_master_truth_200.csv \
  --auto-output auto_attach.csv \
  --review-output review_queue.csv \
  --tin-conf-threshold 80 \
  --auto-score-threshold 90 \
  --margin-threshold 8 \
  --review-min-score 45
```

## Troubleshooting

- `tesseract` not found: install Tesseract and ensure it is in `PATH`.
- `pdftotext` not found: install Poppler utilities and ensure `pdftotext` is in `PATH`.
- Many rows in review queue: tune thresholds or improve source PDF quality.
- NetSuite file not found errors: confirm filename consistency and folder parameter scope.
- Ambiguous filename matches: tighten naming standards or disable partial/case-insensitive fallback.
