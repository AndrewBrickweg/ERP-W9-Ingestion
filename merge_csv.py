from __future__ import annotations

"""
W9 matching pipeline for one-time/backfill vendor attachment workflows.

High-level flow:
1. Load extracted W9 rows and master vendor rows.
2. Normalize fields for comparison (name, DBA, address, TIN).
3. Compute similarity scores (RapidFuzz when available).
4. Apply decision policy:
   - Auto attach only when score and margin are strong.
   - Route uncertain matches to review.
   - Force review on EIN collisions (multiple vendors share same EIN).
5. Write two artifacts:
   - auto_attach.csv (safe-to-attach rows for NetSuite script ingestion)
   - review_queue.csv (manual review queue with top 3 candidates)
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

try:
    from rapidfuzz import fuzz

    HAS_RAPIDFUZZ = True
except ImportError:
    from difflib import SequenceMatcher

    HAS_RAPIDFUZZ = False


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EXTRACTED = BASE_DIR / "extracted_w9_data.csv"
DEFAULT_MASTER = BASE_DIR / "w9_master_truth_200.csv"
DEFAULT_AUTO_OUTPUT = BASE_DIR / "auto_attach.csv"
DEFAULT_REVIEW_OUTPUT = BASE_DIR / "review_queue.csv"

DEFAULT_TIN_CONF_THRESHOLD = 80.0
DEFAULT_AUTO_SCORE_THRESHOLD = 90.0
DEFAULT_MARGIN_THRESHOLD = 8.0
DEFAULT_REVIEW_MIN_SCORE = 45.0
TIN_MATCH_BONUS = 25.0

FIELD_WEIGHTS = {
    "name": 0.5,
    "dba": 0.2,
    "address": 0.3,
}

AUTO_OUTPUT_COLUMNS = [
    "internalid",
    "filename",
    "match_status",
    "match_rule",
    "match_confidence",
    "best_score",
    "second_score",
    "margin",
    "decision_reason",
    "w9_name",
    "w9_dba",
    "w9_address",
    "w9_tin",
    "w9_tin_conf",
    "source_used",
]

REVIEW_OUTPUT_COLUMNS = [
    "filename",
    "decision",
    "decision_reason",
    "best_score",
    "second_score",
    "margin",
    "w9_name",
    "w9_dba",
    "w9_address",
    "w9_tin",
    "w9_tin_type",
    "w9_tin_conf",
    "w9_tin_eligible",
    "tin_collision_candidate_count",
    "source_used",
    "candidate1_internalid",
    "candidate1_name",
    "candidate1_score",
    "candidate1_name_score",
    "candidate1_dba_score",
    "candidate1_address_score",
    "candidate1_tin_match",
    "candidate2_internalid",
    "candidate2_name",
    "candidate2_score",
    "candidate2_name_score",
    "candidate2_dba_score",
    "candidate2_address_score",
    "candidate2_tin_match",
    "candidate3_internalid",
    "candidate3_name",
    "candidate3_score",
    "candidate3_name_score",
    "candidate3_dba_score",
    "candidate3_address_score",
    "candidate3_tin_match",
]

CANONICAL_COLUMNS = {
    "filename": ["filename", "file", "document", "pdf", "w9file", "w9_file"],
    "name": [
        "name",
        "legalname",
        "legal_name",
        "vendorname",
        "vendor_name",
        "companyname",
        "company_name",
        "entityname",
        "entity_name",
    ],
    "dba": ["dba", "doingbusinessas", "businessname", "business_name", "tradename", "aka"],
    "address_line1": ["address_line1", "address1", "addr1", "street", "street1"],
    "address_line2": ["address_line2", "address2", "addr2", "street2"],
    "city": ["city", "town"],
    "state": ["state", "province", "region"],
    "zip": ["zip", "zipcode", "postal", "postalcode", "zip_code"],
    "tin": [
        "tin",
        "taxpayeridentificationnumber",
        "tax_id",
        "taxid",
        "ein",
        "ssn",
        "federalid",
        "federal_id",
    ],
    "tin_type": ["tin_type", "tintype", "tax_type", "taxclassification"],
    "tin_conf": ["tin_conf", "tinconfidence", "tin_confidence"],
    "source_used": ["source_used", "extraction_source", "source"],
    "internalid": ["internalid", "internal_id", "nsinternalid", "netsuiteinternalid"],
}


def normalize_colname(value: str) -> str:
    """Normalize column labels so different naming styles can be matched reliably."""
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def resolve_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Resolve flexible incoming column names to canonical field names."""
    col_map = {normalize_colname(col): col for col in df.columns}
    resolved: dict[str, str | None] = {}
    for canonical, candidates in CANONICAL_COLUMNS.items():
        resolved_col = None
        for candidate in candidates:
            key = normalize_colname(candidate)
            if key in col_map:
                resolved_col = col_map[key]
                break
        resolved[canonical] = resolved_col
    return resolved


def normalize_text(value: str) -> str:
    """Normalize free-text fields for fuzzy comparison."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_tin(value: str) -> str:
    """Keep only valid 9-digit TIN values; return empty string when invalid."""
    digits = re.sub(r"\D", "", str(value or ""))
    if len(digits) == 9:
        return digits
    return ""


def parse_float(value: str, default: float = 0.0) -> float:
    """Parse floats defensively for mixed-quality CSV inputs."""
    try:
        return float(str(value or "").strip())
    except ValueError:
        return default


def format_score(value: float) -> str:
    """Format numeric scores consistently for CSV output."""
    text = f"{value:.2f}"
    return text.rstrip("0").rstrip(".")


def build_address_key(row: dict[str, str], cols: dict[str, str | None]) -> str:
    """Build one normalized address token stream from address components."""
    addr1_col = cols.get("address_line1")
    addr2_col = cols.get("address_line2")
    city_col = cols.get("city")
    state_col = cols.get("state")
    zip_col = cols.get("zip")

    address_parts = []
    if addr1_col:
        address_parts.append(normalize_text(row.get(addr1_col, "")))
    if addr2_col:
        address_parts.append(normalize_text(row.get(addr2_col, "")))
    if city_col:
        address_parts.append(normalize_text(row.get(city_col, "")))
    if state_col:
        address_parts.append(normalize_text(row.get(state_col, "")))
    if zip_col:
        address_parts.append(normalize_text(row.get(zip_col, "")))

    merged = " ".join(part for part in address_parts if part)
    return normalize_text(merged)


def similarity_score(left: str, right: str) -> float:
    """Compute fuzzy similarity (RapidFuzz preferred, difflib fallback)."""
    if not left or not right:
        return 0.0

    if HAS_RAPIDFUZZ:
        return float(fuzz.token_set_ratio(left, right))

    return SequenceMatcher(None, left, right).ratio() * 100.0


def compute_component_scores(w9_norm: dict[str, str], vendor_norm: dict[str, str]) -> dict[str, float | None]:
    """Score name/DBA/address components independently for explainable ranking."""
    scores: dict[str, float | None] = {}
    for field in ["name", "dba", "address"]:
        left = w9_norm.get(field, "")
        right = vendor_norm.get(field, "")
        if left and right:
            scores[field] = similarity_score(left, right)
        else:
            scores[field] = None
    return scores


def combine_weighted_score(component_scores: dict[str, float | None]) -> float:
    """Combine available component scores using configured weights."""
    weighted_sum = 0.0
    used_weight = 0.0
    for field, weight in FIELD_WEIGHTS.items():
        score = component_scores.get(field)
        if score is None:
            continue
        weighted_sum += score * weight
        used_weight += weight

    if used_weight == 0:
        return 0.0
    return weighted_sum / used_weight


def build_records(df: pd.DataFrame, cols: dict[str, str | None]) -> list[dict[str, object]]:
    """Normalize and cache raw + comparable field values for each row."""
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        raw = {col: ("" if pd.isna(val) else str(val)) for col, val in row.to_dict().items()}

        name_col = cols.get("name")
        dba_col = cols.get("dba")
        filename_col = cols.get("filename")
        tin_col = cols.get("tin")
        tin_type_col = cols.get("tin_type")
        tin_conf_col = cols.get("tin_conf")
        source_used_col = cols.get("source_used")
        internalid_col = cols.get("internalid")

        norm = {
            "filename": raw.get(filename_col, "") if filename_col else "",
            "name": normalize_text(raw.get(name_col, "")) if name_col else "",
            "dba": normalize_text(raw.get(dba_col, "")) if dba_col else "",
            "address": build_address_key(raw, cols),
            "tin": normalize_tin(raw.get(tin_col, "")) if tin_col else "",
            "tin_type": str(raw.get(tin_type_col, "") if tin_type_col else "").upper().strip(),
            "tin_conf": parse_float(raw.get(tin_conf_col, "")) if tin_conf_col else 0.0,
            "source_used": str(raw.get(source_used_col, "") if source_used_col else "").strip().lower(),
        }

        record = {
            "raw": raw,
            "norm": norm,
            "internalid": raw.get(internalid_col, "") if internalid_col else "",
            "display_name": raw.get(name_col, "") if name_col else "",
        }
        records.append(record)

    return records


def build_tin_index(master_records: list[dict[str, object]]) -> dict[str, list[int]]:
    """Build lookup from normalized TIN to matching master record indices."""
    tin_index: dict[str, list[int]] = defaultdict(list)
    for idx, record in enumerate(master_records):
        tin = str(record["norm"].get("tin", ""))
        if tin:
            tin_index[tin].append(idx)
    return tin_index


def is_tin_eligible(w9_norm: dict[str, str], tin_conf_threshold: float) -> bool:
    """Gate EIN-based matching bonus by confidence and normalized format."""
    tin = w9_norm.get("tin", "")
    tin_type = w9_norm.get("tin_type", "")
    tin_conf = float(w9_norm.get("tin_conf", 0.0) or 0.0)
    return tin_type == "EIN" and len(tin) == 9 and tin_conf >= tin_conf_threshold


def rank_candidates(
    w9_record: dict[str, object],
    master_records: list[dict[str, object]],
    candidate_indices: list[int],
    tin_eligible: bool,
) -> list[dict[str, object]]:
    """Rank candidate vendors for a single W9 using weighted similarity + optional TIN bonus."""
    w9_norm = w9_record["norm"]
    w9_tin = w9_norm.get("tin", "")
    scored: list[dict[str, object]] = []

    for idx in candidate_indices:
        candidate = master_records[idx]
        candidate_norm = candidate["norm"]
        component_scores = compute_component_scores(w9_norm, candidate_norm)
        base_score = combine_weighted_score(component_scores)

        tin_match = bool(tin_eligible and w9_tin and candidate_norm.get("tin", "") == w9_tin)
        tin_bonus = TIN_MATCH_BONUS if tin_match else 0.0
        final_score = min(100.0, base_score + tin_bonus)

        scored.append(
            {
                "index": idx,
                "candidate": candidate,
                "score": final_score,
                "base_score": base_score,
                "tin_bonus": tin_bonus,
                "tin_match": tin_match,
                "name_score": component_scores.get("name") or 0.0,
                "dba_score": component_scores.get("dba") or 0.0,
                "address_score": component_scores.get("address") or 0.0,
            }
        )

    scored.sort(
        key=lambda item: (
            float(item["score"]),
            float(item["name_score"]),
            float(item["address_score"]),
            float(item["dba_score"]),
        ),
        reverse=True,
    )
    return scored


def build_auto_attach_row(
    w9_record: dict[str, object],
    best_candidate: dict[str, object],
    second_score: float,
    margin: float,
    decision_reason: str,
) -> dict[str, str]:
    """Build output row used by downstream NetSuite attachment script."""
    w9_norm = w9_record["norm"]
    w9_raw = w9_record["raw"]
    candidate_record = best_candidate["candidate"]

    return {
        "internalid": str(candidate_record.get("internalid", "")),
        "filename": str(w9_norm.get("filename", "") or w9_raw.get("filename", "")),
        "match_status": "matched",
        "match_rule": "TIN+similarity" if best_candidate["tin_match"] else "similarity",
        "match_confidence": format_score(float(best_candidate["score"])),
        "best_score": format_score(float(best_candidate["score"])),
        "second_score": format_score(second_score),
        "margin": format_score(margin),
        "decision_reason": decision_reason,
        "w9_name": str(w9_raw.get("Name", "") or w9_raw.get("name", "")),
        "w9_dba": str(w9_raw.get("DBA", "") or w9_raw.get("dba", "")),
        "w9_address": str(w9_norm.get("address", "")),
        "w9_tin": str(w9_raw.get("TIN", "") or w9_raw.get("tin", "")),
        "w9_tin_conf": format_score(float(w9_norm.get("tin_conf", 0.0) or 0.0)),
        "source_used": str(w9_norm.get("source_used", "")),
    }


def build_review_row(
    w9_record: dict[str, object],
    ranked_candidates: list[dict[str, object]],
    decision: str,
    decision_reason: str,
    tin_eligible: bool,
    tin_collision_count: int,
) -> dict[str, str]:
    """Build review queue row including top 3 ranked candidate vendors."""
    w9_norm = w9_record["norm"]
    w9_raw = w9_record["raw"]

    best_score = float(ranked_candidates[0]["score"]) if ranked_candidates else 0.0
    second_score = float(ranked_candidates[1]["score"]) if len(ranked_candidates) > 1 else 0.0
    margin = best_score - second_score

    row: dict[str, str] = {
        "filename": str(w9_norm.get("filename", "") or w9_raw.get("filename", "")),
        "decision": decision,
        "decision_reason": decision_reason,
        "best_score": format_score(best_score),
        "second_score": format_score(second_score),
        "margin": format_score(margin),
        "w9_name": str(w9_raw.get("Name", "") or w9_raw.get("name", "")),
        "w9_dba": str(w9_raw.get("DBA", "") or w9_raw.get("dba", "")),
        "w9_address": str(w9_norm.get("address", "")),
        "w9_tin": str(w9_raw.get("TIN", "") or w9_raw.get("tin", "")),
        "w9_tin_type": str(w9_norm.get("tin_type", "")),
        "w9_tin_conf": format_score(float(w9_norm.get("tin_conf", 0.0) or 0.0)),
        "w9_tin_eligible": "true" if tin_eligible else "false",
        "tin_collision_candidate_count": str(tin_collision_count),
        "source_used": str(w9_norm.get("source_used", "")),
    }

    top_candidates = ranked_candidates[:3]
    for index, candidate in enumerate(top_candidates, start=1):
        record = candidate["candidate"]
        row[f"candidate{index}_internalid"] = str(record.get("internalid", ""))
        row[f"candidate{index}_name"] = str(record.get("display_name", ""))
        row[f"candidate{index}_score"] = format_score(float(candidate["score"]))
        row[f"candidate{index}_name_score"] = format_score(float(candidate["name_score"]))
        row[f"candidate{index}_dba_score"] = format_score(float(candidate["dba_score"]))
        row[f"candidate{index}_address_score"] = format_score(float(candidate["address_score"]))
        row[f"candidate{index}_tin_match"] = "true" if candidate["tin_match"] else "false"

    for index in range(len(top_candidates) + 1, 4):
        row[f"candidate{index}_internalid"] = ""
        row[f"candidate{index}_name"] = ""
        row[f"candidate{index}_score"] = ""
        row[f"candidate{index}_name_score"] = ""
        row[f"candidate{index}_dba_score"] = ""
        row[f"candidate{index}_address_score"] = ""
        row[f"candidate{index}_tin_match"] = ""

    return row


def merge_csv(
    extracted_path: Path,
    master_path: Path,
    auto_output_path: Path,
    review_output_path: Path,
    tin_conf_threshold: float,
    auto_score_threshold: float,
    margin_threshold: float,
    review_min_score: float,
) -> None:
    """
    Execute matching and decisioning.

    Important policy notes:
    - Filename is not part of the matching score.
    - EIN/TIN scoring bonus is confidence-gated.
    - EIN collisions (same extracted EIN mapped to multiple vendors) always go to review.
    """
    extracted = pd.read_csv(extracted_path, dtype=str).fillna("")
    master = pd.read_csv(master_path, dtype=str).fillna("")

    cols_w9 = resolve_columns(extracted)
    cols_master = resolve_columns(master)

    master_records = build_records(master, cols_master)
    w9_records = build_records(extracted, cols_w9)
    tin_index = build_tin_index(master_records)

    auto_rows: list[dict[str, str]] = []
    review_rows: list[dict[str, str]] = []

    decision_stats = {"auto_attach": 0, "review": 0, "unmatched": 0}
    source_stats = {"pdftotext": 0, "ocr": 0, "none": 0, "other": 0}

    all_master_indices = list(range(len(master_records)))

    for w9_record in w9_records:
        w9_norm = w9_record["norm"]
        source_used = str(w9_norm.get("source_used", "")).strip().lower()
        if source_used in source_stats:
            source_stats[source_used] += 1
        elif source_used:
            source_stats["other"] += 1
        else:
            source_stats["none"] += 1

        tin_eligible = is_tin_eligible(w9_norm, tin_conf_threshold)
        w9_tin = w9_norm.get("tin", "")
        has_extracted_ein = w9_norm.get("tin_type", "") == "EIN" and len(w9_tin) == 9

        candidate_indices = all_master_indices
        decision_reason = ""
        collision_count = 0

        # Collision handling is intentionally independent of tin_eligible:
        # if extracted EIN maps to multiple vendors, never auto-attach.
        if has_extracted_ein and w9_tin in tin_index and len(tin_index[w9_tin]) > 1:
            candidate_indices = tin_index[w9_tin]
            collision_count = len(candidate_indices)
            decision_reason = "tin_collision"

        ranked_candidates = rank_candidates(
            w9_record=w9_record,
            master_records=master_records,
            candidate_indices=candidate_indices,
            tin_eligible=tin_eligible,
        )

        best_score = float(ranked_candidates[0]["score"]) if ranked_candidates else 0.0
        second_score = float(ranked_candidates[1]["score"]) if len(ranked_candidates) > 1 else 0.0
        margin = best_score - second_score

        if not ranked_candidates:
            decision = "unmatched"
            decision_reason = decision_reason or "no_candidates"
            decision_stats[decision] += 1
            review_rows.append(
                build_review_row(
                    w9_record=w9_record,
                    ranked_candidates=ranked_candidates,
                    decision=decision,
                    decision_reason=decision_reason,
                    tin_eligible=tin_eligible,
                    tin_collision_count=collision_count,
                )
            )
            continue

        if collision_count > 1:
            decision = "review"
            decision_reason = "tin_collision"
            decision_stats[decision] += 1
            review_rows.append(
                build_review_row(
                    w9_record=w9_record,
                    ranked_candidates=ranked_candidates,
                    decision=decision,
                    decision_reason=decision_reason,
                    tin_eligible=tin_eligible,
                    tin_collision_count=collision_count,
                )
            )
            continue

        if best_score >= auto_score_threshold and margin >= margin_threshold:
            decision = "auto_attach"
            if ranked_candidates[0]["tin_match"]:
                decision_reason = "high_score_margin_with_tin"
            else:
                decision_reason = "high_score_margin"
            decision_stats[decision] += 1
            auto_rows.append(
                build_auto_attach_row(
                    w9_record=w9_record,
                    best_candidate=ranked_candidates[0],
                    second_score=second_score,
                    margin=margin,
                    decision_reason=decision_reason,
                )
            )
            continue

        if best_score >= review_min_score:
            decision = "review"
            if margin < margin_threshold:
                decision_reason = "low_margin"
            else:
                decision_reason = "score_below_auto_threshold"
            decision_stats[decision] += 1
            review_rows.append(
                build_review_row(
                    w9_record=w9_record,
                    ranked_candidates=ranked_candidates,
                    decision=decision,
                    decision_reason=decision_reason,
                    tin_eligible=tin_eligible,
                    tin_collision_count=collision_count,
                )
            )
            continue

        decision = "unmatched"
        decision_reason = "low_score"
        decision_stats[decision] += 1
        review_rows.append(
            build_review_row(
                w9_record=w9_record,
                ranked_candidates=ranked_candidates,
                decision=decision,
                decision_reason=decision_reason,
                tin_eligible=tin_eligible,
                tin_collision_count=collision_count,
            )
        )

    auto_df = pd.DataFrame(auto_rows, columns=AUTO_OUTPUT_COLUMNS)
    review_df = pd.DataFrame(review_rows, columns=REVIEW_OUTPUT_COLUMNS)

    auto_df.to_csv(auto_output_path, index=False)
    review_df.to_csv(review_output_path, index=False)

    total = len(w9_records)
    auto_count = decision_stats["auto_attach"]
    review_count = decision_stats["review"]
    unmatched_count = decision_stats["unmatched"]

    print("Matching complete:")
    if total:
        print(
            f"  auto_attach={auto_count} ({(auto_count / total) * 100:.1f}%)",
            f"review={review_count} ({(review_count / total) * 100:.1f}%)",
            f"unmatched={unmatched_count} ({(unmatched_count / total) * 100:.1f}%)",
        )
        print(
            f"  source_pdftotext={source_stats['pdftotext']}",
            f"source_ocr={source_stats['ocr']}",
            f"source_none={source_stats['none']}",
            f"source_other={source_stats['other']}",
        )
    else:
        print("  No extracted rows found.")

    print(f"Auto-attach output: {auto_output_path}")
    print(f"Review queue output: {review_output_path}")


def main() -> None:
    """CLI entry point for running the matcher as a standalone script."""
    parser = argparse.ArgumentParser(description="Match extracted W9 data to master vendor data.")
    parser.add_argument("--extracted", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--auto-output", type=Path, default=DEFAULT_AUTO_OUTPUT)
    parser.add_argument("--review-output", type=Path, default=DEFAULT_REVIEW_OUTPUT)
    parser.add_argument("--tin-conf-threshold", type=float, default=DEFAULT_TIN_CONF_THRESHOLD)
    parser.add_argument("--auto-score-threshold", type=float, default=DEFAULT_AUTO_SCORE_THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=DEFAULT_MARGIN_THRESHOLD)
    parser.add_argument("--review-min-score", type=float, default=DEFAULT_REVIEW_MIN_SCORE)
    args = parser.parse_args()

    merge_csv(
        extracted_path=args.extracted,
        master_path=args.master,
        auto_output_path=args.auto_output,
        review_output_path=args.review_output,
        tin_conf_threshold=args.tin_conf_threshold,
        auto_score_threshold=args.auto_score_threshold,
        margin_threshold=args.margin_threshold,
        review_min_score=args.review_min_score,
    )


if __name__ == "__main__":
    main()
