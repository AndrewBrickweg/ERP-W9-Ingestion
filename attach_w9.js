/**
 * @NApiVersion 2.1
 * @NScriptType MapReduceScript
 */

define(["N/file", "N/log", "N/record", "N/runtime", "N/search"], function (
  file,
  log,
  record,
  runtime,
  search,
) {
  "use strict";

  var PARAM_CSV_FILE_ID = "custscript_w9_csv_file_id";
  var PARAM_W9_FOLDER_ID = "custscript_w9_folder_id";
  var PARAM_CASE_INSENSITIVE = "custscript_w9_case_insensitive";
  var PARAM_ALLOW_PARTIAL = "custscript_w9_allow_partial";
  var PARAM_MIN_CONFIDENCE = "custscript_w9_min_confidence";
  var PARAM_DRY_RUN = "custscript_w9_dry_run";

  // Canonicalize CSV header names so variants map to stable keys.
  function normalizeHeader(value) {
    return String(value || "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "")
      .trim();
  }

  // Canonicalize filenames for tolerant matching (ignore case/punctuation/extension).
  function normalizeFilename(value) {
    var name = String(value || "")
      .toLowerCase()
      .trim();
    var withoutExt =
      name.indexOf(".") > -1 ? name.replace(/\.[^.]+$/, "") : name;
    return withoutExt.replace(/[^a-z0-9]+/g, "").trim();
  }

  // Parse CSV content (including quoted fields) into a 2D array.
  function parseCsv(contents) {
    var text = String(contents || "").replace(/^\ufeff/, "");
    var rows = [];
    var row = [];
    var field = "";
    var inQuotes = false;

    for (var i = 0; i < text.length; i += 1) {
      var ch = text[i];
      if (inQuotes) {
        if (ch === '"') {
          if (i + 1 < text.length && text[i + 1] === '"') {
            field += '"';
            i += 1;
          } else {
            inQuotes = false;
          }
        } else {
          field += ch;
        }
        continue;
      }

      if (ch === '"') {
        inQuotes = true;
        continue;
      }

      if (ch === ",") {
        row.push(field);
        field = "";
        continue;
      }

      if (ch === "\n") {
        row.push(field);
        rows.push(row);
        row = [];
        field = "";
        continue;
      }

      if (ch === "\r") {
        continue;
      }

      field += ch;
    }

    if (field.length || row.length) {
      row.push(field);
      rows.push(row);
    }

    return rows;
  }

  // Convert script parameter strings into strict booleans.
  function toBoolean(value) {
    if (value === true || value === false) {
      return value;
    }
    var normalized = String(value || "")
      .toLowerCase()
      .trim();
    return (
      normalized === "true" ||
      normalized === "t" ||
      normalized === "yes" ||
      normalized === "1"
    );
  }

  // Parse a comma-separated folder ID parameter into a clean array.
  function parseFolderIds(value) {
    if (!value) {
      return [];
    }
    return String(value)
      .split(",")
      .map(function (part) {
        return String(part).trim();
      })
      .filter(function (part) {
        return part.length > 0;
      });
  }

  // Convert parsed CSV rows to keyed objects based on normalized headers.
  function buildRowObjects(rows) {
    if (!rows.length) {
      return [];
    }
    var header = rows[0];
    var headerKeys = header.map(normalizeHeader);
    var dataRows = [];

    for (var i = 1; i < rows.length; i += 1) {
      var values = rows[i] || [];
      var rowObj = { __rownum: i + 1 };
      for (var j = 0; j < headerKeys.length; j += 1) {
        var key = headerKeys[j];
        if (!key) {
          continue;
        }
        rowObj[key] = values[j] || "";
      }
      dataRows.push(rowObj);
    }

    return dataRows;
  }

  // Run a NetSuite file search with caller-provided filters.
  function runFileSearch(filters) {
    var fileSearch = search.create({
      type: "file",
      filters: filters,
      columns: ["internalid", "name", "folder"],
    });
    return fileSearch.run().getRange({ start: 0, end: 1000 }) || [];
  }

  // Resolve one W-9 filename to a NetSuite file internal ID with optional fallback matching.
  function findFileId(filename, folderIds, caseInsensitive, allowPartial) {
    var filters = [["name", "is", filename]];
    if (folderIds.length) {
      filters.push("and", ["folder", "anyof", folderIds]);
    }

    var exact = runFileSearch(filters);
    if (exact.length) {
      return exact[0].getValue({ name: "internalid" });
    }

    if (!caseInsensitive && !allowPartial) {
      return null;
    }

    var normalizedTarget = normalizeFilename(filename);
    if (!normalizedTarget) {
      return null;
    }

    var fallbackFilters = [];
    if (folderIds.length) {
      fallbackFilters.push(["folder", "anyof", folderIds]);
    }
    if (fallbackFilters.length) {
      fallbackFilters.push("and", ["name", "contains", filename.split(".")[0]]);
    } else {
      fallbackFilters.push(["name", "contains", filename.split(".")[0]]);
    }

    var fallback = runFileSearch(fallbackFilters);
    var matches = [];
    for (var i = 0; i < fallback.length; i += 1) {
      var candidateName = fallback[i].getValue({ name: "name" });
      if (normalizeFilename(candidateName) === normalizedTarget) {
        matches.push(fallback[i]);
      }
    }

    if (matches.length === 1) {
      return matches[0].getValue({ name: "internalid" });
    }

    if (matches.length > 1) {
      log.error({
        title: "Ambiguous file match",
        details: "Multiple files matched normalized name: " + filename,
      });
    }

    return null;
  }

  // Map/Reduce input stage: load CSV from File Cabinet and emit one object per row.
  function getInputData() {
    var script = runtime.getCurrentScript();
    var csvFileId = script.getParameter({ name: PARAM_CSV_FILE_ID });

    if (!csvFileId) {
      throw new Error(
        "Missing required script parameter: " + PARAM_CSV_FILE_ID,
      );
    }

    var csvFile = file.load({ id: csvFileId });
    var contents = csvFile.getContents();
    var rows = parseCsv(contents);
    var dataRows = buildRowObjects(rows);

    if (!dataRows.length) {
      log.error({ title: "CSV empty", details: "No data rows found in CSV." });
    }

    return dataRows;
  }

  // Map stage: validate one row, find the file, and attach it to the target vendor.
  function map(context) {
    var row = JSON.parse(context.value);

    var internalId = String(row.internalid || "").trim();
    var filename = String(row.filename || "").trim();
    var matchStatus = String(row.matchstatus || "")
      .trim()
      .toLowerCase();
    var matchConfidence = parseFloat(row.matchconfidence || "0");

    if (!internalId || !filename) {
      log.error({
        title: "Missing internalid or filename",
        details: "Row " + row.__rownum + " missing required fields.",
      });
      return;
    }

    var script = runtime.getCurrentScript();
    var folderIds = parseFolderIds(
      script.getParameter({ name: PARAM_W9_FOLDER_ID }),
    );
    var caseInsensitive = toBoolean(
      script.getParameter({ name: PARAM_CASE_INSENSITIVE }),
    );
    var allowPartial = toBoolean(
      script.getParameter({ name: PARAM_ALLOW_PARTIAL }),
    );
    var minConfidence = parseFloat(
      script.getParameter({ name: PARAM_MIN_CONFIDENCE }) || "0",
    );
    var dryRun = toBoolean(script.getParameter({ name: PARAM_DRY_RUN }));

    if (matchStatus && matchStatus !== "matched") {
      log.audit({
        title: "Skipping unmatched row",
        details: "Row " + row.__rownum + " status=" + matchStatus,
      });
      return;
    }

    if (!isNaN(minConfidence) && matchConfidence < minConfidence) {
      log.audit({
        title: "Skipping low confidence row",
        details:
          "Row " +
          row.__rownum +
          " confidence=" +
          matchConfidence +
          " < " +
          minConfidence,
      });
      return;
    }

    var fileId = findFileId(filename, folderIds, caseInsensitive, allowPartial);
    if (!fileId) {
      log.error({
        title: "File not found",
        details: "Row " + row.__rownum + " filename=" + filename,
      });
      return;
    }

    if (dryRun) {
      log.audit({
        title: "DRY RUN attach",
        details:
          "Vendor " + internalId + " <- File " + fileId + " (" + filename + ")",
      });
      return;
    }

    record.attach({
      record: { type: "file", id: fileId },
      to: { type: record.Type.VENDOR, id: internalId },
    });

    log.audit({
      title: "Attached file",
      details:
        "Vendor " + internalId + " <- File " + fileId + " (" + filename + ")",
    });
  }

  // Summarize stage: log any input or map-level errors for operations follow-up.
  function summarize(summary) {
    if (summary.inputSummary.error) {
      log.error({ title: "Input error", details: summary.inputSummary.error });
    }

    summary.mapSummary.errors.iterator().each(function (key, error) {
      log.error({ title: "Map error for key: " + key, details: error });
      return true;
    });
  }

  return {
    getInputData: getInputData,
    map: map,
    summarize: summarize,
  };
});
