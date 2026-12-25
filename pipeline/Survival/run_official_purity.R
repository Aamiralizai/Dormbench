# run_official_purity.R
# Runs the canonical ESTIMATE (MD Anderson) and MCP-counter (Becht et al.)
# implementations on the cohort matrices exported by `dormbench wp9`, writing
# one CSV of per-sample scores per cohort. This gives WP9 the validated
# reference algorithms rather than the marker-mean proxies.
#
# PREREQUISITE: run `dormbench wp9` first. It writes, into your results folder:
#   wp9_expr_METABRIC.csv, wp9_expr_TCGA.csv, wp9_expr_SCANB.csv
# each already genes (rows) x samples (columns) with gene symbols, TCGA already
# tumour-only. This script reads those, so there are no paths to hunt for.
#
# Usage (from the repo root, after editing RESULTS_DIR if needed):
#   Rscript scripts/run_official_purity.R
#
# Requires: estimate, MCPcounter (already installed in your R environment).

suppressMessages({
  library(estimate)
  library(MCPcounter)
})

## ---- CONFIG ---------------------------------------------------------------
## Point this at the folder where `dormbench wp9` wrote its outputs.
## The default assumes you run from the repo root and results live in ./results
RESULTS_DIR <- "results"
## Platform for ESTIMATE's optional purity sigmoid; the Stromal/Immune/ESTIMATE
## scores WP9 uses are platform-independent, so this rarely matters.
PLATFORM <- "illumina"   # affymetrix | agilent | illumina
## ---------------------------------------------------------------------------

read_expr <- function(path) {
  m <- read.csv(path, row.names = 1, check.names = FALSE,
                stringsAsFactors = FALSE)
  num <- vapply(m, is.numeric, logical(1))
  as.matrix(m[, num, drop = FALSE])
}

run_estimate <- function(expr, tag) {
  tmp_in  <- file.path(tempdir(), paste0(tag, "_expr.txt"))
  tmp_gct <- file.path(tempdir(), paste0(tag, "_common.gct"))
  tmp_out <- file.path(tempdir(), paste0(tag, "_estimate.gct"))
  write.table(data.frame(GeneSymbol = rownames(expr), expr, check.names = FALSE),
              tmp_in, sep = "\t", quote = FALSE, row.names = FALSE)
  filterCommonGenes(input.f = tmp_in, output.f = tmp_gct, id = "GeneSymbol")
  estimateScore(tmp_gct, tmp_out, platform = PLATFORM)

  # The ESTIMATE .gct has 2 header lines, then a row per score (StromalScore,
  # ImmuneScore, ESTIMATEScore[, TumorPurity]) with samples as COLUMNS. Column
  # 1 is the score name (NAME), column 2 is a description, columns 3+ are the
  # per-sample values. Read it explicitly and transpose so samples become rows.
  raw <- read.delim(tmp_out, skip = 2, header = TRUE, check.names = FALSE,
                    stringsAsFactors = FALSE)
  # first column = score name; second column = Description; rest = samples
  score_names <- raw[[1]]
  vals <- raw[, -(1:2), drop = FALSE]          # scores (rows) x samples (cols)
  rownames(vals) <- score_names
  # transpose -> samples (rows) x scores (cols); fix R's mangling of sample ids
  out <- as.data.frame(t(vals), check.names = FALSE)
  colnames(out) <- score_names
  # ESTIMATE prefixes sample columns with 'X' when they start with a digit or
  # contain '-'; restore by matching against the true sample order
  if (nrow(out) == ncol(expr)) {
    rownames(out) <- colnames(expr)
  }
  # coerce to numeric
  for (cc in colnames(out)) out[[cc]] <- as.numeric(as.character(out[[cc]]))
  out
}

run_mcp <- function(expr, tag) {
  mcp <- MCPcounter.estimate(expr, featuresType = "HUGO_symbols")
  as.data.frame(t(mcp))
}

exports <- list.files(RESULTS_DIR, pattern = "^wp9_expr_.*\\.csv$",
                      full.names = TRUE)
if (length(exports) == 0) {
  stop("No wp9_expr_*.csv files found in '", RESULTS_DIR,
       "'. Run `dormbench wp9` first.")
}

for (path in exports) {
  tag <- sub("^wp9_expr_", "", sub("\\.csv$", "", basename(path)))
  message(sprintf("[%s] reading %s", tag, basename(path)))
  expr <- read_expr(path)
  message(sprintf("   %d genes x %d samples", nrow(expr), ncol(expr)))

  est <- tryCatch(run_estimate(expr, tag),
                  error = function(e) { message("   ESTIMATE failed: ",
                                                conditionMessage(e)); NULL })
  mcp <- tryCatch(run_mcp(expr, tag),
                  error = function(e) { message("   MCP-counter failed: ",
                                                conditionMessage(e)); NULL })

  out <- data.frame(sample = colnames(expr), stringsAsFactors = FALSE)
  if (!is.null(est)) { est$sample <- rownames(est)
                       out <- merge(out, est, by = "sample", all.x = TRUE) }
  if (!is.null(mcp)) { mcp$sample <- rownames(mcp)
                       out <- merge(out, mcp, by = "sample", all.x = TRUE) }

  out_path <- file.path(RESULTS_DIR, paste0("purity_official_", tag, ".csv"))
  write.csv(out, out_path, row.names = FALSE)
  message(sprintf("   written: %s  (%d samples, %d score columns)",
                  basename(out_path), nrow(out), ncol(out) - 1))
}

message("\nDone. Upload the results/purity_official_*.csv files.")
