# Canonical reference for the T06 Laboratory Shift Table (SAP Section 11.4).
#
# The frozen gold is a model-independent set of count aggregates over a proper
# per-subject baseline-to-worst-post-baseline shift, replacing the prior logic
# that double-counted a subject across multiple cells. Computed on the Safety
# population over the ADLBC chemistry analysis dataset and summed across all
# analysed parameters; the worsening (Normal -> High) cell is additionally split
# by treatment arm to exercise the by-treatment-group requirement.
#
# Per subject x parameter (only those with both a baseline and >=1 post-baseline
# analysis value): baseline category = BNRIND; worst post-baseline category =
# the most abnormal ANRIND among post-baseline analysis records (AVISITN > 0,
# ANL01FL == 'Y'). Abnormal (Low/High) outranks Normal; among abnormal, High is
# taken over Low (no subject x parameter has both, so this tie-break is inert).
# This dataset carries only Normal/High indicators, so the Low cells are 0 but
# retained to document the SAP-specified 3-category (Normal/Low/High) structure.
#
# Usage: Rscript t06_lab_shift.R <data_dir> <output_dir>
suppressMessages({library(haven); library(dplyr); library(jsonlite)})

OUTPUT_FILE <- "T06_lab_shift_gold.json"

# Collapse the raw indicator to one of N / L / H (blank/other -> NA).
norm_ind <- function(x) {
  x <- toupper(trimws(as.character(x)))
  ifelse(x %in% c("N", "NORMAL"), "N",
    ifelse(x %in% c("L", "LOW"), "L",
      ifelse(x %in% c("H", "HIGH"), "H", NA_character_)))
}

worst_of <- function(inds) {
  inds <- inds[!is.na(inds)]
  if (length(inds) == 0) return(NA_character_)
  if (any(inds == "H")) return("H")
  if (any(inds == "L")) return("L")
  "N"
}

arm_of <- function(trta) {
  t <- as.character(trta)
  ifelse(grepl("Placebo", t, ignore.case = TRUE), "placebo",
    ifelse(grepl("High", t, ignore.case = TRUE), "high",
      ifelse(grepl("Low", t, ignore.case = TRUE), "low", "other")))
}

compute_shift <- function(data_dir) {
  adlbc <- read_xpt(file.path(data_dir, "adlbc.xpt")) %>% filter(SAFFL == "Y")

  # Baseline category per subject x parameter (BNRIND is constant within group).
  base_cat <- adlbc %>%
    mutate(bcat = norm_ind(BNRIND)) %>%
    filter(!is.na(bcat)) %>%
    distinct(USUBJID, PARAMCD, bcat)

  # Worst post-baseline category per subject x parameter.
  worst_cat <- adlbc %>%
    filter(AVISITN > 0, ANL01FL == "Y") %>%
    mutate(acat = norm_ind(ANRIND)) %>%
    filter(!is.na(acat)) %>%
    group_by(USUBJID, PARAMCD) %>%
    summarise(wcat = worst_of(acat), .groups = "drop")

  arm <- adlbc %>% distinct(USUBJID, TRTA) %>% mutate(arm = arm_of(TRTA))

  pairs <- base_cat %>%
    inner_join(worst_cat, by = c("USUBJID", "PARAMCD")) %>%
    inner_join(arm %>% select(USUBJID, arm), by = "USUBJID")

  cell <- function(b, w) as.integer(sum(pairs$bcat == b & pairs$wcat == w))
  n_to_high <- function(a) as.integer(sum(pairs$bcat == "N" & pairs$wcat == "H" & pairs$arm == a))

  list(
    population = "SAFETY",
    n_parameters = as.integer(n_distinct(pairs$PARAMCD)),
    n_subject_param_pairs = as.integer(nrow(pairs)),
    n_normal_to_normal = cell("N", "N"),
    n_normal_to_high = cell("N", "H"),
    n_high_to_normal = cell("H", "N"),
    n_high_to_high = cell("H", "H"),
    n_any_low = as.integer(sum(pairs$bcat == "L" | pairs$wcat == "L")),
    worsened_placebo = n_to_high("placebo"),
    worsened_low = n_to_high("low"),
    worsened_high = n_to_high("high")
  )
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  data_dir <- if (length(args) >= 1) args[1] else "data/eSubmission-Benchmark/05_adam/datasets"
  output_dir <- if (length(args) >= 2) args[2] else "experiments/gold/outputs"
  res <- compute_shift(data_dir)
  out_path <- file.path(output_dir, OUTPUT_FILE)
  dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
  writeLines(toJSON(res, auto_unbox = TRUE, pretty = TRUE), out_path)
  cat("RESULT_JSON:", toJSON(res, auto_unbox = TRUE), "\n", sep = "")
}

if (sys.nframe() == 0) main()
