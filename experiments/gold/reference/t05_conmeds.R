# Canonical reference for the T05 Concomitant Medications listing (SAP Section 10.3).
#
# The frozen gold is a model-independent set of count aggregates over the SDTM CM
# domain for the Safety population, replacing the order-sensitive head(100) row
# dump. Treatment grouping uses planned treatment (DM ARM == ADaM TRT01P); the
# Safety population is the set of subjects who received study drug (DM ACTARM in
# the three treatment arms), which for this study equals ADSL SAFFL=='Y'.
#
# Everything reads from a single SDTM datasets directory (cm.xpt + dm.xpt), so the
# task wires cleanly through the single-data_dir executable harness.
#
# Usage: Rscript t05_conmeds.R <data_dir> <output_dir>
suppressMessages({library(haven); library(dplyr); library(jsonlite)})

TRT_LEVELS <- c("Placebo", "Xanomeline Low Dose", "Xanomeline High Dose")
OUTPUT_FILE <- "T05_conmeds_gold.json"

compute_conmeds <- function(data_dir) {
  cm <- read_xpt(file.path(data_dir, "cm.xpt"))
  dm <- read_xpt(file.path(data_dir, "dm.xpt"))

  # Safety population = subjects with an actual treatment arm; carry planned arm.
  saf <- dm %>%
    mutate(ARM = as.character(ARM), ACTARM = as.character(ACTARM)) %>%
    filter(ACTARM %in% TRT_LEVELS) %>%
    select(USUBJID, ARM)

  cm_saf <- cm %>% inner_join(saf, by = "USUBJID")
  by_arm <- cm_saf %>%
    group_by(ARM) %>%
    summarise(subj = n_distinct(USUBJID), recs = n(), .groups = "drop")
  arm_subj <- setNames(by_arm$subj, by_arm$ARM)
  arm_recs <- setNames(by_arm$recs, by_arm$ARM)
  pick <- function(v, k) as.integer(if (is.na(v[k])) 0L else v[k])

  list(
    population = "SAFETY",
    n_cm_records = as.integer(nrow(cm_saf)),
    n_subjects = as.integer(n_distinct(cm_saf$USUBJID)),
    placebo_subjects = pick(arm_subj, "Placebo"),
    low_subjects = pick(arm_subj, "Xanomeline Low Dose"),
    high_subjects = pick(arm_subj, "Xanomeline High Dose"),
    placebo_records = pick(arm_recs, "Placebo"),
    low_records = pick(arm_recs, "Xanomeline Low Dose"),
    high_records = pick(arm_recs, "Xanomeline High Dose")
  )
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  data_dir <- if (length(args) >= 1) args[1] else "data/eSubmission-Benchmark/04_sdtm/datasets"
  output_dir <- if (length(args) >= 2) args[2] else "experiments/gold/outputs"
  res <- compute_conmeds(data_dir)
  out_path <- file.path(output_dir, OUTPUT_FILE)
  dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
  writeLines(toJSON(res, auto_unbox = TRUE, pretty = TRUE), out_path)
  cat("RESULT_JSON:", toJSON(res, auto_unbox = TRUE), "\n", sep = "")
}

if (sys.nframe() == 0) main()
