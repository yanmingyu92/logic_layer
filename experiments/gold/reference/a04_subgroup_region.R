# Canonical reference for A04: subgroup analysis of the primary efficacy MMRM by
# geographic grouping (ad-hoc child of T02).
#
# The CDISC pilot ADaM (ADADAS) carries no REGION1/REGION/COUNTRY variable (the
# study is single-region); the geographic grouping actually present is SITEGR1
# (pooled investigative sites), which is also the parent T02 model's geographic
# covariate. A04 therefore operationalises the requested region subgroup as
# SITEGR1 and inherits the parent MMRM unchanged except for adding the
# treatment x subgroup interaction (TRTP * SITEGR1) -- i.e. a model-based
# subgroup analysis, not the prior naive per-cell means.
#
# Model (ITT, PARAMCD=ACTOT, post-baseline visits, REML, unstructured within-
# subject covariance): CHG ~ BASE + SITEGR1 + TRTP*AVISIT + TRTP*SITEGR1.
# Reported treatment contrasts are the marginal (equal-weighted over SITEGR1)
# Week-24 LS-mean predictions, active - placebo, exactly as the parent does.
#
# Usage: Rscript a04_subgroup_region.R <data_dir> <output_dir>
suppressMessages({library(haven); library(dplyr); library(nlme); library(jsonlite)})

TRT_LEVELS <- c("Placebo", "Xanomeline Low Dose", "Xanomeline High Dose")
POST_VISITS <- c("Week 8", "Week 16", "Week 24")
OUTPUT_FILE <- "A04_subgroup_region_gold.json"

fit_subgroup <- function(data_dir) {
  d0 <- read_xpt(file.path(data_dir, "adadas.xpt"))
  df <- d0 %>%
    filter(ITTFL == "Y", PARAMCD == "ACTOT", ANL01FL == "Y",
           AVISIT %in% POST_VISITS) %>%
    mutate(CHG = as.numeric(CHG), BASE = as.numeric(BASE),
           TRTP = factor(TRTP, levels = TRT_LEVELS),
           AVISIT = factor(AVISIT, levels = POST_VISITS),
           SITEGR1 = factor(SITEGR1), USUBJID = factor(USUBJID)) %>%
    filter(!is.na(CHG), !is.na(BASE))

  fit <- gls(CHG ~ BASE + SITEGR1 + TRTP * AVISIT + TRTP * SITEGR1, data = df,
             correlation = corSymm(form = ~ as.integer(AVISIT) | USUBJID),
             weights = varIdent(form = ~ 1 | AVISIT),
             method = "REML", na.action = na.omit)

  # Marginal (equal-weighted over SITEGR1) Week-24 LS-means at the mean baseline.
  sites <- levels(droplevels(df$SITEGR1))
  grid <- expand.grid(SITEGR1 = factor(sites, levels = levels(df$SITEGR1)),
                      TRTP = factor(TRT_LEVELS, levels = TRT_LEVELS),
                      stringsAsFactors = FALSE)
  grid$BASE <- mean(df$BASE)
  grid$AVISIT <- factor("Week 24", levels = POST_VISITS)
  grid$pred <- as.numeric(predict(fit, newdata = grid))
  ls <- tapply(grid$pred, grid$TRTP, mean)[TRT_LEVELS]

  ns <- df %>% group_by(TRTP) %>% summarise(n = n_distinct(USUBJID), .groups = "drop")
  n_by <- setNames(ns$n, as.character(ns$TRTP))[TRT_LEVELS]
  n_by[is.na(n_by)] <- 0L

  list(
    population = "ITT",
    subgroup_variable = "SITEGR1",
    n_subgroups = as.integer(n_distinct(df$SITEGR1)),
    placebo_n = as.integer(n_by[["Placebo"]]),
    low_n = as.integer(n_by[["Xanomeline Low Dose"]]),
    high_n = as.integer(n_by[["Xanomeline High Dose"]]),
    total_n = as.integer(n_distinct(df$USUBJID)),
    diff_low_vs_pbo = round(unname(ls[["Xanomeline Low Dose"]] - ls[["Placebo"]]), 4),
    diff_high_vs_pbo = round(unname(ls[["Xanomeline High Dose"]] - ls[["Placebo"]]), 4)
  )
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  data_dir <- if (length(args) >= 1) args[1] else "data/eSubmission-Benchmark/05_adam/datasets"
  output_dir <- if (length(args) >= 2) args[2] else "experiments/gold/outputs"
  res <- fit_subgroup(data_dir)
  out_path <- file.path(output_dir, OUTPUT_FILE)
  dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
  writeLines(toJSON(res, auto_unbox = TRUE, pretty = TRUE), out_path)
  cat("RESULT_JSON:", toJSON(res, auto_unbox = TRUE), "\n", sep = "")
}

if (sys.nframe() == 0) main()
