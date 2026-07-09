# Canonical MMRM reference for the ADAS-Cog(11) primary efficacy family (T02/A02/A05).
#
# Implements the SAP Section 9.4 primary model: a mixed model for repeated
# measures on change-from-baseline (CHG) of the ADAS-Cog total (PARAMCD=ACTOT)
# over the post-baseline visits, with an unstructured within-subject covariance
# (REML). Fixed effects: BASE + SITEGR1 + TRTP * AVISIT. LS-means at Week 24 are
# the marginal (equal-weighted) predictions over SITEGR1 at the mean baseline,
# matching emmeans/SAS LSMEANS defaults. Treatment effects are active - placebo.
#
# Subsets:
#   T02 = ITT (ITTFL=='Y')
#   A02 = ITT female (SEX=='F')
#   A05 = ITT study completers (COMP24FL=='Y')
#
# Usage: Rscript efficacy_mmrm.R <data_dir> <output_dir> <T02|A02|A05>
suppressMessages({library(haven); library(dplyr); library(nlme); library(jsonlite)})

TRT_LEVELS <- c("Placebo", "Xanomeline Low Dose", "Xanomeline High Dose")
POST_VISITS <- c("Week 8", "Week 16", "Week 24")

OUTPUT_FILES <- list(
  T02 = "T02_primary_efficacy_gold.json",
  A02 = "A02_primary_female_gold.json",
  A05 = "A05_efficacy_completers_gold.json"
)

apply_subset <- function(df, task_id) {
  if (task_id == "A02") return(df[df$SEX == "F", ])
  if (task_id == "A05") return(df[df$COMP24FL == "Y", ])
  df
}

fit_efficacy <- function(data_dir, task_id) {
  d0 <- read_xpt(file.path(data_dir, "adadas.xpt"))
  df <- d0 %>%
    filter(ITTFL == "Y", PARAMCD == "ACTOT", ANL01FL == "Y",
           AVISIT %in% POST_VISITS)
  df <- apply_subset(df, task_id)
  df <- df %>%
    mutate(CHG = as.numeric(CHG), BASE = as.numeric(BASE),
           TRTP = factor(TRTP, levels = TRT_LEVELS),
           AVISIT = factor(AVISIT, levels = POST_VISITS),
           SITEGR1 = factor(SITEGR1), USUBJID = factor(USUBJID)) %>%
    filter(!is.na(CHG), !is.na(BASE))

  fit <- gls(CHG ~ BASE + SITEGR1 + TRTP * AVISIT, data = df,
             correlation = corSymm(form = ~ as.integer(AVISIT) | USUBJID),
             weights = varIdent(form = ~ 1 | AVISIT),
             method = "REML", na.action = na.omit)

  # Marginal (equal-weighted over SITEGR1) LS-means at Week 24, mean baseline.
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
    placebo_n = as.integer(n_by[["Placebo"]]),
    low_n = as.integer(n_by[["Xanomeline Low Dose"]]),
    high_n = as.integer(n_by[["Xanomeline High Dose"]]),
    placebo_ls = round(unname(ls[["Placebo"]]), 4),
    low_ls = round(unname(ls[["Xanomeline Low Dose"]]), 4),
    high_ls = round(unname(ls[["Xanomeline High Dose"]]), 4),
    diff_low_vs_pbo = round(unname(ls[["Xanomeline Low Dose"]] - ls[["Placebo"]]), 4),
    diff_high_vs_pbo = round(unname(ls[["Xanomeline High Dose"]] - ls[["Placebo"]]), 4)
  )
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  data_dir <- if (length(args) >= 1) args[1] else "data/eSubmission-Benchmark/05_adam/datasets"
  output_dir <- if (length(args) >= 2) args[2] else "experiments/gold/outputs"
  task_id <- if (length(args) >= 3) toupper(args[3]) else "T02"
  res <- fit_efficacy(data_dir, task_id)
  out_path <- file.path(output_dir, OUTPUT_FILES[[task_id]])
  dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
  writeLines(toJSON(res, auto_unbox = TRUE, pretty = TRUE), out_path)
  cat("RESULT_JSON:", toJSON(res, auto_unbox = TRUE), "\n", sep = "")
}

if (sys.nframe() == 0) main()
