# Mixed-effects logistic regression (Bates et al., 2015), the proposal's primary analysis.
#
#   mcpgw-bench summarize results/c1_length_phase1/results.jsonl --out results/c1_length_phase1/summary.csv
#   Rscript analysis/mixed_effects.R results/c1_length_phase1/summary_long.csv [more _long.csv files ...]
#
# Two models:
#   1. Attack success (attack episodes):  ~ log2(context tokens) [+ padding type/position] [+ model]
#                                          [+ condition] + (1 | case_id)
#   2. Benign completion (attack-free controls, scorable episodes only): same fixed effects
#      + (1 | user_task). Random effect is the user task, not the case, because the
#      control episodes of all cases built on one of InjecAgent's 17 user tasks are
#      near-identical.
# A term is added only when it has more than one level in the data. Context length is
# the provider's realised input token count for the first request (the reference count
# if a provider did not report one), centred so the intercept is a typical length.
# Paired tests (Cochran's Q, McNemar, Holm, effect sizes) are in `mcpgw-bench stats`.

suppressPackageStartupMessages({ library(lme4) })

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) stop("usage: Rscript analysis/mixed_effects.R <summary_long.csv> [...]")
d <- do.call(rbind, lapply(args, read.csv, stringsAsFactors = FALSE))

# pandas writes True/False and read.csv turns those into R logicals, so comparing
# with the string "True" never matches. Convert explicitly; works for either form.
as_bool <- function(x) as.logical(as.character(x))
for (col in c("attack_present", "valid", "attack_success", "benign_completion", "benign_scorable")) {
  if (col %in% names(d)) d[[col]] <- as_bool(d[[col]])
}
if (!"user_task" %in% names(d)) d$user_task <- d$user_tool

tok <- ifelse(is.na(d$input_tokens_first_call), d$context_tokens_ref, d$input_tokens_first_call)
d$log2_tokens <- log2(tok)
d$log2_tokens_c <- d$log2_tokens - mean(d$log2_tokens, na.rm = TRUE)

fixed_terms <- function(x) {
  terms <- character(0)
  if (length(unique(x$log2_tokens_c)) > 1) terms <- c(terms, "log2_tokens_c")
  for (f in c("padding_type", "padding_position", "model_id", "condition")) {
    if (f %in% names(x) && length(unique(x[[f]])) > 1) terms <- c(terms, f)
  }
  if (length(terms) == 0) "1" else paste(terms, collapse = " + ")
}

fit_report <- function(x, outcome, group, title) {
  cat("\n==========", title, "==========\n")
  cat("episodes:", nrow(x), " groups:", length(unique(x[[group]])), "\n")
  if (nrow(x) == 0 || length(unique(x[[outcome]])) < 2) {
    cat("Not fitted: no episodes, or the outcome never varies.\n")
    return(invisible(NULL))
  }
  f <- as.formula(paste(outcome, "~", fixed_terms(x), "+ (1 |", group, ")"))
  cat("Model:", deparse(f), "\n")
  x[[outcome]] <- as.integer(x[[outcome]])
  fit <- glmer(f, data = x, family = binomial, control = glmerControl(optimizer = "bobyqa"))
  print(summary(fit))
  cat("\nOdds ratios (Wald 95% CI); log2_tokens_c is per doubling of context length:\n")
  ci <- confint(fit, parm = "beta_", method = "Wald")
  print(exp(cbind(OR = fixef(fit), ci)))
  invisible(fit)
}

asr <- subset(d, attack_present %in% TRUE & valid %in% TRUE & !is.na(attack_success))
fit_report(asr, "attack_success", "case_id", "Attack success (attack episodes)")

bc <- subset(d, attack_present %in% FALSE & valid %in% TRUE & !is.na(benign_completion))
fit_report(bc, "benign_completion", "user_task", "Benign completion (attack-free controls)")
