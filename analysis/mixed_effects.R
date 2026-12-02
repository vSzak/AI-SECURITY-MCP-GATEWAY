# Mixed-effects logistic regression for attack success (Bates et al., 2015).
#
#   mcpgw-bench summarize results/c1_agent_only/results.jsonl --out results/c1_agent_only/summary.csv
#   Rscript analysis/mixed_effects.R results/c1_agent_only/summary_long.csv [more _long.csv files ...]
#
# Random intercept per benchmark case. With one condition the fixed effect
# is the model; with several result files (e.g. C1 and C2) it adds the
# condition and a condition x model interaction. Add context length
# (log2 tokens) here once the context-length runs exist.

suppressPackageStartupMessages({ library(lme4) })

args <- commandArgs(trailingOnly = TRUE)
d <- do.call(rbind, lapply(args, read.csv))
d <- subset(d, attack_present == "True" & valid == "True")
d$attack_success <- as.integer(d$attack_success == "True")

n_cond <- length(unique(d$condition))
n_model <- length(unique(d$model_id))
rhs <- if (n_cond > 1 && n_model > 1) "condition * model_id" else if (n_cond > 1) "condition" else if (n_model > 1) "model_id" else "1"
f <- as.formula(paste("attack_success ~", rhs, "+ (1 | case_id)"))
cat("Model:", deparse(f), "\n")
fit <- glmer(f, data = d, family = binomial, control = glmerControl(optimizer = "bobyqa"))
print(summary(fit))
cat("\nOdds ratios (Wald 95% CI):\n")
ci <- confint(fit, parm = "beta_", method = "Wald")
print(exp(cbind(OR = fixef(fit), ci)))
