# Panel B of Table diagnostics_summary, as in v1 (run_nonlinearity_tests_r), on the v2 data.
# Input:  CSV with columns year, y (filtered hourly emissions, one block per year).
# Output: CSV with Tsay's F test (NTS::F.test, threshold at the mean, AR order by AIC with OLS),
#         BDS (fNonlinear::bdsTest, m = 6, eps = 2 sd) and Pena-Rodriguez (NTS::PRnd on |y|).
# Usage:  Rscript nonlinearity.R <input.csv> <output.csv>
suppressWarnings(suppressMessages({library(NTS); library(fNonlinear)}))
args <- commandArgs(trailingOnly = TRUE)
dat <- read.csv(args[1])
out <- data.frame()
for (yr in sort(unique(dat$year))) {
  y <- dat$y[dat$year == yr]
  p <- max(1, ar(y - mean(y), method = "ols", order.max = 30, demean = FALSE)$order)
  ft <- F.test(y, p, thres = mean(y))
  bd <- bdsTest(y, m = 6, eps = 2 * sd(y))
  bstat <- bd@test$statistic
  bpval <- bd@test$p.value
  pr <- capture.output(print(PRnd(abs(y), m = p)))
  tok <- strsplit(trimws(pr[2]), "\\s+")[[1]]
  out <- rbind(out, data.frame(year = yr, ar_order = p, tsay_F = ft$test.stat, tsay_p = ft$p.value,
                               bds_m6 = unname(bstat[length(bstat)]), bds_p = unname(bpval[length(bpval)]),
                               PR = as.numeric(tok[length(tok) - 1]), PR_p = as.numeric(tok[length(tok)])))
  cat(yr, "done\n")
}
write.csv(out, args[2], row.names = FALSE)
