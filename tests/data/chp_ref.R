suppressWarnings(library(MSTest))
set.seed(42)
out <- c()
for (case in 1:3) {
  n <- 600
  y <- as.numeric(arima.sim(list(ar = c(0.5, 0.2)), n = n)) + 2
  if (case == 2) y[301:600] <- y[301:600] + 1.5          # a mean shift (alternative-like)
  if (case == 3) { s <- rep(c(0, 1), each = 25, length.out = n); y <- y + 1.2 * s }
  write.csv(data.frame(y = y), sprintf("chp_case%d.csv", case), row.names = FALSE)
  mdl <- ARmdl(matrix(y), 2, list(const = TRUE, getSE = FALSE))
  st <- chpStat(mdl, 0.7, chpDmat(mdl, FALSE), FALSE)
  out <- rbind(out, c(case = case, supTS = st[1], expTS = st[2], n = mdl$n, sig2 = mdl$stdev^2, ssr_n = mean(mdl$resid^2)))
}
write.csv(out, "chp_ref_out.csv", row.names = FALSE)
print(out)
