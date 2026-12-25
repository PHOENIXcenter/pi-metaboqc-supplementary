# Run from chapter 03 after specifying the diagnostic R library in R_LIBS_USER.
# Rscript --vanilla scripts/check_metabimpute_native.R
source(file.path("scripts", "metabimpute_native.R"))
original <- psych::corr.p
fast <- native_corr_p()
set.seed(648L)
x <- matrix(rnorm(100L * 50L), ncol = 50L, dimnames = list(NULL, as.character(1:50)))
y <- cbind(x[, 1:30], NA)
colnames(y) <- as.character(seq_len(ncol(y)))
correlations <- list(cor(x), cor(x, y), cor(y[, c(1, 31)], x), cor(x, x[, 2, drop = FALSE]))
for (coefficients in correlations) {
  a <- original(coefficients, 100L, adjust = "fdr", alpha = .05)
  b <- fast(coefficients, 100L, adjust = "fdr", alpha = .05)
  a$Call <- b$Call <- NULL
  stopifnot(identical(a, b))
}
cat("Original and optimized corr.p outputs match, ignoring call metadata.\n")

# A small fixture with complete drivers, genuine test candidates, and the
# two high-missingness package rules. Original package calls are the oracle.
set.seed(920L)
n <- 96L
fixture <- matrix(exp(rnorm(n * 16L, mean = 5)), ncol = 16L,
                  dimnames = list(NULL, sprintf("Feature-%02d", seq_len(16L))))
row_order <- order(fixture[, 1L])
for (j in 3:14) fixture[row_order[seq_len(j + 12L)], j] <- NA_real_
fixture[row_order[seq_len(65L)], 15L] <- NA_real_
fixture[row_order[seq_len(80L)], 16L] <- NA_real_

quiet <- function(expr) {
  invisible(capture.output(value <- suppressWarnings(force(expr))))
  value
}
for (seed in c(123L, 456L)) {
  exact <- native_metabimpute_classify(fixture, seed, fast_rownames = FALSE)
  wrapped <- native_metabimpute_classify(fixture, seed, fast_rownames = TRUE)
  stopifnot(identical(exact, wrapped), identical(original, psych::corr.p),
            all(c("gof_complete", "high_missing_rule", "excluded") %in% wrapped$test_status),
            all(wrapped$package_error == ""))
  p <- quiet(MetabImpute::detect.miss.MNAR.MAR(fixture, alpha = .05,
                                             correlation_method = "pearson"))
  for (method in c("kolmogorov", "cucconi")) {
    set.seed(seed)
    oracle <- quiet(MetabImpute::detect.MCAR.MNAR.MAR(fixture, p$MissingVar,
                                                    p$MAR_MNAR, gof_Method = method))
    part <- wrapped[wrapped$gof_method == method, ]
    tested <- part$test_status == "gof_complete"
    stopifnot(identical(part$feature, colnames(fixture)),
              identical(part$predicted_label, MetabImpute::detect_missingness_type(oracle)),
              isTRUE(all.equal(p.adjust(part$p_value[tested], method = "BH"), part$p_bh[tested])),
              identical(part$predicted_label[tested], ifelse(part$p_bh[tested] <= .05, "MAR", "MNAR")),
              all(is.na(part$p_value[!tested])), all(is.na(part$p_bh[!tested])))
  }
}
cat("Audit wrapper preserves direct MetabImpute labels and BH decisions at both seeds.\n")

# Verify an externally configured random stream is neither used nor changed.
set.seed(1L, kind = "L'Ecuyer-CMRG")
external_rng_kind <- RNGkind()
external_rng_state <- .Random.seed
same_seed <- native_metabimpute_classify(fixture, 456L)
stopifnot(identical(same_seed, wrapped), identical(RNGkind(), external_rng_kind),
          identical(.Random.seed, external_rng_state))

complete <- fixture[, 1:2, drop = FALSE]
no_prescreen <- native_metabimpute_classify(complete, 123L)
stopifnot(all(no_prescreen$test_status == "package_error"),
          all(is.na(no_prescreen$predicted_label)),
          all(nzchar(no_prescreen$package_error)))
cat("Native no-result cases are recorded without generating fallback labels.\n")

# Optional full-size parity check against the exported scenario checkpoints.
# Supply the path to native_plasma_missingness/scenarios to check all 15 matrices.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1L) stop("Supply at most one scenario checkpoint directory.")
if (length(args) == 1L) {
  source(file.path("scripts", "simulate_plasma_missingness.R"))
  counts <- read.csv(file.path("inputs", "three_batch_subject_missing_counts.csv"))$n_missing
  for (seed in c(1107L, 2441L, 3719L, 5023L, 6481L)) {
    for (n_complete in c(276L, 188L, 75L)) {
      scenario <- sprintf("seed_%s_complete_%s.csv", seed, n_complete)
      saved <- read.csv(file.path(args[[1L]], scenario))
      sim <- simulate_plasma_missingness(counts, seed, n_complete)
      exact <- native_metabimpute_classify(sim$observed, seed + 100000L, fast_rownames = FALSE)
      stopifnot(
        identical(saved$feature, exact$feature),
        identical(saved$gof_method, exact$gof_method),
        identical(saved$predicted_label, exact$predicted_label),
        identical(saved$test_status, exact$test_status),
        identical(tolower(saved$prescreen_passed), tolower(as.character(exact$prescreen_passed))),
        isTRUE(all.equal(saved$p_value, exact$p_value, tolerance = 1e-15)),
        isTRUE(all.equal(saved$p_bh, exact$p_bh, tolerance = 1e-15)),
        isTRUE(all.equal(saved$subject_missing_fraction, exact$subject_missing_fraction, tolerance = 1e-15)),
        all(exact$package_error == ""),
        identical(psych::corr.p, original)
      )
      cat("Verified unmodified original-package parity against", scenario, "\n")
    }
  }
}
