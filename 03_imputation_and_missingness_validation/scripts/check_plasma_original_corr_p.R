# Verify the moderated-run checkpoint records against unmodified psych::corr.p.
# Run from chapter 03 with its R library in R_LIBS_USER:
# Rscript --vanilla scripts/check_plasma_original_corr_p.R RUN_DIRECTORY OUTPUT_CSV
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || !dir.exists(args[1L])) {
  stop("Supply the plasma missingness output directory and a fresh verification CSV.")
}
destination <- args[2L]
if (file.exists(destination)) stop("The verification CSV already exists.")
source("scripts/simulate_plasma_missingness.R")
source("scripts/metabimpute_native.R")
counts <- read.csv("inputs/three_batch_subject_missing_counts.csv")$n_missing
checkpoints <- list.files(file.path(args[1L], "scenarios"),
                          pattern = "^seed_[0-9]+_complete_[0-9]+[.]csv$", full.names = TRUE)
if (!length(checkpoints)) stop("No plasma scenario checkpoints were found.")
records <- list()
for (path in checkpoints) {
  fixture <- read.csv(path)
  seed <- unique(fixture$seed)
  n_complete <- unique(fixture$n_complete)
  test_seed <- unique(fixture$test_seed)
  stopifnot(length(seed) == 1L, length(n_complete) == 1L, length(test_seed) == 1L)
  sim <- simulate_plasma_missingness(counts, seed, n_complete)
  timing <- system.time(exact <- native_metabimpute_classify(sim$observed, test_seed, FALSE))
  stopifnot(identical(fixture$feature, exact$feature),
            identical(fixture$gof_method, exact$gof_method),
            identical(fixture$predicted_label, exact$predicted_label),
            identical(fixture$test_status, exact$test_status),
            identical(tolower(fixture$prescreen_passed), tolower(as.character(exact$prescreen_passed))),
            isTRUE(all.equal(fixture$p_value, exact$p_value, tolerance = 1e-15)),
            isTRUE(all.equal(fixture$p_bh, exact$p_bh, tolerance = 1e-15)),
            isTRUE(all.equal(fixture$subject_missing_fraction, exact$subject_missing_fraction,
                             tolerance = 1e-15)),
            identical(as.integer(fixture$missing_count),
                      rep(as.integer(sim$truth$missing_count), 2L)),
            all(exact$package_error == ""))
  records[[length(records) + 1L]] <- data.frame(seed = seed, n_complete = n_complete,
      runtime_sec = timing[["elapsed"]], method_feature_checks = nrow(exact), all_equal = TRUE)
  cat("Original-package parity verified", basename(path), "in", timing[["elapsed"]], "seconds\n")
}
write.csv(do.call(rbind, records), destination, row.names = FALSE)
