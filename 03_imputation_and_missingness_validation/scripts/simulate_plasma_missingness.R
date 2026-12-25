# Generate a paired study-sized simulation from the empirical missing counts.
# This does not use subject-level plasma measurements.
simulate_plasma_missingness <- function(missing_counts, seed, n_complete = 276L) {
  n <- 398L
  p <- 376L
  n_driver <- 20L
  n_target <- 100L
  stopifnot(length(missing_counts) == n_target, all(missing_counts > 0L & missing_counts < n),
            n_complete >= n_driver, n_complete <= p - n_target)
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  batch <- rep(1:3, times = c(132L, 133L, 133L))
  ids <- sprintf("F%03d", seq_len(p))
  study_ids <- sprintf("Subject-%03d", seq_len(n))
  factors <- matrix(rnorm(n * n_driver), ncol = n_driver)
  effects <- matrix(rnorm(3L * p, sd = .08), nrow = 3L)
  loadings <- matrix(rnorm(n_driver * p, sd = .06), nrow = n_driver)
  intensity <- factors %*% loadings + matrix(rnorm(n * p, sd = .52), ncol = p) + effects[batch, ]
  intensity[, seq_len(n_driver)] <- factors + effects[batch, seq_len(n_driver)]
  target <- n_driver + seq_len(n_target)
  driver <- rep_len(seq_len(n_driver), n_target)
  for (k in seq_along(target)) intensity[, target[k]] <- intensity[, target[k]] + .50 * factors[, driver[k]]
  matrix_full <- 2 ^ sweep(intensity, 2L, runif(p, 10, 16), "+")
  dimnames(matrix_full) <- list(study_ids, ids)
  target_counts <- sort(missing_counts)
  mechanisms <- unlist(lapply(split(seq_len(n_target), ceiling(seq_len(n_target) / 3)),
                              function(i) sample(c("MCAR", "MAR", "MNAR"))[seq_along(i)]))
  # Keep all evaluated columns and their masks fixed across background variants.
  # Draw from the native amputation model conditional on the requested count.
  observed <- matrix_full
  trials <- integer(p)
  missing_rows <- rep("", p)
  true_label <- rep("NONE", p)
  true_label[target] <- mechanisms
  mar_driver <- rep("", p)
  mar_driver[target[mechanisms == "MAR"]] <- ids[driver[mechanisms == "MAR"]]
  for (k in seq_along(target)) {
    j <- target[k]
    m <- mechanisms[k]
    stage <- as.data.frame(log2(matrix_full[, c(driver[k], j)]))
    args <- list(data = stage, prop = target_counts[k] / n, patterns = c(1L, 0L),
                 freq = 1, mech = m, std = TRUE, cont = TRUE, bycases = TRUE,
                 type = if (m == "MNAR") "LEFT" else "RIGHT")
    if (m != "MCAR") args$weights <- if (m == "MAR") c(1, 0) else c(0, 1)
    accepted <- FALSE
    for (attempt in seq_len(5000L)) {
      mask <- is.na(do.call(mice::ampute, args)$amp[[2L]])
      if (sum(mask) == target_counts[k]) {
        accepted <- TRUE
        break
      }
    }
    if (!accepted) stop("No amputation matched the target count for ", ids[j])
    observed[mask, j] <- NA_real_
    trials[j] <- attempt
    missing_rows[j] <- paste(which(mask), collapse = ";")
  }
  # The added background masks are independent of the intensities.
  background <- sample(setdiff(seq_len(p), c(seq_len(n_driver), target)))
  n_background_missing <- p - n_target - n_complete
  # Generate the full ordered background plan before subsetting it.
  background_counts <- sample(missing_counts, size = length(background), replace = TRUE)
  for (k in seq_len(n_background_missing)) {
    j <- background[k]
    rows <- sort(sample.int(n, background_counts[k]))
    observed[rows, j] <- NA_real_
    missing_rows[j] <- paste(rows, collapse = ";")
    true_label[j] <- "MCAR"
  }
  list(observed = observed, truth = data.frame(
    feature = ids, true_label = true_label, is_target = seq_len(p) %in% target,
    missing_count = colSums(is.na(observed)), missing_rows = missing_rows,
    mar_driver = mar_driver,
    amputation_attempts = trials,
    stringsAsFactors = FALSE
  ))
}
