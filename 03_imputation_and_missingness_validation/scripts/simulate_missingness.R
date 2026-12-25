rng_version <- "4.5.2"
mice_version <- "3.19.0"
anchor_weights <- c(1, -.5, .75)

write_matrix <- function(x, path) {
  stopifnot(!is.null(rownames(x)), !is.null(colnames(x)))
  con <- gzfile(path, open = "wt", compression = 5L)
  on.exit(close(con))
  write.table(data.frame(Feature_ID = colnames(x), t(x), check.names = FALSE),
              con, sep = ",", quote = FALSE, row.names = FALSE, na = "")
}

read_matrix <- function(path) {
  d <- read.csv(path, row.names = 1L, check.names = FALSE)
  t(as.matrix(d))
}

write_metadata <- function(metadata, path) {
  write.csv(metadata, path, row.names = FALSE)
}

scenario_metadata <- function(n_subject) {
  sample_type <- c(rep("Sample", n_subject), rep("QC", 40L), rep("Blank", 20L))
  batch <- paste0("B", c(rep(1:4, each = n_subject / 4L), rep(1:4, each = 10L),
                         rep(1:4, each = 5L)))
  bio_group <- c(rep(c("A", "B"), n_subject / 2L), rep("QC", 40L), rep("Blank", 20L))
  names <- paste0(sample_type, sprintf("%04d", seq_along(sample_type)))
  injection_order <- integer(length(batch))
  for (id in unique(batch)) {
    within <- which(batch == id)
    qc <- within[sample_type[within] == "QC"]
    blanks <- within[sample_type[within] == "Blank"]
    subjects <- within[sample_type[within] == "Sample"]
    arranged <- if (length(qc)) {
      sort_keys <- c(seq_along(subjects), seq(5.5, by = 10, length.out = length(qc)),
                     seq(0.5, by = 20, length.out = length(blanks)))
      c(subjects, qc, blanks)[order(sort_keys)]
    } else subjects
    injection_order[arranged] <- seq_along(arranged) + sum(batch < id)
  }
  data.frame("Sample Name" = names, Batch = batch, "Sample Type" = sample_type,
             "Bio Group" = bio_group, "Inject Order" = injection_order,
             check.names = FALSE)
}

driver_columns <- function(j) {
  c((j - 21L) %% 20L, (j - 14L) %% 20L, (j - 8L) %% 20L) + 1L
}

generate_truth <- function(out, seed) {
  set.seed(seed)
  n_subject <- 400L
  n_feature <- 1000L
  n_driver <- 20L
  metadata <- scenario_metadata(n_subject)
  raw_factor <- matrix(rnorm(n_subject * n_driver), ncol = n_driver)
  factor <- .85 * raw_factor + .3 * rnorm(n_subject)
  peak_log <- matrix(rnorm(n_subject * n_feature, sd = .55), ncol = n_feature)
  peak_log[, seq_len(n_driver)] <- factor
  shifts <- numeric(n_feature)
  differential <- sample(21:n_feature, 140L)
  shifts[differential] <- sample(c(-.8, -.55, .55, .8), 140L, replace = TRUE)
  shifts[21:36] <- 3
  baseline <- runif(n_feature, 9.75, 17.5)
  for (j in 21:n_feature) {
    drivers <- driver_columns(j)
    baseline_strength <- runif(1, .25, .65)
    peak_log[, j] <- peak_log[, j] +
      baseline_strength * drop(factor[, drivers] %*% anchor_weights)
  }
  peak_log <- sweep(peak_log, 2, baseline, "+") +
    outer(ifelse(metadata[["Bio Group"]][seq_len(n_subject)] == "B", .5, -.5), shifts)
  residual <- matrix(rnorm(4L * n_feature, sd = .05), ncol = n_feature)
  raw_subject <- 2 ^ peak_log
  pooled <- log2(colMeans(raw_subject))
  pool_log <- sweep(matrix(rnorm(40L * n_feature, sd = .10), ncol = n_feature), 2,
                    pooled, "+")
  background_ratio <- runif(n_feature, .005, .03)
  background_ratio[37:44] <- .14
  blank_log <- sweep(matrix(rnorm(20L * n_feature, sd = .14), ncol = n_feature),
                     2, pooled + log2(background_ratio), "+")
  qc_stress <- 37:52
  pool_log[, qc_stress] <- pool_log[, qc_stress] - 2
  truth <- rbind(
    raw_subject * 2 ^ residual[rep(1:4, each = 100L), ],
    2 ^ (pool_log + residual[rep(1:4, each = 10L), ]),
    2 ^ (blank_log + residual[rep(1:4, each = 5L), ])
  )
  rownames(truth) <- metadata[["Sample Name"]]
  colnames(truth) <- sprintf("F%04d", seq_len(n_feature))
  write_matrix(truth, file.path(out, sprintf("truth_ampute_s%d.csv.gz", seed)))
  write_metadata(metadata, file.path(out, sprintf("metadata_ampute_s%d.csv", seed)))
  write.csv(data.frame(Feature_ID = colnames(truth), programmed_log2_effect = shifts),
            file.path(out, sprintf("feature_truth_ampute_s%d.csv", seed)), row.names = FALSE)
}

ampute_target <- function(x, target, mechanism, rate) {
  drivers <- driver_columns(target)
  input <- x[, c(drivers, target), drop = FALSE]
  if (rate <= 0) return(rep(FALSE, nrow(input)))
  if (rate >= 1) return(rep(TRUE, nrow(input)))
  weights <- switch(mechanism, MCAR = NULL, MAR = matrix(c(anchor_weights, 0), 1),
                    MNAR = matrix(c(0, 0, 0, 1), 1))
  amputated <- mice::ampute(
    as.data.frame(log2(input)), prop = rate, patterns = matrix(c(1, 1, 1, 0), 1),
    mech = mechanism, weights = weights, std = TRUE, cont = TRUE,
    type = if (mechanism == "MNAR") "LEFT" else "RIGHT", bycases = TRUE
  )$amp
  stopifnot(!anyNA(amputated[, seq_along(drivers)]))
  is.na(amputated[, ncol(input)])
}

qc_masking <- function(mask, x) {
  # A fixed QC stress common to all whole-Subject scenarios.
  # Each batch loses its two lowest pooled QC measurements at each listed peak.
  for (j in seq(53L, 149L, by = 4L)) {
    for (batch in 1:4) {
      ix <- 400L + (batch - 1L) * 10L + seq_len(10L)
      mask[ix[order(x[ix, j])[1:2]], j] <- TRUE
    }
  }
  mask
}

scenario_row <- function(id, mechanism, seed, mask_seed, matrix_rate, target_rate,
                         targets, x, mask, truth_path, metadata_path) {
  subject <- seq_len(400L)
  data.frame(scenario_id = id, family = "ampute", design_role = "whole_subject_matrix",
             mechanism = mechanism, generator_seed = seed, mask_seed = mask_seed,
             requested_subject_matrix_rate = matrix_rate,
             requested_subject_target_rate = target_rate,
             realized_subject_target_rate = mean(mask[subject, targets, drop = FALSE]),
             realized_subject_matrix_rate = mean(mask[subject, , drop = FALSE]),
             realized_qc_matrix_rate = mean(mask[401:440, , drop = FALSE]),
             n_subject = 400L, n_qc = 40L, n_blank = 20L,
             n_peaks = ncol(x), requested_target_peaks = length(targets),
             observed_complete_subject_peaks = sum(!colSums(mask[subject, , drop = FALSE])),
             truth_path = truth_path, mask_path = file.path("masks", paste0(id, ".csv.gz")),
             metadata_path = metadata_path)
}

save_scenario <- function(row, mask, out) {
  write_matrix(mask + 0L, file.path(out, row$mask_path))
  write.csv(row, file.path(out, "scenarios", paste0(row$scenario_id, ".csv")),
            row.names = FALSE, na = "")
  cat(row$scenario_id, sprintf("subject=%.4f target=%.4f\n",
                               row$realized_subject_matrix_rate,
                               row$realized_subject_target_rate))
}

whole_subject_scenarios <- function(out, seed, mechanism) {
  if (!requireNamespace("mice", quietly = TRUE)) stop("mice is required")
  if (as.character(packageVersion("mice")) != mice_version) {
    stop("Use published-mask environment mice ", mice_version)
  }
  truth_path <- sprintf("truth_ampute_s%d.csv.gz", seed)
  metadata_path <- sprintf("metadata_ampute_s%d.csv", seed)
  x <- read_matrix(file.path(out, truth_path))
  subject <- 1:400
  subject_x <- x[subject, , drop = FALSE]
  mechanism_offset <- match(mechanism, c("MCAR", "MAR", "MNAR")) * 10000L
  targets <- 21L:ncol(x)
  rate_grid <- c(.05, seq(.10, .70, by = .10))
  for (rate in rate_grid) {
    target_rate <- rate * ncol(x) / length(targets)
    stopifnot(target_rate > 0, target_rate < 1)
    mask_seed <- seed + mechanism_offset + round(rate * 100) * 100L
    mask <- matrix(FALSE, nrow(x), ncol(x), dimnames = dimnames(x))
    for (j in targets) {
      set.seed(mask_seed + 347L * j)
      mask[subject, j] <- ampute_target(subject_x, j, mechanism, target_rate)
    }
    stopifnot(!any(mask[subject, seq_len(20L)]))
    mask <- qc_masking(mask, x)
    id <- sprintf("whole_%s_p%02d_s%d", tolower(mechanism), round(100 * rate), seed)
    row <- scenario_row(id, mechanism, seed, mask_seed, rate, target_rate, targets,
                        x, mask, truth_path, metadata_path)
    save_scenario(row, mask, out)
  }
}


if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 1L) stop("Supply the generated panel directory.")
  RNGversion(rng_version)
  out <- args[1L]
  dir.create(file.path(out, "masks"), recursive = TRUE, showWarnings = FALSE)
  dir.create(file.path(out, "scenarios"), recursive = TRUE, showWarnings = FALSE)
  for (seed in c(1107L, 2911L)) {
    generate_truth(out, seed)
    for (mechanism in c("MCAR", "MAR", "MNAR")) whole_subject_scenarios(out, seed, mechanism)
  }
}
