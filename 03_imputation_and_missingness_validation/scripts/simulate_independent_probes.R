# Reuse the published amputation engine and the existing positive-intensity generator.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Supply the generated independent-probe directory.")
script_arg <- commandArgs(trailingOnly = FALSE)
script_arg <- script_arg[startsWith(script_arg, "--file=")]
if (length(script_arg) != 1L) stop("Run this generator with Rscript simulate_independent_probes.R OUTPUT_DIR.")
script_path <- sub("^--file=", "", script_arg)
if (!file.exists(script_path)) script_path <- gsub("~+~", " ", script_path, fixed = TRUE)
script_path <- normalizePath(script_path, mustWork = TRUE)
generator <- file.path(dirname(script_path), "simulate_missingness.R")
out <- args[1L]
source(generator)
stopifnot(as.character(packageVersion("mice")) == mice_version)
RNGversion(rng_version)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
for (seed in c(4117L, 8123L)) {
  scratch <- tempfile(); dir.create(scratch); generate_truth(scratch, seed)
  x <- read_matrix(file.path(scratch, sprintf("truth_ampute_s%d.csv.gz", seed)))
  meta <- read.csv(file.path(scratch, sprintf("metadata_ampute_s%d.csv", seed)), check.names = FALSE)
  # The sampling frame is fixed by IDs, independently of intensities and performance.
  targets <- unique(round(seq(21L, 1000L, length.out = 100L)))
  features <- c(seq_len(20L), targets); ix <- 1:64
  x <- x[ix, , drop = FALSE]; meta <- meta[ix, ]
  prefix <- paste0("s", seed, "_")
  write_matrix(x[, features], file.path(out, paste0(prefix, "truth.csv.gz")))
  write_metadata(meta, file.path(out, paste0(prefix, "metadata.csv")))
  for (mech in c("MCAR", "MAR", "MNAR")) {
    draw <- function(rate, offset) {
      mask <- matrix(FALSE, nrow(x), length(features), dimnames = dimnames(x[,features]))
      for (j in seq_along(targets)) {
        set.seed(seed + match(mech, c("MCAR", "MAR", "MNAR"))*100000L + offset + 347L*targets[j])
        mask[,20L+j] <- ampute_target(x, targets[j], mech, rate * length(features) / length(targets))
      }
      mask
    }
    probe <- draw(.05, 0L)
    write_matrix(probe + 0L, file.path(out, paste0(prefix, mech, "_probe.csv.gz")))
    for (pct in c(10L, 20L, 50L)) {
      # Reuse the random stream across baseline rates, separate from the outer probe.
      native <- draw(pct/100, 500000L)
      write_matrix(native + 0L, file.path(out, paste0(prefix, mech, "_p", pct, ".csv.gz")))
    }
  }
  unlink(scratch, recursive=TRUE)
}
