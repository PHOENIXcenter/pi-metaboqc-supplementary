# Usage: Rscript scripts/fit_notame_workflow.R DATASET SCENARIO
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
stopifnot(length(script_arg) == 1L)
script_path <- normalizePath(sub("^--file=", "", script_arg), winslash = "/", mustWork = TRUE)
section_dir <- dirname(dirname(script_path))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
dataset <- match.arg(args[1], c("demo", "waveica"))
scenario <- match.arg(args[2], c("base", paste0("seed", c(37, 123, 307, 601, 911))))
runtime_path <- file.path(section_dir, "environment", "workflow_runtime.R")
source(runtime_path)
runtime <- workflow_runtime(section_dir)
suppressPackageStartupMessages(library(notame))
jobs <- workflow_workers()
data.table::setDTthreads(jobs)
input_dir <- file.path(Sys.getenv("PIMQC_WORKFLOW_INPUTS", unset = file.path(section_dir, "outputs", "prepared_inputs")), dataset)
output_root <- Sys.getenv("PIMQC_WORKFLOW_OUTPUT", unset = file.path(section_dir, "outputs"))
out <- file.path(output_root, "workflows", dataset, "notame", scenario)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
status_file <- file.path(out, "status.json")
manifest_path <- file.path(input_dir, scenario, "manifest.json")
manifest <- jsonlite::read_json(manifest_path)
hash_file <- function(path) digest::digest(file = path, algo = "sha256")
input_paths <- c(matrix_sha256 = file.path(input_dir, scenario, "intensity.csv"),
                 metadata_sha256 = file.path(input_dir, "metadata.csv"))
folds_path <- file.path(input_dir, "folds.csv")
if (file.exists(folds_path) && !is.null(manifest$folds_sha256)) {
  input_paths["folds_sha256"] <- folds_path
}
if (scenario != "base") input_paths["mask_sha256"] <- file.path(input_dir, scenario, "mask.npz")
stopifnot(identical(manifest$dataset, dataset), identical(manifest$scenario, scenario))
for (key in names(input_paths)) stopifnot(identical(hash_file(input_paths[[key]]), manifest[[key]]))
model_seed <- 2024L
package_identity <- function(pkg) {
  dir <- find.package(pkg)
  relative <- sort(c(list.files(file.path(dir, "R"), pattern = "\\.(rdb|rdx)$"),
                     list.files(file.path(dir, "libs"), recursive = TRUE, pattern = "\\.(dll|so|dylib)$")))
  paths <- ifelse(grepl("\\.(rdb|rdx)$", relative), file.path("R", relative), file.path("libs", relative))
  list(version = as.character(packageVersion(pkg)),
       files = lapply(stats::setNames(paths, paths), function(path) hash_file(file.path(dir, path))))
}
fit_identity <- list(worker_sha256 = hash_file(script_path),
                     runtime_helper_sha256 = hash_file(runtime_path), runtime = runtime,
                     manifest_sha256 = hash_file(manifest_path), seed = model_seed, jobs = jobs,
                     R = R.version.string,
                     packages = lapply(c(notame = "notame", missForest = "missForest", ranger = "ranger"),
                                       package_identity))
# Compare the same JSON representation on the first and subsequent calls.
fit_identity <- jsonlite::fromJSON(jsonlite::toJSON(fit_identity, auto_unbox = TRUE, digits = 16),
                                   simplifyVector = FALSE)
outputs <- c("final.csv.gz", "final_linear.csv.gz", "corrected.csv.gz",
             "feature_flags.csv", "R_session.txt")
hash_outputs <- function() lapply(stats::setNames(outputs, outputs), function(name) hash_file(file.path(out, name)))
lock <- file.path(out, ".active")
if (!dir.create(lock, showWarnings = FALSE)) {
  pid_file <- file.path(lock, "pid")
  pid <- if (file.exists(pid_file)) suppressWarnings(as.integer(readLines(pid_file, n = 1L))) else integer()
  if (length(pid) != 1L || !is.finite(pid) || !requireNamespace("ps", quietly = TRUE) || ps::ps_pid_exists(pid)) {
    message("An active or unverified worker owns ", out)
    quit(status = 2)
  }
  # Only take over a lock when its recorded owner is confirmed dead on this host.
  stale <- file.path(out, paste0(".active.stale-", Sys.getpid()))
  if (!file.rename(lock, stale) || !dir.create(lock, showWarnings = FALSE)) {
    message("Another worker acquired ", out)
    quit(status = 2)
  }
  unlink(stale, recursive = TRUE)
}
writeLines(as.character(Sys.getpid()), file.path(lock, "pid"))
start <- proc.time()[["elapsed"]]
status <- list(dataset = dataset, arm = "notame", scenario = scenario,
               source_commit = "d4e59e4937a1bac857e58ff2216b8186bc36d54b",
               final_scale = "linear", corrected_scale = "linear",
               manifest = manifest, fit_identity = fit_identity,
               seed = model_seed, notame_version = as.character(packageVersion("notame")),
               missForest_version = as.character(packageVersion("missForest")),
               rf_backend = "ranger", preprocessing = "published single-mode project example",
               qc_fit = "global injection order; original correct_drift has no batch argument")
save_status <- function(state, step) {
  status$status <<- state
  status$step <<- step
  status$elapsed_seconds <<- unname(proc.time()[["elapsed"]] - start)
  temporary_status <- file.path(out, "status.json.tmp")
  jsonlite::write_json(status, temporary_status, pretty = TRUE,
                       auto_unbox = TRUE, digits = 16, na = "null")
  stopifnot(file.rename(temporary_status, status_file))
}
write_matrix <- function(mat, name) {
  tab <- data.table::as.data.table(mat, keep.rownames = "Metabolite")
  data.table::fwrite(tab, file.path(out, name), compress = "gzip", na = "", nThread = jobs)
}
analysis <- function() {
  if (file.exists(status_file) && all(file.exists(file.path(out, outputs)))) {
    previous <- jsonlite::read_json(status_file)
    if (identical(previous$status, "ok") && identical(previous$fit_identity, fit_identity) &&
        identical(previous$output_sha256, hash_outputs())) return(invisible(NULL))
  }
  save_status("running", "input")
  meta <- read.csv(file.path(input_dir, "metadata.csv"), check.names = FALSE)
  in_table <- data.table::fread(file.path(input_dir, scenario, "intensity.csv"),
                                data.table = FALSE, check.names = FALSE, nThread = jobs)
  feature_id <- as.character(in_table[[1]])
  x <- as.matrix(in_table[, -1L, drop = FALSE])
  rownames(x) <- feature_id
  source_sample_id <- meta[["Sample Name"]]
  stopifnot(identical(colnames(x), source_sample_id), !anyDuplicated(feature_id))
  input_blank_samples <- sum(meta[["Sample Type"]] == "Blank", na.rm = TRUE)
  sample_id <- meta[["Sample Name"]]
  info <- S4Vectors::DataFrame(Sample_ID = sample_id, Injection_order = meta[["Inject Order"]],
                    QC = factor(meta[["Sample Type"]]), Batch = factor(meta$Batch),
                    Group = factor(ifelse(meta[["Sample Type"]] %in% c("QC", "Blank"), "QC", meta[["Bio Group"]])),
                    row.names = sample_id)
  f_info <- S4Vectors::DataFrame(Feature_ID = feature_id, Flag = rep(NA_character_, nrow(x)),
                                 row.names = feature_id)
  obj <- SummarizedExperiment(assays = list(abundances = x), colData = info, rowData = f_info)
  obj <- mark_nas(obj, value = 0)
  save_status("running", "flag_contaminants")
  obj <- flag_contaminants(obj, blank_col = "QC", blank_label = "Blank",
                           blank_type = "mean", sample_type = "max", flag_thresh = 5)
  blank_contaminants <- sum(flag(obj) == "Contaminant", na.rm = TRUE)
  save_status("running", "flag_detection")
  obj <- flag_detection(obj, qc_limit = .70, group_limit = .50, group = "Group")
  # Contaminants have now been flagged using the native Blank-versus-study
  # comparison. Remove Blank injections before drift fitting and quality
  # metrics, which are defined on QC and study samples in this recipe.
  obj <- obj[, colData(obj)$QC != "Blank"]
  colData(obj) <- droplevels(colData(obj))
  meta <- meta[meta[["Sample Type"]] != "Blank", , drop = FALSE]
  x <- x[, meta[["Sample Name"]], drop = FALSE]
  sample_id <- meta[["Sample Name"]]
  save_status("running", "correct_drift")
  spline_backend <- workflow_spline_backend(min(jobs, nrow(obj)))
  BiocParallel::register(spline_backend)
  corrected <- correct_drift(obj)
  clean <- flag_quality(assess_quality(corrected))
  native_flags <- as.data.frame(rowData(clean))
  data.table::fwrite(native_flags, file.path(out, "feature_flags.csv"))
  # Preserve all correction-stage features, including explicit upstream identity
  # fallbacks. Common metrics can check DC_note rather than crediting passthroughs.
  write_matrix(assay(corrected), "corrected.csv.gz")
  dropped <- drop_qcs(clean)
  keep <- is.na(flag(dropped))
  status$n_input_features <<- nrow(x)
  status$n_input_blank_samples <<- input_blank_samples
  status$n_blank_samples_removed_after_native_filter <<- input_blank_samples
  status$n_blank_contaminants_flagged <<- blank_contaminants
  status$blank_handling <<- "notame::flag_contaminants, maximum Study / mean Blank >= 5, then remove Blank injections before drift fitting"
  status$n_qualified <<- sum(keep)
  status$n_actual <<- ncol(dropped)
  save_status("running", "impute_rf")
  set.seed(model_seed)
  if (anyNA(assay(dropped)[keep, , drop = FALSE])) {
    imputed <- impute_rf(dropped, num.threads = jobs)
  } else {
    imputed <- dropped
  }
  final <- assay(imputed)[keep, , drop = FALSE]
  stopifnot(nrow(final) == sum(keep), identical(colnames(final), sample_id[meta[["Sample Type"]] == "Sample"]))
  write_matrix(final, "final.csv.gz")
  write_matrix(final, "final_linear.csv.gz")
  status$final_missing <<- sum(!is.finite(final))
  status$final_linear_scale <<- "linear"
  status$final_linear_method <<- "native notame final matrix is already on the linear intensity scale"
  status$optional_unqualified_rf <<- "not requested: primary endpoint is the qualified matrix; flagged rows and original flags are preserved at correction stage"
  writeLines(capture.output(sessionInfo()), file.path(out, "R_session.txt"))
  status$output_sha256 <<- hash_outputs()
  save_status("ok", "complete")
}

rc <- tryCatch({analysis(); 0L}, error = function(e) {
  status$error <<- conditionMessage(e)
  save_status("failed", status$step)
  message(conditionMessage(e))
  1L
})
unlink(file.path(lock, "pid"))
unlink(lock, recursive = TRUE)
quit(status = rc)
