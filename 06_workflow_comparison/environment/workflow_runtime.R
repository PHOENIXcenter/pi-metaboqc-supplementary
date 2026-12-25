# Shared package resolution for Rscript identity checks and notame workers.
workflow_workers <- function() {
    raw <- Sys.getenv("PIMQC_WORKFLOW_JOBS", Sys.getenv("PIMQC_JOBS", "-1"))
    if (!grepl("^(-1|[1-9][0-9]*)$", raw)) stop("Worker count must be -1 or a positive integer.")
    available <- parallel::detectCores(logical = TRUE)
    if (is.na(available)) available <- 1L
    if (raw == "-1") return(available)
    min(as.integer(raw), available)
}

workflow_spline_backend <- function(workers) {
    if (workers == 1L) return(BiocParallel::SerialParam())
    # The installed notame library must be visible to the spawned R processes.
    Sys.setenv(R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
    BiocParallel::SnowParam(workers = workers, type = "SOCK", progressbar = FALSE)
}

workflow_runtime <- function(section_dir) {
    extras <- strsplit(Sys.getenv("PIMQC_R_LIBS"), .Platform$path.sep, fixed = TRUE)[[1L]]
    extras <- extras[nzchar(extras)]
    if (any(!dir.exists(extras))) stop("PIMQC_R_LIBS contains a missing library directory.")
    .libPaths(c(extras, file.path(section_dir, "environment", "Rlib"), .libPaths()))
    required <- c("notame", "missForest", "ranger", "BiocParallel", "jsonlite", "digest",
                  "data.table", "S4Vectors", "SummarizedExperiment")
    for (package in required) {
        if (!requireNamespace(package, quietly = TRUE)) {
            stop(paste("Install the workflow R package", package))
        }
    }
    pinned <- c(notame = "1.4.0", missForest = "1.6.1", ranger = "0.18.0")
    actual <- vapply(names(pinned), function(package) as.character(packageVersion(package)), character(1))
    if (!identical(actual, pinned)) stop("The registered notame protocol requires notame 1.4.0, missForest 1.6.1 and ranger 0.18.0.")
    packages <- sort(unique(c(required, loadedNamespaces())))
    list(R = R.version.string, platform = R.version$platform, declared_packages = required,
         packages = as.list(stats::setNames(vapply(packages, function(package) {
             as.character(packageVersion(package))
         }, character(1)), packages)))
}
