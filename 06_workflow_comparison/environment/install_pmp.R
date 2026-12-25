# Usage: Rscript environment/install_pmp.R
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
stopifnot(length(script_arg) == 1L)
here <- dirname(normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE))
lib <- file.path(here, "Rlib")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))

options(repos = c(CRAN = "https://cloud.r-project.org"))
for (package in c("BiocManager", "digest", "data.table", "missForest", "ggplot2",
                  "matrixStats", "reshape2")) {
    if (!requireNamespace(package, quietly = TRUE)) install.packages(package, lib = lib)
}
for (package in c("impute", "pcaMethods", "SummarizedExperiment", "S4Vectors")) {
    if (!requireNamespace(package, quietly = TRUE)) {
        BiocManager::install(package, lib = lib, ask = FALSE, update = FALSE)
    }
}

commit <- "f46e77237b0706e3a6ece7264d7de665b1f98047"
archive <- tempfile(fileext = ".tar.gz")
download.file(paste0("https://codeload.github.com/bioc/pmp/tar.gz/", commit),
              archive, mode = "wb")
stopifnot(digest::digest(file = archive, algo = "sha256") ==
    "27048bd20dafccd49ca4e4e2dd739f15da77ce5811b5ed2608a290f98ac30751")
install.packages(archive, lib = lib, repos = NULL, type = "source")
unlink(archive)
stopifnot(as.character(packageVersion("pmp", lib.loc = lib)) == "1.26.0")
message("Installed pmp 1.26.0 from the pinned official source.")
