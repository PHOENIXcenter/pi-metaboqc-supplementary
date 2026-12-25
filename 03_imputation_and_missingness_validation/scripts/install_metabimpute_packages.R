# Opt-in R environment setup for the original MetabImpute comparison.
# Run from chapter 03:
#   Rscript --vanilla scripts/install_metabimpute_packages.R .tmp/r_lib
# On Windows, source installs with native code may require Rtools for this R version.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Supply one dedicated destination library directory.")
if (as.character(getRversion()) != "4.5.2") {
  warning("The archived analysis used R 4.5.2. Record your R version in any rerun.")
}
dir.create(args[[1L]], recursive = TRUE, showWarnings = FALSE)
destination <- normalizePath(args[[1L]], winslash = "/", mustWork = TRUE)
.libPaths(c(destination, .libPaths()))
repos <- "https://cloud.r-project.org"
options(repos = c(CRAN = repos))

has_version <- function(package, expected) {
  desc <- suppressWarnings(utils::packageDescription(package))
  is.list(desc) && identical(desc$Version, expected) &&
    requireNamespace(package, quietly = TRUE)
}

# MetabImpute imports these Bioconductor packages and its CRAN imports include
# imputeLCMD. Their installation is independent of the R classifier itself.
bio_packages <- c("impute", "pcaMethods")
bio_missing <- bio_packages[!vapply(bio_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(bio_missing)) {
  if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager", lib = destination)
  BiocManager::install(bio_missing, lib = destination, ask = FALSE, update = FALSE)
}
cran_packages <- c("remotes", "abind", "doParallel", "e1071", "FNN", "foreach", "gamlss",
                   "ggplot2", "glmnet", "gmm", "gridExtra", "ICC", "imputeLCMD", "irr",
                   "ltm", "magrittr", "MASS", "Matrix", "matrixStats", "missForest",
                   "missRanger", "pls", "randomForest", "reshape2", "Rmisc", "rpart",
                   "tidyr", "vegan", "gtools")
cran_missing <- cran_packages[!vapply(cran_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(cran_missing)) install.packages(cran_missing, lib = destination)

# Do not use packageVersion here as it changes version hyphens into periods.
pins <- c(mice = "3.19.0", psych = "2.6.9", truncgof = "0.6-0", PEMM = "1.0")
for (package in names(pins)) {
  if (!has_version(package, pins[[package]])) {
    remotes::install_version(package, pins[[package]], lib = destination, upgrade = "never")
  }
}
# CRAN's nonpar is a different package and does not export cucconi.test.
# The publication-era Pepler nonpar 0.1-2 has identical Cucconi source code.
if (!has_version("nonpar", "0.1-3") || !"cucconi.test" %in% getNamespaceExports("nonpar")) {
  remotes::install_github("tpepler/nonpar@34f4ec29c8af11f0c13aa53a10f4636f3c3adef4",
                          lib = destination, dependencies = FALSE, upgrade = "never")
}
if (!has_version("MetabImpute", "0.1.0")) {
  remotes::install_github("BeanLabASU/MetabImpute@7c656be78b096b9015e7d762a9704b4948655cef",
                          lib = destination, dependencies = FALSE, upgrade = "never")
}
# Validate installed descriptions without reusing any namespaces activated
# earlier in this process. The separate parity script verifies executability.
pins <- c(pins, nonpar = "0.1-3", MetabImpute = "0.1.0")
for (package in names(pins)) {
  installed <- utils::packageDescription(package)$Version
  if (!identical(installed, pins[[package]])) {
    stop("Expected ", package, " ", pins[[package]], "; installed ", installed)
  }
  cat(package, installed, "\n")
}
cat("Append this library to R's search paths before the analysis: ", destination, "\n", sep = "")

