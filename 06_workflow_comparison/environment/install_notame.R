# Rscript resolves the local library and the pinned archive beside this script.
environment_dir <- dirname(this.path::this.path())
stopifnot(getRversion() >= "4.5.0")
lib <- file.path(environment_dir, "Rlib")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(normalizePath(lib), .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"))
ensure <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg, lib = lib)
}
ensure("digest")
commit <- "d4e59e4937a1bac857e58ff2216b8186bc36d54b"
archive <- file.path(environment_dir, "notame-1.4.0.tar.gz")
if (!file.exists(archive)) {
  download.file(paste0("https://codeload.github.com/bioc/notame/tar.gz/", commit),
                archive, mode = "wb")
}
stopifnot(digest::digest(file = archive, algo = "sha256") ==
          "a1a4431209651d7b76e49d5c72d9b023ea43d01d37bc8964419c02ee303929b7")
version_ok <- function(pkg, version) {
  requireNamespace(pkg, quietly = TRUE) && as.character(packageVersion(pkg)) == version
}
if (!version_ok("notame", "1.4.0")) {
  ensure("BiocManager")
  ensure("remotes")
  options(repos = BiocManager::repositories(version = "3.22"))
  BiocManager::install(c("SummarizedExperiment", "BiocGenerics", "BiocParallel", "S4Vectors"),
                       lib = lib, version = "3.22", ask = FALSE, update = FALSE)
  remotes::install_local(archive, lib = lib, dependencies = NA, upgrade = "never",
                         build_vignettes = FALSE)
}
for (item in list(c("ranger", "0.18.0"), c("missForest", "1.6.1"))) {
  if (!version_ok(item[1], item[2])) {
    ensure("remotes")
    remotes::install_version(item[1], version = item[2], lib = lib, upgrade = "never")
  }
}
ensure("data.table")
ensure("jsonlite")
stopifnot(version_ok("notame", "1.4.0"), version_ok("missForest", "1.6.1"),
          version_ok("ranger", "0.18.0"))
message("Verified notame 1.4.0, missForest 1.6.1 and ranger 0.18.0")
