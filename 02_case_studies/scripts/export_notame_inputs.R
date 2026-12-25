# Read the notame example with the same conversion for rpy2 and Rscript.
script_dir <- dirname(this.path::this.path())
repo_root <- dirname(dirname(script_dir))

read_notame_tables <- function(input_dir, filename) {
  path <- file.path(input_dir, filename)
  objects <- new.env(parent = emptyenv())
  names <- load(path, envir = objects)
  if (!length(names)) stop("RDA contains no objects")
  dataset <- objects[[names[[1L]]]]

  if (inherits(dataset, "SummarizedExperiment")) {
    raw <- SummarizedExperiment::assay(dataset)
    meta <- as.data.frame(SummarizedExperiment::colData(dataset))
  } else {
    raw <- Biobase::exprs(dataset)
    meta <- as.data.frame(Biobase::pData(dataset))
  }
  stopifnot(identical(colnames(raw), rownames(meta)))
  sample_names <- gsub("_", " ", rownames(meta), fixed = TRUE)
  classify <- function(name) {
    lower <- tolower(name)
    if (grepl("batch", lower)) return("Batch")
    if (grepl("order", lower)) return("Inject Order")
    if (grepl("group", lower)) return("Bio Group")
    if (grepl("qc|type", lower) || lower == "class") return("Sample Type")
    name
  }
  colnames(meta) <- vapply(colnames(meta), classify, character(1))
  meta[["Sample Name"]] <- sample_names
  columns <- c("Sample Name", "Inject Order", "Bio Group", "Sample Type", "Batch")
  meta <- meta[intersect(columns, colnames(meta))]

  if ("Sample Type" %in% colnames(meta)) {
    roles <- as.character(meta[["Sample Type"]])
    role_map <- c(subject = "Sample", "true sample" = "Sample", sample = "Sample", qc = "QC", blank = "Blank")
    matched <- tolower(roles) %in% names(role_map)
    roles[matched] <- unname(role_map[tolower(roles[matched])])
    meta[["Sample Type"]] <- roles
  }
  if ("Batch" %in% colnames(meta)) {
    batch <- as.character(meta[["Batch"]])
    present <- !is.na(batch)
    batch[present] <- paste0("Batch-", gsub("Batch[-_[:space:]]?", "", batch[present], ignore.case = TRUE))
    meta[["Batch"]] <- batch
  }
  if ("Bio Group" %in% colnames(meta)) {
    group <- as.character(meta[["Bio Group"]])
    group[!is.na(group) & tolower(group) == "qc"] <- "Invalid"
    meta[["Bio Group"]] <- group
  }
  raw[!is.na(raw) & raw == 0] <- NA_real_
  colnames(raw) <- sample_names
  feature_names <- gsub("_", " ", rownames(raw), fixed = TRUE)
  intensity <- data.frame(Metabolite = feature_names, raw, check.names = FALSE, row.names = NULL)
  rownames(meta) <- NULL
  list(intensity = intensity, meta = meta)
}

if (sys.nframe() == 0L) {
  # Make relative environment overrides resolve identically to the Python reader.
  setwd(repo_root)
  raw_root <- Sys.getenv("PIMQC_CASE_RAW", unset = "")
  output_root <- Sys.getenv("PIMQC_CASE_OUTPUT", unset = "")
  if (!nzchar(raw_root)) raw_root <- file.path("data", "raw")
  if (!nzchar(output_root)) output_root <- file.path("data", "processed")
  tables <- read_notame_tables(file.path(raw_root, "notame"), "toy_notame_set.rda")
  destination <- file.path(output_root, "notame")
  dir.create(destination, recursive = TRUE, showWarnings = FALSE)
  readr::write_csv(tables$meta, file.path(destination, "project_meta.csv"), na = "")
  readr::write_csv(tables$intensity, file.path(destination, "project_intensity.csv"), na = "")
  config_dir <- file.path(script_dir, "..", "inputs", "configs", "notame")
  # Preserve the study's TOML layout, including the optional advanced file.
  configs <- list.files(config_dir, pattern = "\\.toml$", recursive = TRUE)
  if (!"pipeline_parameters.toml" %in% configs) stop("Missing notame primary configuration")
  for (name in configs) {
    dir.create(dirname(file.path(destination, name)), recursive = TRUE, showWarnings = FALSE)
    if (!file.copy(file.path(config_dir, name), file.path(destination, name), overwrite = TRUE)) {
      stop(paste("Could not copy study configuration", name))
    }
  }
}
