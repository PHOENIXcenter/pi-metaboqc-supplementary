# Apply the pmp 1.26.0 signal-correction vignette to the shared peak matrix.
fit_pmp <- function(intensity_path, metadata_path, out) {
    warnings <- character()
    result <- withCallingHandlers(
        fit_pmp_stages(intensity_path, metadata_path, out),
        warning = function(warning) {
            warnings <<- c(warnings, conditionMessage(warning))
            invokeRestart("muffleWarning")
        }
    )
    c(result, list(warnings = unique(warnings)))
}

fit_pmp_stages <- function(intensity_path, metadata_path, out) {
    metadata <- data.table::fread(metadata_path, data.table = FALSE)
    table <- data.table::fread(intensity_path, data.table = FALSE)
    x <- as.matrix(table[, -1L, drop = FALSE])
    rownames(x) <- table[[1L]]
    stopifnot(identical(colnames(x), metadata[["Sample Name"]]),
              !anyDuplicated(rownames(x)), !anyDuplicated(colnames(x)))
    n_input_features <- nrow(x)
    classes <- metadata[["Sample Type"]]
    input_blank_samples <- sum(classes == "Blank", na.rm = TRUE)
    batch <- as.character(metadata[["Batch"]])
    order <- metadata[["Inject Order"]]
    stopifnot(all(classes %in% c("Blank", "QC", "Sample")), all(is.finite(order)),
              !anyNA(batch), any(classes == "Blank"), any(classes == "Sample"), any(classes == "QC"),
              all(is.na(x) | (is.finite(x) & x > 0)))

    write_matrix <- function(mat, name) {
        table <- data.table::as.data.table(mat, keep.rownames = "Metabolite")
        data.table::fwrite(table, file.path(out, name), compress = "gzip", na = "")
    }
    experiment <- SummarizedExperiment::SummarizedExperiment(assays = list(x))
    blank_filtered <- pmp::filter_peaks_by_blank(
        experiment, fold_change = 5, classes = classes, blank_label = "Blank", qc_label = "QC",
        remove_samples = TRUE, remove_peaks = TRUE, fraction_in_blank = 0
    )
    blank_flags <- as.data.frame(SummarizedExperiment::rowData(blank_filtered))
    keep_samples <- classes != "Blank"
    x <- x[, keep_samples, drop = FALSE]
    classes <- classes[keep_samples]
    batch <- batch[keep_samples]
    order <- order[keep_samples]
    filtered <- pmp::filter_peaks_by_fraction(
        blank_filtered, min_frac = 0.8, classes = classes, method = "QC", qc_label = "QC"
    )
    if (!nrow(filtered)) stop("No features met the pmp vignette's 80% QC detection threshold.")
    corrected <- pmp::QCRSC(
        filtered, order = order, batch = batch, classes = classes,
        spar = 0, log = TRUE, minQC = 5L, qc_label = "QC",
        spar_lim = c(-1.5, 1.5)
    )
    corrected_matrix <- SummarizedExperiment::assay(corrected)
    if (!identical(dimnames(corrected_matrix), dimnames(SummarizedExperiment::assay(filtered)))) {
        stop("pmp QCRSC changed the filtered feature or sample identities.")
    }
    write_matrix(corrected_matrix, "corrected.csv.gz")

    # Preserve coverage loss from native QCRSC. KNN cannot use a feature
    # with no remaining observations, so exclude only those rows downstream.
    usable <- rowSums(is.finite(corrected_matrix)) > 0L
    if (!any(usable)) stop("No pmp QCRSC feature has finite output.")
    qc_flags <- data.frame(
        Metabolite = rownames(x),
        qc_detection_fraction = rowMeans(!is.na(x[, classes == "QC", drop = FALSE])),
        passed_qc_detection = rownames(x) %in% rownames(corrected_matrix),
        any_finite_corrected = rownames(x) %in% rownames(corrected_matrix)[usable]
    )
    blank_flags$Metabolite <- rownames(blank_flags)
    flags <- merge(blank_flags, qc_flags, by = "Metabolite", all = TRUE, sort = FALSE)
    flags$blank_flags[!flags$Metabolite %in% rownames(blank_filtered)] <- 0L
    data.table::fwrite(flags, file.path(out, "feature_flags.csv"))
    normalized <- pmp::pqn_normalisation(
        corrected[usable, , drop = FALSE], classes = classes, qc_label = "QC"
    )
    write_matrix(SummarizedExperiment::assay(normalized), "normalized.csv.gz")
    mean_imputed_rows <- rowMeans(is.na(SummarizedExperiment::assay(normalized))) > 0.5
    imputed <- pmp::mv_imputation(
        normalized, method = "KNN", k = 5L, rowmax = 0.5, colmax = 0.5,
        maxp = NULL, check_df = FALSE
    )
    write_matrix(SummarizedExperiment::assay(imputed), "imputed.csv.gz")
    transformed <- pmp::glog_transformation(imputed, classes = classes, qc_label = "QC")
    transformed_matrix <- SummarizedExperiment::assay(transformed)
    final <- transformed_matrix[, classes == "Sample", drop = FALSE]
    stopifnot(identical(colnames(final), colnames(x)[classes == "Sample"]),
              identical(rownames(final), rownames(corrected_matrix)[usable]))
    write_matrix(final, "final.csv.gz")

    glog <- S4Vectors::metadata(transformed)$processing_history$glog_transformation
    lambda <- if (isTRUE(glog$error_flag)) 5.0278e-9 else as.numeric(glog$lambda_opt)
    imputed_matrix <- SummarizedExperiment::assay(imputed)
    offset <- min(imputed_matrix[, classes == "QC", drop = FALSE], na.rm = TRUE)
    shifted <- imputed_matrix - offset
    scale_factor <- if (isTRUE(glog$error_flag)) 1 / mean(colSums(shifted, na.rm = TRUE)) else 1
    final_linear <- 0.5 * (exp(final) - lambda * exp(-final)) / scale_factor + offset
    expected_linear <- imputed_matrix[, classes == "Sample", drop = FALSE]
    finite <- is.finite(expected_linear)
    if (any(finite) && !isTRUE(all.equal(final_linear[finite], expected_linear[finite], tolerance = 1e-7))) {
        stop("Inverse generalized-log output does not reconstruct the pmp pre-glog matrix.")
    }
    write_matrix(final_linear, "final_linear.csv.gz")

    writeLines(capture.output(sessionInfo()), file.path(out, "R_session.txt"))
    list(n_input_features = n_input_features, n_input_blank_samples = input_blank_samples,
         n_blank_samples_removed_by_native_filter = input_blank_samples,
         blank_filter = "pmp::filter_peaks_by_blank; median QC / median Blank >= 5; fraction_in_blank = 0",
         n_blank_features_removed = n_input_features - nrow(blank_filtered),
         n_detected_features = nrow(filtered),
         n_qualified = nrow(final), n_actual = ncol(final),
         n_removed_all_missing_after_correction = sum(!usable),
         n_knn_rows_above_rowmax = sum(mean_imputed_rows),
         final_missing = sum(!is.finite(final)),
         final_linear_scale = "linear",
         final_linear_method = "inverse pmp generalized log reconstructed against pre-glog imputed Study values",
         final_linear_samples = colnames(final_linear),
         glog_lambda = glog$lambda_opt, glog_rescaled = glog$error_flag)
}

# Independent correction diagnostic. Refit both native feature filters and
# QCRSC with held-out injections masked before any data-dependent operation.
# Keep their order coordinates so QCRSC supplies the corresponding QC_fit.
fit_pmp_holdout <- function(intensity_path, metadata_path, fold_path, out) {
    metadata <- data.table::fread(metadata_path, data.table = FALSE)
    input <- data.table::fread(intensity_path, data.table = FALSE)
    x <- as.matrix(input[, -1L, drop = FALSE])
    rownames(x) <- as.character(input[[1L]])
    roles <- metadata[["Sample Type"]]
    batch <- as.character(metadata[["Batch"]])
    order <- metadata[["Inject Order"]]
    folds <- data.table::fread(fold_path, data.table = FALSE)
    stopifnot(identical(colnames(x), metadata[["Sample Name"]]),
              !anyDuplicated(folds$sample_id), setequal(folds$sample_id, colnames(x)))
    ids <- folds$fold_id[match(colnames(x), folds$sample_id)]
    stopifnot(!anyNA(ids), all(ids[roles != "QC"] == -1L))
    active <- roles != "Blank"
    assigned <- ids >= 0L
    oof <- x[, assigned, drop = FALSE]
    oof[,] <- NA_real_
    audit <- list()
    anchors <- list()
    for (fold in sort(unique(ids[assigned]))) {
        held <- ids == fold
        training <- roles == "QC" & !held
        fold_roles <- roles
        fold_roles[held] <- "Held-out"
        masked <- x
        masked[, held] <- NA_real_
        blank_filtered <- pmp::filter_peaks_by_blank(
            SummarizedExperiment::SummarizedExperiment(assays = list(masked)),
            fold_change = 5, classes = fold_roles, blank_label = "Blank", qc_label = "QC",
            remove_samples = TRUE, remove_peaks = TRUE, fraction_in_blank = 0
        )
        filtered <- if (nrow(blank_filtered)) pmp::filter_peaks_by_fraction(
            blank_filtered, min_frac = 0.8, classes = fold_roles[active],
            method = "QC", qc_label = "QC"
        ) else blank_filtered
        features <- rownames(filtered)
        if (length(features) && any(training)) {
            m <- SummarizedExperiment::assay(filtered)
            stopifnot(identical(colnames(m), colnames(x)[active]), all(is.na(m[, held[active]])))
            result <- pmp::QCRSC(
                filtered, order = order[active], batch = batch[active],
                classes = fold_roles[active], spar = 0, log = TRUE, minQC = 5L,
                qc_label = "QC", spar_lim = c(-1.5, 1.5)
            )
            fit <- S4Vectors::metadata(result)$processing_history$QCRSC$QC_fit
            stopifnot(identical(dim(fit), dim(m)))
            # QC_fit is the unscaled baseline. The native denominator divides
            # this by the global median of Study and training-QC intensities.
            anchor <- matrixStats::rowMedians(m, na.rm = TRUE)
            denominator <- fit / anchor
            check <- m / denominator
            check[check <= 0] <- NA_real_
            stopifnot(isTRUE(all.equal(check, SummarizedExperiment::assay(result),
                                       check.attributes = FALSE)))
            prediction <- x[features, held, drop = FALSE] / denominator[, held[active], drop = FALSE]
            prediction[!is.finite(prediction) | prediction <= 0] <- NA_real_
            oof[features, colnames(x)[held]] <- prediction
            anchors[[length(anchors) + 1L]] <- data.frame(
                fold_id = fold, feature_id = features, training_anchor = anchor
            )
        }
        for (b in unique(batch[held])) {
            target <- held & batch == b
            train <- training & batch == b
            # Never let uncorrected or unsupported values pass as predictions.
            counts <- rowSums(is.finite(x[, train, drop = FALSE]))
            oof[counts < 5L, colnames(x)[target]] <- NA_real_
            audit[[length(audit) + 1L]] <- data.frame(
                fold_id = fold, batch = b, training_qcs = sum(train), held_out_qcs = sum(target),
                fold_blank_features = nrow(blank_filtered), fold_detected_features = length(features),
                features_with_minQC = sum(counts[features] >= 5L),
                raw_observed_qc_cells = sum(is.finite(x[, target, drop = FALSE])),
                predicted_qc_cells = sum(is.finite(oof[, colnames(x)[target], drop = FALSE]))
            )
        }
    }
    if (!length(audit) || !any(is.finite(oof))) return(FALSE)
    data.table::fwrite(data.table::as.data.table(oof, keep.rownames = "Metabolite"),
                       file.path(out, "pmp_holdout_oof_qc.csv.gz"), compress = "gzip", na = "")
    data.table::fwrite(do.call(rbind, audit), file.path(out, "pmp_holdout_folds.csv"))
    data.table::fwrite(do.call(rbind, anchors), file.path(out, "pmp_holdout_anchors.csv"))
    TRUE
}
