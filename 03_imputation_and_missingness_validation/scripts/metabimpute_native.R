# Run MetabImpute's original missingness classifier and record test diagnostics.
# Source this file in an embedded R session. MetabImpute's variableStatistics
# also fits GAMLSS intensity distributions, which are outside this comparison.
# Use its three exported missingness functions directly for the same classifier.
native_corr_p <- function() {
  fn <- psych::corr.p
  old <- quote(for (i in 1:ncol(r)) {
    for (j in 1:nrow(r)) {
      rownames(ci)[k] <- paste(cnR[i], rnR[j], sep = "-")
      k <- k + 1
    }
  })
  new <- quote(rownames(ci) <- paste(rep(cnR, each = nrow(r)),
                                    rep(rnR, times = ncol(r)), sep = "-"))
  hits <- 0L
  replace <- function(expr) {
    # Embedded R may keep parser source attributes on the quoted expression.
    # Compare the deparsed loop so that source attributes do not affect matching.
    if (is.call(expr) && identical(expr[[1]], as.name("for")) &&
        identical(deparse(expr), deparse(old))) {
      hits <<- hits + 1L
      return(new)
    }
    if (is.call(expr)) for (i in seq_along(expr)) expr[[i]] <- replace(expr[[i]])
    expr
  }
  body(fn) <- replace(body(fn))
  if (hits != 1L) stop("Unsupported psych::corr.p source. Use psych 2.6.9 or disable the row-name optimization.")
  fn
}

with_native_corr_p <- function(expr) {
  ns <- asNamespace("psych")
  original <- get("corr.p", ns)
  optimized <- native_corr_p()
  set_corr_p <- function(fn) {
    unlockBinding("corr.p", ns)
    on.exit(lockBinding("corr.p", ns))
    assign("corr.p", fn, envir = ns)
  }
  on.exit(set_corr_p(original))
  set_corr_p(optimized)
  force(expr)
}

native_metabimpute_classify <- function(observed, seed, fast_rownames = TRUE) {
  stopifnot(length(seed) == 1L, !is.na(seed), is.logical(fast_rownames),
            length(fast_rownames) == 1L, !is.na(fast_rownames),
            is.matrix(observed), is.numeric(observed), ncol(observed) > 1L,
            nrow(observed) > 3L, !is.null(colnames(observed)), !anyDuplicated(colnames(observed)),
            all(is.finite(observed[!is.na(observed)])))
  for (pkg in c("MetabImpute", "psych", "truncgof", "nonpar")) {
    if (!requireNamespace(pkg, quietly = TRUE)) stop("Missing R package ", pkg)
  }
  if (!"cucconi.test" %in% getNamespaceExports("nonpar")) {
    stop("Use Theo Pepler's nonpar 0.1-3 with cucconi.test(), as opposed to the unrelated CRAN package.")
  }
  # The original classifier resolves cucconi.test() through the search path.
  if (!"package:nonpar" %in% search()) suppressPackageStartupMessages(library(nonpar))
  if (!identical(get("cucconi.test", mode = "function"), nonpar::cucconi.test)) {
    stop("Unexpected cucconi.test() on the R search path")
  }
  silent <- function(expr) {
    invisible(capture.output(value <- suppressWarnings(force(expr))))
    value
  }
  # The native Cucconi permutation p-values consume R's RNG. Keep them
  # reproducible without changing the notebook's or caller's random stream.
  rng_kind <- RNGkind()
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) old_seed <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  on.exit({
    do.call(RNGkind, as.list(rng_kind))
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)
  pre_error <- ""
  prescreen <- tryCatch({
    expr <- quote(MetabImpute::detect.miss.MNAR.MAR(observed, alpha = 0.05,
                                                 correlation_method = "pearson"))
    silent(if (fast_rownames) with_native_corr_p(eval(expr)) else eval(expr))
  }, error = function(e) {
    pre_error <<- conditionMessage(e)
    NULL
  })
  if (is.null(prescreen) || !is.list(prescreen) ||
      !all(c("MissingVar", "MAR_MNAR", "ExcludedVar") %in% names(prescreen))) {
    if (!nzchar(pre_error)) pre_error <- "MetabImpute returned no correlation prescreen"
    prescreen <- NULL
  }
  feature <- colnames(observed)
  missing_fraction <- colMeans(is.na(observed))
  rounds <- round(missing_fraction, 2)
  candidates <- prescreen$MAR_MNAR
  ans <- lapply(c(KS = "kolmogorov", Cucconi = "cucconi"), function(method) {
    test_error <- pre_error
    stat <- list()
    record <- function(frame) {
      stat <<- mget(c("Pval", "Padj", "rm_MAR_MNAR"), envir = frame, inherits = FALSE,
                    ifnotfound = list(NULL, NULL, NULL))
    }
    # Preserve the installed function body, adding an exit recorder in a private copy.
    native <- MetabImpute::detect.MCAR.MNAR.MAR
    environment(native) <- list2env(list(record = record), parent = environment(native))
    body(native) <- bquote({ on.exit(record(environment()), add = TRUE); .(body(native)) })
    set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
    result <- if (!is.null(prescreen)) tryCatch({
      silent(native(observed, prescreen$MissingVar, candidates, gof_Method = method))
    }, error = function(e) {
      test_error <<- conditionMessage(e)
      NULL
    })
    label <- rep(NA_character_, length(feature))
    if (is.list(result) && length(result) == 6L) {
      label <- tryCatch({
        original_labels <- MetabImpute::detect_missingness_type(result)
        # A feature rounding to zero missingness may be both MCAR and NONE in
        # the package's index lists. The decoder can preallocate unused slots
        # after the last input column. Keep its in-range labels unchanged.
        if (length(original_labels) > length(feature)) {
          extra <- original_labels[seq.int(length(feature) + 1L, length(original_labels))]
          if (any(!is.na(extra) & nzchar(extra))) stop("Nonempty package labels beyond input columns")
        }
        original_labels <- head(original_labels, length(feature))
        if (length(original_labels) != length(feature) ||
            !all(original_labels %in% c("MCAR", "MAR", "MNAR", "EX", "NONE"))) {
          stop("MetabImpute returned missing or unknown labels")
        }
        original_labels
      }, error = function(e) {
        test_error <<- conditionMessage(e)
        label
      })
    } else if (!nzchar(test_error)) {
      test_error <- "MetabImpute returned no classification for this input"
    }

    tested <- setdiff(candidates, stat$rm_MAR_MNAR)
    p <- q <- rep(NA_real_, length(feature))
    raw <- unlist(stat$Pval, use.names = FALSE)
    adjusted <- unlist(stat$Padj, use.names = FALSE)
    # Match only on a completed call with a p-value for every tested feature.
    if (length(raw) || length(adjusted)) {
      if (length(raw) != length(tested) || length(adjusted) != length(tested)) {
        if (!nzchar(test_error)) stop("Original MetabImpute p-values do not match tested feature indices")
      } else {
        p[tested] <- raw
        q[tested] <- adjusted
      }
    }
    passed <- seq_along(feature) %in% candidates
    status <- rep("not_prescreened", length(feature))
    status[missing_fraction == 0] <- "no_subject_missingness"
    status[rounds >= .8] <- "excluded"
    status[passed] <- "gof_unavailable"
    status[passed & rounds >= .6] <- "high_missing_rule"
    status[passed & is.finite(p) & is.finite(q)] <- "gof_complete"
    status[missing_fraction > 0 & rounds == 0 & label %in% "NONE"] <- "rounded_complete"
    if (nzchar(test_error)) status[] <- "package_error"
    data.frame(feature, gof_method = method, predicted_label = label, test_status = status,
               prescreen_passed = passed, subject_missing_fraction = missing_fraction,
               rounded_subject_missing_fraction = rounds, p_value = p, p_bh = q, package_error = test_error)
  })
  result <- do.call(rbind, unname(ans))
  rownames(result) <- NULL
  result
}
