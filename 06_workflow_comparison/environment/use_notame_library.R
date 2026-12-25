# Source this helper, then pass the workflow section's location explicitly.
use_notame_library <- function(section) {
    notame_library <- file.path(section, "environment", "Rlib")
    if (dir.exists(notame_library)) {
        .libPaths(c(notame_library, .libPaths()))
    }
}
