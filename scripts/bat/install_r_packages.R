# R packages for E3 (BAT input via ricu / YAIB-cohorts).
#   Rscript scripts/bat/install_r_packages.R
# Installs into your personal R library (created if missing), so no admin rights are needed,
# uses CRAN's Windows binaries (no Rtools), and installs the pinned ricu fork from its source
# archive (ricu is pure R, so this needs no compiler and no GitHub API).

lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(lib)) lib <- file.path(Sys.getenv("LOCALAPPDATA"), "R", "win-library",
                                   paste(R.version$major, sub("\\..*", "", R.version$minor), sep = "."))
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
cat("R", R.version.string, "\nInstalling into:", lib, "\n")

options(repos = c(CRAN = "https://cloud.r-project.org"))
pkgs <- c("argparser", "assertthat", "rlang", "data.table", "vctrs", "yaml", "arrow", "fst",
          "readr", "prt", "curl", "jsonlite", "tibble", "backports", "cli", "fansi", "openssl")
type <- if (.Platform$OS.type == "windows") "binary" else getOption("pkgType")
todo <- setdiff(pkgs, rownames(installed.packages(lib.loc = .libPaths())))
if (length(todo)) install.packages(todo, lib = lib, type = type)

ricu_sha <- "eab45173dec2fd01d1e0e1fba9a3b29e05665ea6"
url <- sprintf("https://github.com/prockenschaub/ricu-package/archive/%s.tar.gz", ricu_sha)
tgz <- file.path(tempdir(), "ricu.tar.gz")
download.file(url, tgz, mode = "wb", quiet = TRUE)
install.packages(tgz, lib = lib, repos = NULL, type = "source")

ok <- sapply(c(pkgs, "ricu"), requireNamespace, quietly = TRUE)
print(ok[!ok])
cat(if (all(ok)) "All packages load. ricu" else "MISSING packages above. ricu",
    if (ok[["ricu"]]) as.character(packageVersion("ricu")) else "not installed", "\n")
