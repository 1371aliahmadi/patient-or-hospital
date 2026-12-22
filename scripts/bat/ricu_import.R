# Import MIMIC-IV 3.1 and eICU 2.0 into ricu's format (analysis plan, section 6d: BAT input).
#
#   Rscript scripts/bat/ricu_import.R test   # one small table per database, then a concept check
#   Rscript scripts/bat/ricu_import.R full   # everything (several hours; resumes, skips done tables)
#
# RICU_DATA_PATH must hold miiv/ (junctions hosp, icu -> the raw folders) and eicu/ (hard links to
# the raw .csv.gz files). ricu writes its .fst files next to them; the raw CSVs are never changed or
# deleted (cleanup = FALSE). Prints counts only, never patient rows.

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args)) args[[1]] else "test"
stopifnot(mode %in% c("test", "full"))
if (Sys.getenv("RICU_DATA_PATH") == "") Sys.setenv(RICU_DATA_PATH = "C:/EHR-data/ricu")
suppressPackageStartupMessages(library(ricu))
root <- Sys.getenv("RICU_DATA_PATH")
cat("ricu", as.character(packageVersion("ricu")), "| data path", root, "\n")

for (src in c("eicu", "miiv")) {
  dir <- file.path(root, src)
  if (mode == "test") {
    tbls <- if (src == "miiv") c("patients", "icustays", "admissions") else c("patient", "hospital")
    import_src(src, data_dir = dir, tables = tbls, cleanup = FALSE)
  } else {
    import_src(src, data_dir = dir, cleanup = FALSE)
  }
}

# Sanity check on what was imported: counts only.
attach_src(c("eicu", "miiv"), assign_env = globalenv())
for (src in c("eicu", "miiv")) {
  st <- stay_windows(src)
  cat(src, ": ICU stays", nrow(st), "\n")
  if (mode == "full") {
    for (cn in c("hr", "lact", "crea", "po2")) {
      x <- load_concepts(cn, src, verbose = FALSE)
      cat(sprintf("  %-5s stays with any value: %d, values: %d\n", cn, length(unique(x[[id_vars(x)]])), nrow(x)))
    }
  }
}
