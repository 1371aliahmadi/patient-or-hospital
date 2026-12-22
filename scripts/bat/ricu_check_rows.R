# Rows ricu stored per table (from its .fst files), to compare with the rows in the raw CSVs.
#   Rscript scripts/bat/ricu_check_rows.R
# Prints table names and row counts only.
if (Sys.getenv("RICU_DATA_PATH") == "") Sys.setenv(RICU_DATA_PATH = "C:/EHR-data/ricu")
root <- normalizePath(Sys.getenv("RICU_DATA_PATH"), winslash = "/")
for (src in c("miiv", "eicu")) {
  dir <- file.path(root, src)
  files <- list.files(dir, pattern = "\\.fst$", recursive = TRUE)  # relative: "chartevents/1.fst", "patients.fst"
  tbl <- sub("(/[0-9]+)?\\.fst$", "", files)
  n <- vapply(file.path(dir, files), function(f) as.numeric(fst::metadata_fst(f)$nrOfRows), numeric(1))
  out <- tapply(n, tbl, sum)
  for (t in names(out)) cat(src, t, format(out[[t]], scientific = FALSE), "\n")
}
