# SOFA over the first 24 h of each MIMIC-IV TEST ICU stay, from ricu (exploratory severity-banded replay,
# docs/deviations.md, 23 Dec 2026). Writes stay_id and the maximum SOFA over hours 0-23.
#   "C:\Program Files\R\R-4.5.1\bin\Rscript.exe" --no-init-file scripts\limitations\ricu_sofa.R C:\EHR-data\work\bat\sofa_miiv.csv
# Prints counts only; the output stays outside the repository (patient-level).
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args) >= 1) args[[1]] else "C:/EHR-data/work/bat/sofa_miiv.csv"
if (Sys.getenv("RICU_DATA_PATH") == "") Sys.setenv(RICU_DATA_PATH = "C:/EHR-data/ricu")
suppressPackageStartupMessages(library(ricu))
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))))
source(file.path(here, "..", "bat", "ricu_datatable_compat.R"))  # needed with data.table >= 1.15
# Only the MIMIC-IV TEST stays of the DeepEHR split are needed (their tertiles define the bands).
reg <- read.csv(file.path(Sys.getenv("POH_DEEPEHR_RUN", "C:/EHR-data/work/deepehr/mimic4"), "dataset", "train_test.csv"))
ids <- as.integer(sub("^.*_", "", reg$SOURCE_STAY[tolower(reg$PARTITION) == "test"]))
cat("TEST stays requested:", length(ids), "\n")
s <- load_concepts("sofa", "miiv", patient_ids = ids, verbose = FALSE)  # hourly SOFA, ricu's 24 h window
s <- as.data.frame(s)
time_col <- setdiff(names(s), c("stay_id", "sofa"))[1]
h <- as.numeric(s[[time_col]], units = "hours")
s <- s[h >= 0 & h <= 23, c("stay_id", "sofa")]
m <- aggregate(sofa ~ stay_id, data = s, FUN = max)
write.csv(m, out, row.names = FALSE)
cat("stays with SOFA:", nrow(m), "\n")
cat("SOFA quartiles:", quantile(m$sofa, c(.25, .5, .75)), "\n")
