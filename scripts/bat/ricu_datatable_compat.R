# Compatibility of ricu 0.6.1 (fork @ eab4517) with data.table >= 1.15 (deviations log, 22 Dec 2026).
#
# data.table >= 1.15 calls rbind(..., use.names = FALSE, fill = TRUE, ignore.attr = TRUE) inside
# merge(). ricu's rbind method for its id_tbl/ts_tbl classes has no `ignore.attr` argument, so the
# flag lands in `...` as if it were a third table and rbind fails ("FUN(X[[3]]) result is length 0").
# This re-registers the same method with `ignore.attr` accepted and passed on to data.table's
# rbindlist, so the merge behaves as data.table intends. Nothing else in ricu is changed.
local({
  ns <- asNamespace("ricu")
  rbind_id_tbl <- function(..., use.names = TRUE, fill = FALSE, idcol = NULL, ignore.attr = FALSE) {
    ns$rbind_lst(list(...), use.names = use.names, fill = fill, idcol = idcol,
                 ignore.attr = ignore.attr)
  }
  registerS3method("rbind", "id_tbl", rbind_id_tbl, envir = ns)
})
