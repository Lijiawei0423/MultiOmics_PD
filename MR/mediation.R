set.seed(2025)
suppressPackageStartupMessages({
  library(mediation)
  library(data.table)
  library(dplyr)
  library(tibble)
})

# mediate_single_omic.R
args <- commandArgs(trailingOnly = TRUE)
omic <- args[1]

mainpath <- "/mainpath/"
y_col <- "target_y"
covars <- c("age","sex","race_bin","educ","tdi","smk","alc","bmi","fastingtime","cl_med")

covs_target_df <- fread(file.path(mainpath, "zscored_nonbinary_covs+target_complete.csv"))
trait_df <- fread(file.path(mainpath, "zscored_traits.csv"))
prot_data_file <- fread(file.path(mainpath, "ProteomicData.csv"), select=c("eid", omic))
# metab_data_file <- fread(file.path(mainpath, "MetabolomicData.csv"), select=c("eid", omic))
# bhlab_data_file <- fread(file.path(mainpath, "ClinicalLabData.csv"), select=c("eid", omic))

if (!"race_bin" %in% names(covs_target_df) & "race" %in% names(covs_target_df)) {
  covs_target_df[, race_bin := ifelse(is.na(race), NA, ifelse(race == 1, 1, 0))]
}

base_dt <- merge(prot_data_file, covs_target_df[, c("eid", y_col, covars), with=FALSE], by="eid", all=TRUE)
traits <- setdiff(names(trait_df), "eid")

timestamp <- format(Sys.time(), "%y%m%d_%H%M")
res_dir <- file.path(mainpath, paste0("medi_0209_EID/"))
if(!dir.exists(res_dir)) dir.create(res_dir, recursive = TRUE)
out_file <- file.path(res_dir, paste0(omic,".csv"))
log_file <- file.path(res_dir, paste0(omic, "_log.txt"))

start_time_total <- Sys.time()
print(paste("Analysis started at", start_time_total))
write(paste("Analysis started at", start_time_total), file=log_file, append=TRUE)

all_results <- list()
success_count <- 0
skip_count <- 0
error_count <- 0

for(trait_local in traits){
  trait_start <- Sys.time()
  
  dt <- merge(base_dt, trait_df[, c("eid", trait_local), with=FALSE], by="eid", all=TRUE)
  dt <- dt[complete.cases(
    dt[, c(omic, trait_local, y_col, covars), with=FALSE]
  ), ]
  
  
  if(nrow(dt) < 50){
    skip_count <- skip_count + 1
    msg <- paste(trait_start, "[Skip]", trait_local, "Sample size <", nrow(dt))
    write(msg, file=log_file, append=TRUE)
    print(msg)
    next
  }
  
  med_formula <- as.formula(paste0("`", omic, "` ~ `", trait_local, "` + ", paste(covars, collapse=" + ")))
  out_formula <- as.formula(paste0(y_col, " ~ `", trait_local, "` + `", omic, "` + ", paste(covars, collapse=" + ")))
  
  print(paste(trait_start, "[Start]", trait_local))
  
  tryCatch({
    med_fit <- lm(med_formula, data=dt)
    out_fit <- glm(out_formula, data=dt, family=binomial())
    
    # ---------- single-core bootstrap ----------
    mo <- mediate(med_fit, out_fit, treat = trait_local, mediator = omic,
                  sims = 1000, boot = TRUE, dropobs = TRUE)
    
    trait_end <- Sys.time()
    elapsed <- round(as.numeric(difftime(trait_end, trait_start, units="secs")), 1)
    msg <- paste(trait_end, "[Success]", trait_local, "| elapsed", elapsed, "secs")
    write(msg, file=log_file, append=TRUE)
    print(msg)
    
    all_results[[trait_local]] <- tibble(
      trait = trait_local,
      mediator = omic,
      outcome = y_col,
      n = nrow(dt),
      acme_est = mo$d0,
      acme_lo = mo$d0.ci[1],
      acme_hi = mo$d0.ci[2],
      acme_p = mo$d0.p
    )
    
    success_count <- success_count + 1
  }, error=function(e){
    trait_end <- Sys.time()
    elapsed <- round(as.numeric(difftime(trait_end, trait_start, units="secs")), 1)
    msg <- paste(trait_end, "[Error]", trait_local, e$message, "| elapsed", elapsed, "secs")
    write(msg, file=log_file, append=TRUE)
    print(msg)
    error_count <- error_count + 1
  })
}

end_time_total <- Sys.time()
total_elapsed <- round(as.numeric(difftime(end_time_total, start_time_total, units="secs")), 1)
print(paste("Analysis finished at", end_time_total, "| total elapsed", total_elapsed, "secs"))
write(paste("Analysis finished at", end_time_total, "| total elapsed", total_elapsed, "secs"), file=log_file, append=TRUE)

# ---------- save results ----------
if(length(all_results) > 0){
  results_df <- bind_rows(all_results)
  fwrite(results_df, out_file)
  print(paste(Sys.time(), "All mediation results saved to", out_file))
} else {
  print(paste(Sys.time(), "No successful mediation results"))
}

# ---------- summary ----------
summary_msg <- paste("Summary: total traits =", length(traits),
                     "| success =", success_count,
                     "| skip =", skip_count,
                     "| error =", error_count)
write(summary_msg, file=log_file, append=TRUE)
print(summary_msg)
