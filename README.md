# JC-CONUS: final code

The scripts in this folder are the ones that produced the data, catalogues,
evaluation, sensitivity analysis and figures reported in the JC-CONUS
manuscript (JC_CONUS_methods_results.docx). They are copies of the files in
`codes\`; the originals were not moved or changed.

All scripts find their support files (the .json and .geojson files listed at
the end) in their own folder and read and write data in the same absolute
locations as before (`C:\Users\patan\jc_data`,
`C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results` and `...\figures`).
They therefore run from this folder exactly as they did from `codes\`.

Run every command from this folder in the Anaconda Prompt:

    cd C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\final_codes

Steps are listed in the order they must run. Figure scripts only need the
outputs of the steps above them.


## 1. Data

| Script | What it does | Command |
|---|---|---|
| download_era5_mslp.py | ERA5 request functions (module, imported by stream_era5_daily.py; its own 12-12 UTC route is not used) | none |
| average_era5_gridmet_day.py | Hourly ERA5 MSLP to daily means on the gridMET day, 07 UTC D to 06 UTC D+1 (module) | none |
| stream_era5_daily.py | Downloads hourly ERA5 MSLP one year at a time, averages to the gridMET day, deletes the hourly files | `python stream_era5_daily.py` |
| coarsen_mslp.py | Daily MSLP 0.25 deg to the 2.5 deg classification grid (cos-lat weighted) | `python coarsen_mslp.py` |
| download_gridmet_pr.py | gridMET daily precipitation, 1979-2025 | `python download_gridmet_pr.py` |
| coarsen_precip_blocks.py | gridMET precipitation to the 0.25 deg evaluation grid (6 x 6 block means) | `python coarsen_precip_blocks.py` |
| download_gridmet_temperature_ncss.py | gridMET Tmax and Tmin sampled on the 0.25 deg evaluation grid | `python download_gridmet_temperature_ncss.py` |
| download_ncep_slp.py | NCEP/NCAR Reanalysis 1 SLP on the gridMET day (reanalysis sensitivity only) | `python download_ncep_slp.py` |

1/8 deg resolution check: `python coarsen_precip_blocks.py --block 3`


## 2. Classification and zones

| Script | What it does | Command |
|---|---|---|
| tune_lf_threshold.py | LF threshold from the pooled training circulation (selects 4.0) | `python tune_lf_threshold.py` |
| classify_configurations.py | 27-type JC catalogues for Baseline, Adaptation A and Adaptation B, 1979-2025 | `python classify_configurations.py` |
| jc_core.py | Shared JC routines for the sensitivity scripts (module) | none |
| cell_mask.py | Type-richness applicability flag (module, used by the figure scripts) | none |
| sens_zones.py | Cell-by-cell Adaptation B zone maps for the RCC regions and all zonation variants. Must run before the evaluation: it writes `results\zonemaps\rcc6.nc`, which evaluate_jc_fast.py reads by default | `python sens_zones.py` |


## 3. Evaluation (four targets)

| Script | What it does | Command |
|---|---|---|
| evaluate_jc_fast.py | Cross-validated skill and omega-squared for the three configurations | see below |
| fig_eval_maps.py | Skill maps, difference maps and regional panels | see below |
| subtropical_reliability.py | Subtropical band (south of 33.5N) reliability analysis | see below |

    python evaluate_jc_fast.py
    python evaluate_jc_fast.py --transform wetday --out-name eval_wetday_0p25
    python evaluate_jc_fast.py --precip C:\Users\patan\jc_data\gridmet_t\tmmx_0p25_1979_2025.nc --var tmmx --transform anomaly --out-name eval_tmax_0p25
    python evaluate_jc_fast.py --precip C:\Users\patan\jc_data\gridmet_t\tmmn_0p25_1979_2025.nc --var tmmn --transform anomaly --out-name eval_tmin_0p25

    python fig_eval_maps.py
    python fig_eval_maps.py --eval-name eval_wetday_0p25
    python fig_eval_maps.py --eval-name eval_tmax_0p25
    python fig_eval_maps.py --eval-name eval_tmin_0p25

    python subtropical_reliability.py
    python subtropical_reliability.py --eval-name eval_wetday_0p25
    python subtropical_reliability.py --eval-name eval_tmax_0p25
    python subtropical_reliability.py --eval-name eval_tmin_0p25

1/8 deg resolution check (after `coarsen_precip_blocks.py --block 3`):

    python evaluate_jc_fast.py --precip C:\Users\patan\jc_data\gridmet_pr\precip_0p125_1979_2025.nc --out-name eval_0p125 --zone-map none
    python fig_eval_maps.py --eval-name eval_0p125


## 4. Sensitivity analysis

| Script | What it does | Command |
|---|---|---|
| sens_tight.py | Reclassification with the tight cross (5 x 2.5 deg spacing), LF re-tuned | `python sens_tight.py` |
| sens_ncep.py | Reclassification from NCEP/NCAR R1 SLP, LF re-tuned | `python sens_ncep.py` |
| sens_run_all.py | Runs every sensitivity evaluation (19 configurations x 4 targets) through evaluate_jc_fast.py; restartable | `python sens_run_all.py --workers 2` |
| sens_summarize.py | Robustness table and figure | `python sens_summarize.py` |

Order: sens_zones.py (step 2), sens_tight.py, sens_ncep.py, sens_run_all.py, sens_summarize.py.


## 5. Figures and catalogue diagnostics

| Script | Figure or diagnostic | Command |
|---|---|---|
| map_climatology2.py | Mean precipitation and MSLP, 1979-2025 | `python map_climatology2.py` |
| map_mslp_compare.py | Native 0.25 deg versus 2.5 deg MSLP | `python map_mslp_compare.py` |
| map_stencils_3panel.py | Cross stencils: Baseline on top, Adaptations A and B below (replaces map_stencils.py) | `python map_stencils_3panel.py` |
| fig_zonations.py | Adaptation B zonations of the sensitivity analysis (needs sens_zones.py) | `python fig_zonations.py` |
| fig_catalogue_descriptive_v2.py | Family frequencies and A-Baseline agreement | `python fig_catalogue_descriptive_v2.py` (add `--mask richness` for the masked version) |
| fig_seasonal_cycle.py | Seasonal cycle of family frequencies | `python fig_seasonal_cycle.py --mask richness` |
| fig_composites_manuscript.py | MSLP anomaly composites by type, manuscript figure | `python fig_composites_manuscript.py --season DJF` and `python fig_composites_manuscript.py --season JJA --vmax 14` |
| fig_mslp_composites.py | Absolute MSLP composites at the Baseline and a chosen cell (supplementary) | `python fig_mslp_composites.py --season DJF --cell 35 -110` |
| diag_z_term.py | Baseline vorticity term versus the 240 local crosses (console output) | `python diag_z_term.py` |
| native_resolution_check.py | Western summer cyclonic signal reclassified from native 0.25 deg ERA5 | `python native_resolution_check.py` |
| threshold_sensitivity.py | Pure C days converted to LF under the canonical threshold of 6.0 | `python threshold_sensitivity.py` |
| fig_subtropical_reliability_che.py | Subtropical band versus mid-latitude reliability: LF fraction and effective number of types by season (Table 6 as a figure; values typed in from subtropical_reliability.py output; needs che_maps.py) | `python fig_subtropical_reliability_che.py` |
| fig_band_sensitivity_che.py | A - B inside versus outside the band, and full CONUS versus excluding the band, for wet days, Tmax and Tmin (Table 7 as a figure; values typed in from subtropical_reliability.py output; needs che_maps.py) | `python fig_band_sensitivity_che.py` |


## Support files (keep in this folder)

| File | Used by |
|---|---|
| rcc_regions.geojson | sens_zones.py, fig_eval_maps.py, fig_zonations.py, map_stencils_3panel.py |
| rcc_centroids.json | classify_configurations.py, sens_zones.py, sens_tight.py, sens_ncep.py |
| us_states.json | sens_zones.py (NCEI nine-region variant), fig_eval_maps.py (state lines) |
| cell_zone_lookup.json | fig_catalogue_descriptive_v2.py, fig_seasonal_cycle.py, evaluate_jc_fast.py with `--zone-map none` |


## Left in codes\ (not part of the final pipeline)

- Superseded: map_stencils.py (by map_stencils_3panel.py), coarsen_precip.py (by coarsen_precip_blocks.py), download_gridmet_temperature.py (by the _ncss version), fig_catalogue_descriptive.py, fig_seasonal_cycle2.py, map_climatology.py, assign_zones_rcc.py (its nearest-centroid rule was replaced by sens_zones.py), and the first evaluation suite (eval_core.py, eval_vectorized.py, eval_bootstrap.py, eval_assembly.py, evaluate_configurations.py, assemble_eval.py, diagnose_ann_seasonal.py).
- Exploratory or one-off checks not cited in the manuscript: check_units.py, scan_cyclonic_bias.py, plot_era5_mean_daily_mslp.py, plot_gridmet_mean_daily_precip_*.py, the notebooks (.ipynb) and the `confirm codes` folder.
