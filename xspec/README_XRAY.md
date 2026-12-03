# Fitting real X-ray spectra with the black-shell disk model

How to go from public X-ray data to a fit with `kerrbb`, our Kerr disk (`krdisk`), the rotating black shell (`thdisk`) and
the shell with a pure-AdS interior (`bsdisk`).
Everything below was needed at least once for LMC X-1 (NICER, Swift), Cyg X-1 (NICER) and GRS 1915+105 (RXTE); the
pitfalls we hit are listed at the end with their fixes. Results: `results/`. Method: `docs/methods.pdf`.

The scripts that download the data and run the fits of the paper are in `runs/` and `../tidal_ads/xspec/`.

## 1. One-time setup

**HEASoft (XSPEC) in its own conda environment.** Never install anything else into it (by mamba or pip): a later
install once broke PyXspec through a library clash (protobuf/libtorch), and the only cure was a rebuild.

```
mamba create -n henv heasoft python=3.11 numpy scipy astropy matplotlib \
  -c https://heasarc.gsfc.nasa.gov/FTP/software/conda/ -c conda-forge
conda activate henv
python -c "import xspec; print(xspec.Xset.version)"
```

**Model data files.** Since HEASoft 6.37 they are not shipped. Without them a model silently returns zeros
(`kerrbb`: "Unable to find kerrbb.fits"). Fetch what we use (or `modelname=all`, ~3 GB):

```
ftgetmodeldata modelname=kerrbb modelversion=latest
ftgetmodeldata modelname=kerrdisk modelversion=latest
```

They live inside the environment: after a rebuild, fetch them again.

**Calibration database (CALDB), remote, with local configuration files.** The configuration files must be local:
pointing CALDBCONFIG at a web address makes some tools fail ("CALDBCONFIG environment variable not properly set").
NICER also needs geomagnetic data, which must be local too (`geomag_path` does not accept a URL or AUTO).

```
mkdir -p ~/caldb_cfg ~/geomag
curl -o ~/caldb_cfg/caldb.config https://heasarc.gsfc.nasa.gov/FTP/caldb/software/tools/caldb.config
curl -o ~/caldb_cfg/alias_config.fits https://heasarc.gsfc.nasa.gov/FTP/caldb/software/tools/alias_config.fits
cat > ~/caldb_cfg/nicer_env.sh << 'END'
export CALDB=https://heasarc.gsfc.nasa.gov/FTP/caldb
export CALDBCONFIG=$HOME/caldb_cfg/caldb.config
export CALDBALIAS=$HOME/caldb_cfg/alias_config.fits
export GEOMAG_PATH=$HOME/geomag
END
source ~/caldb_cfg/nicer_env.sh
nigeodown
```

**In every new terminal** (settings are per terminal):

```
conda activate henv
source ~/caldb_cfg/nicer_env.sh
```

**Our models need their templates** (from the ray tracing, in your usual Python environment, not henv):
`raytracing/run_table_grid.py` then `raytracing/make_templates.py` -> `raytracing/results/disk/templates_{kerr,shell}.npz`.
Check inside XSPEC with `python3 xspec/test_bsdisk.py`: `krdisk`/`kerrbb` should be ~1.00 from 0.5 to 5 keV.

## 2. Getting a spectrum

### NICER (no registration; you reduce the data) -- best statistics

Find ObsIDs in the HEASARC archive (Browse/Xamin, mission NICER) or in papers. Then, in henv, from a working folder:

```
bash /path/to/blackshells/xspec/nicer_reduce.sh 2022_10 5100070106 5100070107 5100070108
```

(`YYYY_MM` is the observation month, the archive folder.) For each ObsID, in parallel, it downloads, updates the
geomagnetic data, cleans leftovers, runs `nicerl2` and `nicerl3-spect` with the SCORPEON background, and reports the
exposure. Products in `<obsid>/xti/event_cl/`: `ni<obsid>mpu7_sr.pha` (source), `.rmf`, `.arf` (response),
`_bg.pha` (background); `_sk.arf` belongs to the background model and is not used for the fit.

By hand, the same steps for one ObsID:
```
wget -q -nH --no-check-certificate --cut-dirs=5 -r -l0 -c -N -np -R 'index*' -erobots=off --retr-symlinks \
  https://heasarc.gsfc.nasa.gov/FTP/nicer/data/obs/2022_10//5100070106/
nicerl2 indir=5100070106 clobber=yes > l2.log 2>&1                      # always rerun: the archive's cleaned
nicerl3-spect 5100070106 bkgmodeltype=scorpeon bkgformat=file clobber=yes > spect.log 2>&1   # events are outdated
```

### Swift/XRT (registration; no reduction)

UK Swift Science Data Centre, "Build XRT products" (https://www.swift.ac.uk/user_objects/), free registration (approval
can take a day). Select Spectrum only; Fit spectrum: No; Time for spectrum: Per obsID. Use the WT-mode spectra for
bright sources (PC mode is piled up). The products name their response and background in the header.

### RXTE/PCA (no registration; ready-made standard products)

Each archived observation has `stdprod/` with `xp<obsid>_s2.pha` (source), `xp<obsid>_b2.pha` (background) and
`xp<obsid>.rsp` (response), all detector units combined (quick-look quality). Archive path:
`https://heasarc.gsfc.nasa.gov/FTP/xte/data/archive/AO<n>/P<proposal>/<obsid>/stdprod/`. Band 3--25 keV, add 1% systematics.

## 3. Fitting

```
python3 /path/to/blackshells/xspec/fit_real.py SPECTRUM.pha --source LMCX-1 --emin 1.0 --emax 10 \
  --rmf RESP.rmf --arf RESP.arf --bkg BKG.pha --errors
```

- Model `tbabs*simpl*DISK` for DISK = `kerrbb` (rflag 0), `krdisk`, `bsdisk`, `thdisk`; inclination, mass, distance fixed from
  `SOURCES` in the script (LMCX-1, CygX-1, GRS1915+105, M33X-7; add others there); colour correction 1.7; spin,
  accretion rate, absorption and the Comptonisation free; several starting spins.
- Abundances `wilm` (the companion of `tbabs`; default).
- `--emin`: NICER 1.0 (calibration residuals below), Swift/XRT ~0.7, RXTE/PCA 3.0.
- `--sys`: NICER spectra from `nicerl3-spect` already carry 1.5%; RXTE/PCA: `--sys 0.01`.
- `--gmax 4` (default) caps simpl's photon index; a fit pinned at the cap means simpl is absorbing a misfit (check the
  low-energy residuals and `--emin`). `--gamma 2.5` fixes it, to test robustness.
- `--errors`: 90% ranges of the spins. `--tag NAME`: suffix for the output names (several spectra of one source).
- `--lflag 1`: limb-darkened disk (ours is ~2-7% off kerrbb's limb darkening; use 0 for the main fit).
- Bright hard sources (GRS 1915+105, Cyg X-1): `--comp thcomp` (thermal Comptonisation with a cutoff; bounds
  `--kte-min 10`, `--fsc-max 0.25` by default), `--lines` (iron line `gaussian` and edge `smedge`, edge range
  `--edge-range 7.1,9.3` by default), `--wind` (Fe XXV/XXVI absorption line, GRS 1915+105). Model then
  `tbabs*[gabs*]smedge*(thcomp*DISK + gaussian)`.
- `--profile`: chi^2 against spin with everything else refitted (dense across the black shell's jump at 0.8822); more
  robust than `--errors` when the best spin is at an edge or there are several minima. Adds `_profile.png`.
- `--incl --mass --dist --fcol`: override the fixed parameters.
- Before using a changed `fit_real.py`, run `bash tests/run_mock.sh` (strict stand-in for PyXspec, seconds).
- Long fits (with `--profile`, 10-50 min): run in the background with `python3 -u ... > log 2>&1 &` (`-u`, or the log
  stays empty until the end), several spectra in parallel.

Example, Cyg X-1 NICER:
```
python3 -u /path/to/blackshells/xspec/fit_real.py ni6643010101mpu7_sr.pha --source CygX-1 --emin 1.0 --emax 10 \
  --comp thcomp --lines --profile --rmf ni6643010101mpu7.rmf --arf ni6643010101mpu7.arf --bkg ni6643010101mpu7_bg.pha \
  --tag 6643010101 > fit_6643010101.log 2>&1 &
```
- Output: `fit_real_<source>[_tag].txt` (table) and `.png` (data, three models, residuals). chi^2 there is the
  goodness-of-fit statistic, not the black-shell spin chi.

The line continuation `\` must be the last character on a line; inside a path, `\ ` escapes a space.

## 4. Problems we met, and the fixes

| symptom | cause | fix |
|---|---|---|
| model returns zeros; "Unable to find kerrbb.fits" | model data not installed | `ftgetmodeldata modelname=kerrbb modelversion=latest` |
| "Failed to find .../modelData/ari.mod" | another model's data file | `ftgetmodeldata` for that model, or `modelname=all` |
| `kerrdisk:a>` prompt, stuck | parameter outside its hard range (kerrdisk a >= 0.01) | Ctrl-C; use an allowed value |
| "Attempting to allocate already allocated variable 'trff_tab'" | kerrdisk re-created after a failed load | create the model once, set parameters by number |
| `ImportError ... protobuf ... libtorch` on `import xspec` | something installed into henv later | rebuild henv (section 1), install nothing else into it |
| "no energy defined range for spectrum 1" | spectrum loaded without a response | give `--rmf/--arf/--bkg` (nicerl3-spect does not write them into the header) |
| 3C50: "could not find FPM_SEL extension" | archive's old cleaned events | rerun `nicerl2`; use SCORPEON |
| 3C50: "requires a valid ufafile" | `nicer_reduce.sh` deletes the unfiltered `*_ufa.evt` | `nicerl2 indir=<obsid> tasks=CALMERGE,SCREEN cldir=<obsid>/xti/event_cl_3c50`, then `nicerl3-spect ... cldir=... bkgmodeltype=3c50 suffix=_3c50` |
| `nicerl3-spect`: "Unable to redirect prompts to /dev/tty" (in background) | tool wants a terminal | `HEADASNOQUERY=1 HEADASPROMPT=/dev/null`, `indir=` explicit, `< /dev/null` |
| `nicerl3-spect` aborts, EXPOSURE = 0 | nicerl2's automatic screening removed every detector module (MPU_LOWMEM_FIFO_FRAC: data loss from telemetry overload by a bright source) | `autoscreen=NO` recovers it but the lost events bias the count rate (the disk normalisation): decide case by case |
| nicerarf: "could not calculate a non-zero response", status 218 | no good detectors left after screening (or wrong position) | check `l2.log` / the detector list; see the row above |
| `ValueError: PyCapsule_New called with null pointer` on loading a spectrum | a file path with spaces (XSPEC cannot read it), or an argument split wrongly by zsh (`$VAR` with several words is not split) | run from inside the data folder with relative names; put arguments in a bash array `a=(...); python3 fit_real.py "${a[@]}"` |
| background job's log empty | Python output buffered | `python3 -u` |
| nicerarf: "column INDEF not found" | same (nicerl2 had not really run) | rerun `nicerl2` and check its log ends without "status -1" |
| "geomag_path=AUTO / URL does not exist" | geomagnetic data must be local | `GEOMAG_PATH` + `nigeodown` (section 1) |
| "CALDBCONFIG environment variable not properly set" | settings not in this terminal, or config as URL | `source ~/caldb_cfg/nicer_env.sh` (local config files) |
| nicercal fails after interrupted runs; "READONLY file" | half-written leftovers, read-only downloads | delete `event_cl/ni*_0mpu?_ufa.evt`, `ni*mpu7_*`; `chmod -R u+w <obsid>` |
| simpl index pinned at its limit, residuals below 1 keV | instrument calibration at low energy / wrong abundances | `--emin 1.0` (NICER), abundances `wilm` |
