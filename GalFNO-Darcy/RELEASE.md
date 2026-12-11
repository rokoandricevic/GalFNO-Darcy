# Preparing the public release

Keep the lightweight scripts and numerical archive in the code repository and the original model and larger datasets in an archival repository. The archive is a local release candidate; no URL or DOI has been assigned by this package.

## On the machine with the original joint run

After installing the archive dependencies and activating the environment, point to the original run (not a smoke run or a retrain):

```bash
export GALFNO_RUN="/path/to/GalFNO_Darcy_Manuscript_Trainer/Runs/Joint_20261118_191640"
bash reproduce.sh checkpoint

python tools/release_inputs.py --run "$GALFNO_RUN" \
  --pack GalFNO_Darcy_Model_239.zip

python tools/release_inputs.py --run "$GALFNO_RUN" --geometry \
  --pack GalFNO_Darcy_Model_239_with_Geometry_150.zip
```

The second ZIP is self-contained and includes the first one's files. Deposit both only if you want to offer a small download for inference and a larger one for the original holdout tests. The packing command adds per-file SHA-256 checksums. It does not include timing logs, transient figures, historical checkpoints, or workstation paths.

For readers who want the exact prepared data, deposit the original `Manuscript_Data` tree as a separate download, preserving its layout. At minimum include the original prepared `var_2_r4` directory and the complete split CSV if readers should be able to repeat the paired refinement without regenerating the entire data set. Regeneration is still available from the seed manifests and preparation script.

## Before publishing

Place the final manuscript PDF at `manuscript/GalFNO_Darcy_Manuscript.pdf`.
This staging package deliberately leaves that directory empty so the
authors can add their current PDF. No manuscript LaTeX source is included.

1. Confirm the original checkpoint verifies and the release files are readable after extracting the archive.
2. Agree on the code and data licenses with the authors and check redistribution permission for the original model modules.
3. Tag the exact code revision, upload the corresponding model/data archive, and use the persistent URLs in the manuscript's Data Availability section. Use a Darcy-specific archive; the coastal-water GalFNO repository and DOI are for a different study.
4. Retain the supplied seed manifests and recorded numerical outputs alongside the release so later reruns can be compared accurately.

Suggested wording after the deposits are public:

> The code and reproduction instructions are available at [Darcy code repository, version]. The archived checkpoint, saved geometry, and [list only the data actually deposited] are available at [archive DOI]. The code package includes realization identifiers, random seeds, and the archived metrics used to verify the reported results.
