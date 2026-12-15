# MLflow tracking guide

## Synthetic Phase 3 runs

The DVC pipeline defaults to local-only artifact generation with remote
tracking disabled. Run the synthetic pipeline as documented in
`docs/mlops/EXPERIMENT_REPRODUCIBILITY.md`. This does not create MLflow runs.

To opt in to the shared DagsHub endpoint, first set these variables in a secure
terminal/session using your own account credentials; never put values in source,
notebooks, shell history, or reports:

```powershell
$env:INDUSTRIALGUARD_MLFLOW_BACKEND = 'dagshub'
$env:MLFLOW_TRACKING_URI = 'https://dagshub.com/Wendergfs/industrialguard-ai.mlflow'
$env:MLFLOW_TRACKING_USERNAME = '<your DagsHub username>'
$secureToken = Read-Host 'DagsHub personal access token' -AsSecureString
$env:MLFLOW_TRACKING_PASSWORD = (New-Object System.Net.NetworkCredential('', $secureToken)).Password
Remove-Variable secureToken
```

The token entry is masked. The value is held only in the current PowerShell
process environment for the command and is not written to project files. Clear
the variables afterward with `Remove-Item Env:MLFLOW_TRACKING_PASSWORD` and
remove the other three Phase 3 variables when finished.

Enable only the Phase 3 tracking parameter in `params.yaml`:

```yaml
phase3:
  tracking:
    enabled: true
    initialize_remote_experiment: false
```

The experiment must already exist unless its one-time creation is separately
and explicitly intended; in that case set `initialize_remote_experiment: true`
for that invocation only. Missing credentials, invalid endpoint, denied access,
or non-DagsHub artifact storage fail the stage. There is no automatic local
fallback. Never enable DVC remote push/pull as part of this tracking workflow.

Every run is tagged `industrialguard.data_designation=SYNTHETIC` and
`industrialguard.lifecycle=experimental_synthetic`. Params include model
configuration, seeds, input size, sample counts, dataset/config fingerprints,
DVC provenance and the `not_applicable` fit fields. Metrics are finite values
from the synthetic evaluation report. Artifacts include the synthetic model
checkpoint, report, metrics, configs, manifests and pipeline parameters.

The ordinary unit tests use fakes; they do not contact DagsHub. A real remote
run is considered successful only after the run is retrieved from the remote
client and its synthetic tag is verified. This execution environment did not
have the required DagsHub variables configured, so no remote operation is
claimed here.
