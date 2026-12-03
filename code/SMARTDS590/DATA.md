# SMART-DS data

## Official download sources

The experiments use **SMART-DS — Synthetic Models for Advanced, Realistic Testing: Distribution Systems and Scenarios**. Download the original data from the U.S. Department of Energy's Open Energy Data Initiative (OEDI):

- [Official dataset record](https://data.openei.org/submissions/2981)
- [OEDI public data registry on AWS](https://registry.opendata.aws/oedi-data-lake/)
- [SMART-DS data browser](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=SMART-DS/)
- [Official SMART-DS user guide](https://github.com/openEDI/documentation/blob/main/SMART-DS/Readme.md)

The public bucket is `s3://oedi-data-lake/SMART-DS/` in AWS region `us-west-2`. Downloads support anonymous access; an AWS account is not required.

## Download with the AWS CLI

Install the AWS CLI, then list the available data:

```bash
aws s3 ls --no-sign-request s3://oedi-data-lake/SMART-DS/
aws s3 ls --no-sign-request s3://oedi-data-lake/SMART-DS/v1.0/2018/AUS/P3U/
```

For the `AUS/P3U` input named in the default project configuration, download the original load files:

```bash
aws s3 sync --no-sign-request \
  s3://oedi-data-lake/SMART-DS/v1.0/2018/AUS/P3U/load_data/ \
  ./data/raw/SMART-DS/2018/AUS/P3U/load_data/
```

The same source directory contains `profiles/` and `solar_data/`; consult the official guide for their units and schema. The original load time series have 15-minute resolution. The `load_data` files contain load magnitudes, while `profiles` contains normalized profiles.

## Prepared input for this code

The default loader reads an hourly table at:

```text
Load_Forcasting/smartds_balanced/smartds_2018_AUS_P3U_subset_hourly.csv
```

Set `SDS_FULL_CSV` to use a different path. The prepared table supplies profile identifiers, timestamps, load in kW, and temperature. See `models/smartds_data_utils_24hr_monthlyk7.py` for accepted column names and calendar-feature construction.

The experiment uses 590 selected profiles and a chronological split: January–October 2018 for training, November for validation, and December for testing. The selection list, split file, and clustering artifacts are derived experiment inputs; they are separate from the official raw download. Place them under `smartds_590_p95ge4_balanced_highload/` as listed in [README.md](README.md#environment-and-inputs).

The training code consumes the prepared hourly table. Raw-to-hourly conversion and the temperature-to-profile mapping must be supplied when preparing a new dataset; the source download alone does not produce the prepared experiment files.

## Data attribution

Follow the attribution and license information on the official OEDI dataset record. Cite SMART-DS when using the source data and the M²oE² papers when using this forecasting code.
