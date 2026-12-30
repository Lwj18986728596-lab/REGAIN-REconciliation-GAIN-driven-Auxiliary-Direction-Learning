# Experiment data

## Tourism

[bts_tourism.csv](bts_tourism.csv) contains 240 monthly observations from January 1998 through December 2017 for 76 bottom-level series. [S_tourism.csv](S_tourism.csv) maps these series to 111 nodes. Its last 76 rows form the identity. Keep the bottom-level columns in the supplied order.

Source data are available from [Rob J. Hyndman's tourism archive](https://robjhyndman.com/data/TourismData_v4.csv). Both processed matrices are included so reproduction uses a fixed input snapshot.

## Beijing PM2.5

[BeijingMultisitePM25Daily.csv](BeijingMultisitePM25Daily.csv) contains 1,461 daily rows for 12 stations from March 2013 through February 2017. The original hourly files come from the [UCI Beijing Multi-Site Air Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data).

To verify the daily table from the repository root, run the following commands in either experiment environment.

```bash
python data_processing/prepare_beijingmultisite_pm25_daily.py --output_path outputs/rebuilt.csv
python -m unittest discover -s tests -p test_regain_unittest.py -k committed_daily
```

Each daily mean uses all available hourly PM2.5 observations at that station. A day with no valid observations remains missing in the CSV. The loader applies forward fill per station, then backward fill, then zero fill for any remaining gaps.

**Data discrepancy.** The 12 hourly files and committed daily table both give 65 missing station-days out of 17,532 before imputation. Appendix B.1 reports 54. The scripts preserve the values obtained from the hourly observations. No individual entries have been edited to match the reported count.

The original providers' terms apply to these data.
