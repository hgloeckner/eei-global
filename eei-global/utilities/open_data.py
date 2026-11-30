import pandas as pd
import xarray as xr
import utilities.config as config

def open_berkeley():

    names = [
        "year",
        "month",
        "monthly_anomaly",
        "monthly_unc",
        "annual_anomaly",
        "annual_unc",
        "5yr_anomaly",
        "5yr_unc",
        "10yr_anomaly",
        "10yr_unc",
        "20yr_anomaly",
        "20yr_unc",
    ]
    df = pd.read_csv(
        config.berkeleyfile,
        sep="\s+",
        index_col=0,
        skiprows=95,
        header=None,
        names=names,
    )
    df.index.name = "year"
    df["time"] = pd.to_datetime(dict(year=df.index, month=df["month"], day=15))
    return df.set_index("time")[
        [
            "monthly_anomaly",
            "monthly_unc",
            "annual_anomaly",
            "annual_unc",
        ]
    ]


def open_hadcrut():
    hadcrut_T = pd.read_csv(
        config.hadcrutfile,
        sep=",",
        skiprows=1,
        header=None,
    ).T
    hadcrut_T.columns = ["year", "Tsfc"]
    return hadcrut_T.set_index("year")


def open_ipcc_forcing(file=config.forcingfile):
    ipcc_forcing = pd.read_csv(file)
    ipcc_forcing.columns.values[0] = "year"
    return ipcc_forcing.set_index("year")


def open_ceres():

    ceres_all_cs = xr.open_dataset(
        config.ceresebafglobal, engine="netcdf4"
    )
    ceres_cre = xr.open_dataset(
        config.ceresebafgridded, engine="netcdf4"
    )
    return xr.merge([ceres_all_cs, ceres_cre], compat="override")


def open_cmip():
    dsmet = xr.open_dataset(config.hadam3file, engine="netcdf4")
    dscmip = xr.open_dataset(config.cmipfile, engine="netcdf4")
    return dsmet, dscmip
