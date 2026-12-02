# %%
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import utilities.open_data as od
import utilities.stats as ustats
import utilities.trends as trends
import utilities.config as config

# %%
berkeleyT = od.open_berkeley().to_xarray()
berkeleyT = ustats.assign_year(berkeleyT)
ipccF = od.open_ipcc_forcing().to_xarray()
ipccvol = od.open_ipcc_forcing(config.volcanicfile).to_xarray()
ceres = od.open_ceres()
ceres = ustats.assign_year(ceres)
weighted_ceres = trends.add_weighted(ceres)

dsmet, dscmip = od.open_cmip()
dsmet = ustats.assign_year(dsmet)
dscmip = ustats.assign_year(dscmip)
# %%
alpha = 0.95
factor = 1.645
data = trends.create_trend_ds(startyears=[2001, 2005], endyears=[2023.6, 2025.6])
data = trends.add_cmip_to_data(data, dscmip, forcing="piClim-histall", newvar="rfmipf")
data = trends.add_ceres(data, ceres, alpha)
data = trends.add_weighted_ceres(data, weighted_ceres, alpha)
data = trends.add_data_trend(
    data,
    ipccF,
    varname="total",
    quantity="F",
    alpha=alpha,
    attrs=dict(long_name="dF / dt from ERF forcing", units="W m-2 dec-1"),
)
data = trends.add_data_trend(
    data,
    ipccF,
    varname="aerosol",
    quantity="F",
    alpha=alpha,
    attrs=dict(long_name="dF / dt from ERF aerosol forcing", units="W m-2 dec-1"),
)
data = trends.add_data_trend(
    data,
    ipccF,
    varname="volcanic",
    quantity="F",
    alpha=alpha,
    attrs=dict(long_name="dF / dt from ERF volcanic forcing", units="W m-2 dec-1"),
)
data = trends.add_data_trend(
    data,
    ipccvol,
    varname="ERF_sulfate",
    quantity="F",
    alpha=alpha,
    attrs=dict(
        long_name="dF / dt from ERF volcanic sulfate forcing", units="W m-2 dec-1"
    ),
)
data = trends.add_data_trend(
    data,
    berkeleyT,
    varname="monthly_anomaly",
    alpha=alpha,
    quantity="T",
    attrs=dict(long_name="dT / dt from Berkeley Earth", units="K dec-1"),
)
# %%
seldict = dict(startyear=2001, endyear=2025.6, value="mean")


def calc_ecs(dotN, dotF, dotT, co2F=4):
    return -co2F / ((dotN - dotF) / dotT)


def calc_faer_from_ecs(dotN, dotT, ecs, dotFnoaer, co2F=4):
    return co2F * dotT / ecs + dotN - dotFnoaer


noaer_forcing = (
    data.sel(seldict).Ftotal
    - data.sel(seldict).Faerosol
    - data.sel(seldict).FERF_sulfate
)

ideal = calc_faer_from_ecs(
    data.sel(seldict).ceres.sel(rad="net").values,
    data.sel(seldict).Tmonthly_anomaly.values,
    3,
    noaer_forcing.values,
)


# %%
aerF = np.linspace(0, 0.4, 20)

fig, ax = plt.subplots()


ax.axhline(
    data.sel(seldict).Faerosol.values + data.sel(seldict).FERF_sulfate.values,
    color="grey",
    linestyle="--",
    label="indicator: aerosol + volcanic sulfate",
)
"""


for dotN, label, ls in [
    (data.sel(seldict).ceres.sel(rad="net").values, "dN/dt", "-"),
    #(data.sel(seldict).ceres.sel(rad="net").values - 0.08, "dN/dt$- e$", "-."),
    #(data.sel(seldict).ceres.sel(rad="net").values + 0.05 - 0.08, "dN/dt$-$dP/dt$- e$", "--"),
]:
    ecss = []
    for aF in aerF:
        ecss.append(calc_ecs(
            dotN,
            noaer_forcing.values + aF,
            data.Tmonthly_anomaly.sel(seldict).values,
        ))
    ax.plot(ecss,aerF, ls, color="#3250c8", label=f"{label}: {np.round(dotN, 2)}" +  " W m$^{-2}$ dec$^{-1}$")


ax.axhline(
    data.sel(seldict).Faerosol.values,
    color="grey",
    linestyle=":",
    label="indicator: aerosol",
)

"""
ax.legend()
ax.axvline(3, color="#1E4D2B", linestyle="-")
ax.fill_betweenx(
    [0, 1],
    2,
    5,
    color="#1E4D2B",
    alpha=0.3,
)

ax.fill_betweenx(
    [0, 1],
    2.5,
    4,
    color="#1E4D2B",
    alpha=0.3,
)
ax.set_xlabel("ECS / K")
ax.set_ylabel("Aerosol + volcanic sulfate forcing / W m$^{-2}$ dec$^{-1}$")
ax.set_ylim(0, 0.4)
ax.set_xlim(1, 10)

ecsval = calc_ecs(
    data.sel(seldict).ceres.sel(rad="net").values,
    data.sel(seldict).Ftotal.values,
    data.sel(seldict).Tmonthly_anomaly.values,
)
"""

ax.plot(
    ecsval, 
    data.sel(seldict).Faerosol.values + data.sel(seldict).FERF_sulfate.values,
    marker="*", 
    markersize=10, 
    color="#3250c8",
)
"""
ax.set_xticks([2, 3, 4, 5, ecsval], labels=[2.0, 3.0, 4.0, 5.0, np.round(ecsval, 1)])

ax.set_yticks(
    [
        0,
        data.sel(seldict).Faerosol.values + data.sel(seldict).FERF_sulfate.values,
        # data.sel(seldict).Faerosol.values,
        # ideal,
        0.4,
    ],
    labels=[
        0,
        np.round(
            data.sel(seldict).Faerosol.values + data.sel(seldict).FERF_sulfate.values, 2
        ),
        # np.round(data.sel(seldict).Faerosol.values, 2),
        # np.round(ideal, 2),
        0.4,
    ],
)


sns.despine()
fig.savefig("../graphics/ecs_vs_aerosol_base.pdf", bbox_inches="tight", dpi=300)
