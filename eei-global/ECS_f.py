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
    ipccvol,
    varname="ERF_sulfate",
    quantity="F",
    alpha=alpha,
    attrs=dict(long_name="dF / dt from ERF volcanic sulfate forcing", units="W m-2 dec-1"),
)
data = trends.add_data_trend(
    data, 
    berkeleyT,
    varname="monthly_anomaly",
    alpha=alpha,
    quantity="T",
    attrs=dict(long_name="dT / dt from Berkeley Earth", units="K dec-1"),
)
#%%
seldict = dict( startyear=2001, endyear=2025.6, value="mean")

def calc_ecs(dotN, dotF, dotT, co2F=4):
    return - co2F / ((dotN - dotF)/ dotT) 

noaer_forcing = (data.sel(seldict).Ftotal 
                 - data.sel(seldict).Faerosol
                 - data.sel(seldict).FERF_sulfate)


        

#%%
aerF = np.linspace(0, 0.4, 20)

fig, ax = plt.subplots()

for dotN, label, ls in [
    (data.sel(seldict).ceres.sel(rad="net").values, "dN/dt", "-"),
    (data.sel(seldict).ceres.sel(rad="net").values + 0.05, "dN/dt - dP/dt, dP/dt=0.05", "-."),
    (data.sel(seldict).ceres.sel(rad="net").values + 0.05 - 0.08, "dN/dt - dP/dt - $\epsilon$, $\epsilon=0.08$", "--"),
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
ax.axhline(
    data.sel(seldict).Faerosol.values + data.sel(seldict).FERF_sulfate.values,
    color="grey",
    linestyle="--",
    label="indicator: aerosol + volcanic sulfate",
)
ax.legend()
ax.axvline(3, color="#1E4D2B", linestyle="-")
ax.fill_betweenx(
    [0, 1],
    2.3,
    4.7,
    color = "#1E4D2B",
    alpha=0.3,
)

ax.fill_betweenx(
    [0, 1],
    2.6,
    3.9,
    color = "#1E4D2B",
    alpha=0.3,
)
ax.set_xlabel("ECS / K")
ax.set_ylabel("Aerosol + volcanic sulfate forcing / W m-2 dec-1")
ax.set_ylim(0, 0.4)
ax.set_xlim(2, 7.5)
sns.despine()